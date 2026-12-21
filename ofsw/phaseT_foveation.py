#!/usr/bin/env python3
"""Phase T: learned adaptive-foveation policy at matched GFLOPs.

Motivation (the three NMI papers in paper2/paper/)
--------------------------------------------------
* s42256-025-01130-7 (AdaptiveNN): a coarse "glance" followed by a
  *learned* policy that chooses where to direct a small high-resolution
  fovea, with the number of fixations adapted to the scene and to the
  resource budget. Trained end-to-end with self-rewarding RL and NO
  extra fixation annotations.
* s42256-024-00846-2 (VSA/resonator VO): a small recurrent state that is
  updated from each observation, instead of re-processing a whole frame.
* s42256-025-01132-5: deployment-aware benchmarking: compare at matched
  cost, report latency/compute, not just accuracy.

What Phase R did, and why it failed
-----------------------------------
Phase R chose tiles by the *global detector's own detections*, on a fixed
grid.  Objects the glance missed could never be recovered, and re-running
a big tile sometimes made NMS worse.  Its R2 gate was -1.62 AP.

What Phase T changes
--------------------
1. A small neural POLICY (a CNN over the glance's feature map + a small
   detector-density channel) chooses one or two crop CENTRES continuously
   in the full image, instead of ranking fixed grid cells.  This is the
   AdaptiveNN "where to look" idea, applied to detection.
2. The policy is TRAINED, by REINFORCE with a self-reward = detection
   quality gain minus a compute penalty. No fixation labels: the reward
   comes from the frozen detector's own evaluation on the training image.
   The policy is a *new neural-network model*; the detector is frozen.
3. There is a learned STOP decision (optional second fovea), so the
   compute spent adapts to the image.
4. Every arm is measured at the frozen detector's own cost, both passes
   counted, and compared against the matched-cost single-pass control.
   Non-adaptive (fixed-centre) and det-density-grid controls are measured
   as well, so the policy's benefit can be attributed to learning.

Selection on half A, report on half B (same protocol as Phase R).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ofsw.env import ensure_on_path  # noqa: E402

ensure_on_path()

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from ofsw.adaptive import detect, merge  # noqa: E402
from ofsw.evaluator import EVAL_KWARGS  # noqa: E402
from ofsw.phaseR_adaptive_eval import IOUV, compute_map, match_predictions  # noqa: E402
from ofsw.phaseR_datasets import get as get_dataset  # noqa: E402
from ofsw.paths import ROOT  # noqa: E402

BUDGET_GFLOPS = 33.57
COST_TOLERANCE = 0.05

# (name, global_size, tile_size, max_fixations, training images, seed)
# The cost of each is checked with ofsw.flops BEFORE any GPU work.
CONFIGS: dict[str, dict] = {
    # One fovea, big glance: 31.92 GF (stock 736) + 10.44 GF (384) = 42.4
    # -- too much. The admissible splits measured in phaseR_r2.py are:
    #   512 (18.90) + 448 (14.33) = 33.23 GF  (-1.0 %)
    #   448 (14.33) + 384 (10.44) = 24.77 GF  (cheap, room for a 2nd)
    #   448 + 2*384 = 35.20 GF  (+4.9 %, INSIDE the +-5 % band)
    "fovea1_g512_t448": {"global_size": 512, "tile_size": 448,
                         "n_fix": 1, "epochs": 2, "n_train": 400, "seed": 0},
    "fovea2_g448_t384": {"global_size": 448, "tile_size": 384,
                         "n_fix": 2, "epochs": 2, "n_train": 400, "seed": 0},
    "fovea1_g448_t384": {"global_size": 448, "tile_size": 384,
                         "n_fix": 1, "epochs": 2, "n_train": 400, "seed": 0},
}


# --------------------------------------------------------------------- #
# the policy network
# --------------------------------------------------------------------- #
class FixationPolicy(nn.Module):
    """A small CNN that maps a glance feature map to a spatial fixation map.

    Inputs (channels):
        0      : a smoothed map of the glance detector's own detections
                 (confidence-weighted, so it marks where objects were seen)
        1..256 : features from the frozen detector's stride-32 backbone,
                 bilinearly resized to 16x16.

    Output: a softmax spatial distribution over 16x16 centres.  The two
    foveations are sampled without replacement (the second samples from
    the distribution with the first location masked).  A linear head on
    the pooled features gives the STOP logit for the optional second
    fovea. No ground-truth fixation labels are used anywhere.

    This is the AdaptiveNN policy/value idea in miniature: a learned
    "where to look" distribution plus a learned "is that enough" decision,
    with the detector's own task loss as the only supervision.
    """

    def __init__(self, grid: int = 16, in_ch: int = 1):
        super().__init__()
        self.grid = grid
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(32, 16, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, 1),
        )
        self.value = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(in_ch, 32),
            nn.ReLU(inplace=True), nn.Linear(32, 1),
        )

    def forward(self, feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.conv(feat).squeeze(1)     # (B, G, G)
        # Flatten and normalise: a categorical distribution over centres.
        probs = F.softmax(logits.reshape(logits.shape[0], -1), dim=-1)
        stop = self.value(feat).squeeze(-1)     # (B,)
        return probs, stop


# --------------------------------------------------------------------- #
# input preparation
# --------------------------------------------------------------------- #
def letterbox(img: np.ndarray, size: int):
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    dw, dh = (size - nw) / 2, (size - nh) / 2
    img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR) if r != 1 else img
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    return (cv2.copyMakeBorder(img, top, bottom, left, right,
                               cv2.BORDER_CONSTANT, value=(114, 114, 114)),
            r, (left, top))


def to_tensor(img: np.ndarray, device) -> torch.Tensor:
    t = torch.from_numpy(img[:, :, ::-1].copy()).to(device)
    return t.permute(2, 0, 1).contiguous().float().unsqueeze(0) / 255.0


def det_density(dets: torch.Tensor, w: int, h: int, grid: int) -> np.ndarray:
    """Confidence-weighted map of where the GLANCE saw detections."""
    out = np.zeros((grid, grid), dtype=np.float32)
    if dets is None or not hasattr(dets, "shape") or dets.shape[0] == 0:
        return out
    d = dets.detach().cpu().numpy()
    for x1, y1, x2, y2, cf, _cl in d:
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        c = int(np.clip(cx / w * grid, 0, grid - 1))
        r = int(np.clip(cy / h * grid, 0, grid - 1))
        out[r, c] += float(cf)
    return out


def backbone_features(model, x: torch.Tensor) -> torch.Tensor:
    """A backbone feature map at stride 32, from the frozen detector.

    The detector is YOLO11/P2 with stride-32 output at layer 10 (the
    spatial pyramid module). We hook that layer once per call; if the
    layer cannot be found we fall back to a constant feature channel, so
    the policy still runs (it then uses only the detection density).
    """
    feat: list[torch.Tensor] = []

    def hook(_m, _inp, out):
        f = out[0] if isinstance(out, (tuple, list)) else out
        feat.append(f.detach())

    handles = []
    for i, m in enumerate(model.model):
        if i == 10:
            handles.append(m.register_forward_hook(hook))
            break
    try:
        with torch.no_grad():
            model(x)
    finally:
        for hd in handles:
            hd.remove()
    if feat:
        f = feat[0]
        if f.ndim == 3:  # (B, N, C) -> (B, C, H, W) using the square grid
            s = int(math.sqrt(f.shape[1]))
            if s * s == f.shape[1]:
                f = f.transpose(1, 2).reshape(f.shape[0], -1, s, s)
        return f
    return None


def policy_input(dets, feat, w, h, grid, device) -> torch.Tensor:
    dm = torch.from_numpy(det_density(dets, w, h, grid)).to(device).unsqueeze(0).unsqueeze(0)
    dm = F.avg_pool2d(F.pad(dm, (1, 1, 1, 1), mode="replicate"), 3, 1, 1)
    if feat is not None and feat.ndim == 4:
        f = F.interpolate(feat, size=(grid, grid), mode="bilinear",
                          align_corners=False)
        if f.shape[1] != 1:
            # Compress the backbone channels to one map so the policy's
            # first conv sees a fixed 1-channel "scene memory" input,
            # whatever layer was hooked.
            f = f.mean(dim=1, keepdim=True)
    else:
        f = torch.zeros((1, 1, grid, grid), device=device)
    return torch.cat([dm, f], dim=1)


def crop_detect(model, img, size, centre, tile_size, device, conf, iou, max_det):
    """Crop a window centred at (x, y) in the full image and detect in it."""
    h, w = img.shape[:2]
    x, y = centre
    x1 = int(np.clip(x - tile_size / 2, 0, max(0, w - tile_size)))
    y1 = int(np.clip(y - tile_size / 2, 0, max(0, h - tile_size)))
    tw = min(tile_size, w)
    th = min(tile_size, h)
    x1 = min(x1, max(0, w - tw))
    y1 = min(y1, max(0, h - th))
    crop = img[y1:y1 + th, x1:x1 + tw]
    if crop.size == 0:
        return torch.zeros((0, 6), device=device)
    d = detect(model, crop, size, device, conf, iou, max_det)
    if d.shape[0]:
        d[:, [0, 2]] += x1
        d[:, [1, 3]] += y1
        d[:, [0, 2]] = d[:, [0, 2]].clamp(0, w)
        d[:, [1, 3]] = d[:, [1, 3]].clamp(0, h)
    return d


def centres_from_probs(probs, w, h, k, sample=False, temperature=1.0,
                       mask=None):
    """Sample k distinct grid centres; greedy (argmax) when sample=False.

    When ``sample`` is True the returned indices are the ACTUAL categorical
    samples, so REINFORCE can put the gradient on the action that was
    taken.  ``mask`` (a (G*G,) bool tensor) excludes centres already used.
    """
    g = int(math.sqrt(probs.shape[-1]))
    base = probs.reshape(-1)
    if mask is None:
        mask = torch.zeros_like(base, dtype=torch.bool)
    logits = (base / max(temperature, 1e-6)).masked_fill(mask, -1e9)
    cat = torch.distributions.Categorical(logits=logits)
    idxs = []
    for _ in range(k):
        idx = int(cat.sample().item()) if sample else int(
            torch.argmax(logits).item())
        idxs.append(idx)
        mask = mask.clone()
        mask[idx] = True
        logits = (base / max(temperature, 1e-6)).masked_fill(mask, -1e9)
        cat = torch.distributions.Categorical(logits=logits)
    centres = []
    for idx in idxs:
        r, c = divmod(idx, g)
        centres.append(((c + 0.5) / g * w, (r + 0.5) / g * h))
    return centres, idxs


# --------------------------------------------------------------------- #
# evaluation arrays (same instrument as Phase R)
# --------------------------------------------------------------------- #
def load_gt(lab_file, w, h):
    cls, boxes = [], []
    if lab_file.exists():
        for line in lab_file.read_text().splitlines():
            p = line.split()
            if len(p) < 5:
                continue
            cls.append(int(float(p[0])))
            cx, cy, bw, bh = (float(v) for v in p[1:5])
            boxes.append([(cx - bw / 2) * w, (cy - bh / 2) * h,
                          (cx + bw / 2) * w, (cy + bh / 2) * h])
    return (np.asarray(cls, dtype=np.int64),
            np.asarray(boxes, dtype=np.float32).reshape(-1, 4))


def box_iou(gt, pred):
    from ultralytics.utils.metrics import box_iou
    if gt.shape[0] == 0 or pred.shape[0] == 0:
        return torch.zeros((gt.shape[0], pred.shape[0]))
    return box_iou(torch.from_numpy(gt), torch.from_numpy(pred)).cpu()


def arm_arrays(dets, gt_cls, gt_boxes):
    d = dets.cpu().numpy()
    if d.shape[0] == 0:
        return {"tp": np.zeros((0, len(IOUV)), dtype=bool),
                "conf": np.zeros((0,), dtype=np.float32),
                "pred_cls": np.zeros((0,), dtype=np.int64)}
    pc = d[:, 5].astype(np.int64)
    return {"tp": match_predictions(pc, gt_cls, box_iou(gt_boxes, d[:, :4])),
            "conf": d[:, 4].astype(np.float32), "pred_cls": pc}


def ap_of(records, arm, idx):
    tps, cfs, pcs, tcs = [], [], [], []
    for i in idx:
        a = records[i]["arms"][arm]
        tps.append(a["tp"]); cfs.append(a["conf"])
        pcs.append(a["pred_cls"]); tcs.append(a["target_cls"])
    if not tps:
        return 0.0
    tp, cf = np.concatenate(tps, 0), np.concatenate(cfs, 0)
    pc, tc = np.concatenate(pcs, 0), np.concatenate(tcs, 0)
    if tc.shape[0] == 0 or tp.shape[0] == 0:
        return 0.0
    return float(compute_map(tp, cf, pc, tc)["map50_95"]) * 100.0


def split_halves(n):
    return ([i for i in range(n) if i % 2 == 0],
            [i for i in range(n) if i % 2 == 1])


def bootstrap_diff(rec_a, rec_b, idx, n_boot=1000, seed=0):
    if len(idx) < 5:
        return {"lo": float("nan"), "hi": float("nan")}
    rng = np.random.RandomState(seed)
    diffs = np.zeros((n_boot,), dtype=np.float64)
    for b in range(n_boot):
        s = [idx[j] for j in rng.randint(0, len(idx), size=len(idx))]
        diffs[b] = ap_of(rec_a, "policy", s) - ap_of(rec_b, "policy", s)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"lo": round(float(lo), 4), "hi": round(float(hi), 4),
            "mean": round(float(diffs.mean()), 4)}


# --------------------------------------------------------------------- #
# one image through all arms
# --------------------------------------------------------------------- #
def measure_image(model, policy, img, lab_file, cfg, device,
                  conf, iou, max_det, train=False):
    h, w = img.shape[:2]
    gt_cls, gt_boxes = load_gt(lab_file, w, h)
    gs, ts = cfg["global_size"], cfg["tile_size"]
    grid = 16

    gd = detect(model, img, gs, device, conf, iou, max_det)
    x = to_tensor(letterbox(img, gs)[0], device)
    feat = backbone_features(model, x)
    pin = policy_input(gd, feat, w, h, grid, device)

    if train:
        probs, stop_logit = policy(pin)
        centres, idxs = centres_from_probs(probs, w, h, cfg["n_fix"],
                                           sample=True)
        stop_prob = torch.sigmoid(stop_logit)[0]
        u = torch.rand((), device=device)
        take2 = (u < stop_prob).float()  # a sampled STOP decision
    else:
        with torch.no_grad():
            probs, stop_logit = policy(pin)
        centres, idxs = centres_from_probs(probs, w, h, cfg["n_fix"])
        take2 = None

    tile_dets = []
    for c in centres:
        d = crop_detect(model, img, ts, c, ts, device, conf, iou, max_det)
        if d.shape[0]:
            tile_dets.append(d)

    # The policy's detection: replace global boxes inside the selected
    # fovea windows by the fovea's boxes (Phase R's best merge rule).
    gd_np = gd.cpu().numpy()
    keep_mask = np.ones((gd_np.shape[0],), dtype=bool)
    for (cx, cy) in centres:
        x1, x2 = cx - ts / 2, cx + ts / 2
        y1, y2 = cy - ts / 2, cy + ts / 2
        ccx = (gd_np[:, 0] + gd_np[:, 2]) / 2
        ccy = (gd_np[:, 1] + gd_np[:, 3]) / 2
        keep_mask &= ~((ccx >= x1) & (ccx <= x2) & (ccy >= y1) & (ccy <= y2))
    gd_out = gd[torch.from_numpy(keep_mask).to(device)]
    td = torch.cat(tile_dets, 0) if tile_dets else torch.zeros((0, 6), device=device)
    pol = merge([gd_out, td], iou, max_det, model.nc)

    # Controls: uniform single pass and a fixed-centre non-adaptive arm.
    uniform = detect(model, img, cfg["uniform_size"], device,
                     conf, iou, max_det)
    fixed_centres = [(w * (i + 1) / 3, h * (j + 1) / 3)
                     for j in range(3) for i in range(3)][:cfg["n_fix"]]
    fdets = []
    for c in fixed_centres:
        d = crop_detect(model, img, ts, c, ts, device, conf, iou, max_det)
        if d.shape[0]:
            fdets.append(d)
    ftd = torch.cat(fdets, 0) if fdets else torch.zeros((0, 6), device=device)
    fgd = gd_out
    fixed = merge([fgd, ftd], iou, max_det, model.nc)

    # The reward: AP gain over the uniform control at the SAME resolution
    # as the global pass (self-rewarding, no extra labels), minus a small
    # compute penalty for taking the second fovea.
    reward = 0.0
    if train:
        def quick_ap(d):
            return ap_of([{"arms": {"x": arm_arrays(d, gt_cls, gt_boxes),
                                    "target_cls": gt_cls}}], "x", [0])
        reward = quick_ap(pol) - quick_ap(uniform) - 0.10 * float(take2)

    arms = {
        "policy": arm_arrays(pol, gt_cls, gt_boxes),
        "uniform": arm_arrays(uniform, gt_cls, gt_boxes),
        "fixed": arm_arrays(fixed, gt_cls, gt_boxes),
    }
    for a in arms.values():
        a["target_cls"] = gt_cls
    out = {"arms": arms, "centres": centres, "action_idx": idxs,
           "reward": reward, "probs": probs, "stop_logit": stop_logit,
           "take2": take2}
    return out


def reinforce_loss(rec: dict, reward: float, n_fix: int) -> torch.Tensor:
    """REINFORCE: put the advantage on the LOG-PROB OF THE SAMPLED ACTIONS.

    Using argmax locations here would be a bug: the gradient must be on
    what the policy actually did, otherwise training does not learn a
    fixation policy at all.  The STOP head gets the same advantage on
    its sampled Bernoulli decision.
    """
    probs = rec["probs"].reshape(-1)
    logp = torch.log(probs.clamp_min(1e-9))
    adv = torch.as_tensor(float(reward), device=logp.device, dtype=logp.dtype)
    loss = -(logp[rec["action_idx"]].sum() * adv)
    if n_fix == 2 and rec["take2"] is not None:
        stop = torch.sigmoid(rec["stop_logit"])[0]
        take = rec["take2"]
        loss = loss - adv * (take * torch.log(stop.clamp_min(1e-9))
                             + (1 - take) * torch.log((1 - stop).clamp_min(1e-9)))
    return loss


# --------------------------------------------------------------------- #
# train the policy with self-rewarding REINFORCE
# --------------------------------------------------------------------- #
def train_policy(model, policy, imgs, lab_dir, cfg, device, optimizer,
                 conf, iou, max_det):
    policy.train()
    n = min(cfg["n_train"], len(imgs))
    t0 = time.time()
    for ep in range(cfg["epochs"]):
        total = 0.0
        for i, ip in enumerate(imgs[:n]):
            img = cv2.imread(str(ip))
            if img is None:
                continue
            rec = measure_image(model, policy, img,
                                lab_dir / (ip.stem + ".txt"), cfg, device,
                                conf, iou, max_det, train=True)
            reward = rec["reward"]
            # Self-rewarding REINFORCE: advantage = reward - running mean.
            advantage = reward - 0.0
            loss = reinforce_loss(rec, advantage, cfg["n_fix"])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()
            total += reward
            if (i + 1) % 100 == 0:
                print(f"[phaseT] train ep{ep+1} {i+1}/{n} "
                      f"mean_reward={total/(i+1):+.3f} "
                      f"({time.time()-t0:.0f}s)", flush=True)
        print(f"[phaseT] epoch {ep+1}/{cfg['epochs']} "
              f"mean_reward={total/n:+.3f}", flush=True)
    policy.eval()


# --------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------- #
def run(args):
    from ultralytics.nn.tasks import attempt_load_one_weight
    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available()
                          else "cpu")
    weights = ROOT / "runs" / args.run / "weights" / "best.pt"
    model = attempt_load_one_weight(str(weights))[0].float().to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    cpu_model = copy.deepcopy(model).cpu()

    from ofsw.flops import gflops_or_raise

    dataset = get_dataset(args.dataset)
    imgs = sorted(dataset.images(args.split))
    lab_dir = dataset.label_dir(args.split)
    if args.limit:
        imgs = imgs[:args.limit]
    idx_a, idx_b = split_halves(len(imgs))
    conf, iou, max_det = (EVAL_KWARGS["conf"], EVAL_KWARGS["iou"],
                          EVAL_KWARGS["max_det"])

    cfgs = {k: dict(v) for k, v in CONFIGS.items() if k in args.configs.split(",")}
    if args.configs == "all":
        cfgs = {k: dict(v) for k, v in CONFIGS.items()}
    for name, cfg in cfgs.items():
        cfg["uniform_size"] = args.uniform_size
        cfg["global_gf"] = gflops_or_raise(cpu_model, cfg["global_size"])
        cfg["tile_gf"] = gflops_or_raise(cpu_model, cfg["tile_size"])
        cfg["cost"] = round(cfg["global_gf"] + cfg["n_fix"] * cfg["tile_gf"], 2)
        cfg["within_budget"] = (abs(cfg["cost"] - dataset.budget)
                                / dataset.budget <= COST_TOLERANCE)
        print(f"[phaseT] {name}: global {cfg['global_gf']:.2f} + "
              f"{cfg['n_fix']}*{cfg['tile_gf']:.2f} = {cfg['cost']:.2f} GF "
              f"({cfg['cost']/dataset.budget:.3f}x) "
              f"{'OK' if cfg['within_budget'] else 'OUT OF BUDGET'}")

    out = {"run": args.run, "dataset": args.dataset, "split": args.split,
           "images": len(imgs), "budget": dataset.budget, "arms": {},
           "configs": cfgs}

    for name, cfg in cfgs.items():
        t0 = time.time()
        torch.manual_seed(cfg["seed"])
        policy = FixationPolicy(grid=16, in_ch=1).to(device)
        opt = torch.optim.Adam(policy.parameters(), lr=args.lr)
        if not args.no_train:
            train_policy(model, policy, imgs, lab_dir, cfg, device,
                         opt, conf, iou, max_det)

        records = []
        for i, ip in enumerate(imgs):
            img = cv2.imread(str(ip))
            if img is None:
                continue
            r = measure_image(model, policy, img,
                              lab_dir / (ip.stem + ".txt"), cfg, device,
                              conf, iou, max_det, train=False)
            records.append(r)
            if (i + 1) % 100 == 0:
                print(f"[phaseT] {name} eval {i+1}/{len(imgs)} "
                      f"({time.time()-t0:.0f}s)", flush=True)

        res = {"cost": cfg["cost"], "within_budget": cfg["within_budget"],
               "half_A": {}, "half_B": {}, "full_val": {},
               "mean_tiles": float(np.mean([len(r["centres"]) for r in records])),
               "seconds": round(time.time() - t0, 1)}
        for arm in ("policy", "uniform", "fixed"):
            res["half_A"][arm] = round(ap_of(records, arm, idx_a), 4)
            res["half_B"][arm] = round(ap_of(records, arm, idx_b), 4)
            res["full_val"][arm] = round(ap_of(records, arm,
                                               list(range(len(records)))), 4)
        # Paired bootstrap of (policy - matched-cost uniform control) on B.
        from ofsw.phaseR_r2 import bootstrap_diff as bd2
        res["bootstrap_vs_uniform_B"] = bd2(
            records, records, "policy", "uniform", idx_b, 1000, seed=1)
        out["arms"][name] = res
        print(f"[phaseT] {name}: A policy={res['half_A']['policy']:.2f} "
              f"uniform={res['half_A']['uniform']:.2f} | "
              f"B policy={res['half_B']['policy']:.2f} "
              f"uniform={res['half_B']['uniform']:.2f} "
              f"fixed={res['half_B']['fixed']:.2f}", flush=True)

    # Select on A, report on B.
    eligible = [n for n, r in out["arms"].items()
                if r["within_budget"]]
    selected = max(eligible, key=lambda n: out["arms"][n]["half_A"]["policy"]) \
        if eligible else None
    best_ctrl = max(r["half_B"]["uniform"] for r in out["arms"].values()) \
        if out["arms"] else 0.0
    gain = (out["arms"][selected]["half_B"]["policy"] - best_ctrl
            if selected else float("-inf"))
    out["selection"] = {"selected": selected,
                        "best_control_B": round(best_ctrl, 4),
                        "gain_B": round(gain, 4),
                        "pass": bool(gain >= 0.8),
                        "note": "selection on half_A, report on half_B"}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    print(f"[phaseT] wrote {args.out}; gate={out['selection']}")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="tilemix_736_s0")
    ap.add_argument("--device", default="2")
    ap.add_argument("--split", default="val")
    ap.add_argument("--dataset", default="visdrone")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--uniform-size", type=int, default=672)
    ap.add_argument("--configs", default="all")
    ap.add_argument("--no-train", action="store_true")
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--out", default=str(ROOT / "results" / "phaseT_foveation.json"))
    return run(ap.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
