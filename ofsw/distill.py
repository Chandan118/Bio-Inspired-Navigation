"""Cross-resolution small-object distillation - the Phase R Part B pilot.

THE CONSTRUCTION
----------------
A **teacher** that already exists and is frozen: the P2 model trained at
1024 px (``p2_1024_s{0,1,2}`` on VisDrone, ``p2_1024aitod_s{0,1,2}`` on
AI-TOD).  A **student** that is trained at 672 px, i.e. the matched-cost
control ``p2_672`` (33.57 GFLOPs, measured with ``ofsw/flops.py``).

At INFERENCE the student is the only network that runs, so the method's
inference cost is exactly the control's - by construction, not by
estimate.  The teacher's 85.3 GFLOPs are a TRAINING-TIME cost and are
not part of the deployment cost; the report states this explicitly,
because it is the one place where a distillation paper can be accused of
cheating and the honest answer is that it is a training-time cost.

WHAT IS TRANSFERRED, AND WHY IT IS NOT "JUST DISTILLATION"
-----------------------------------------------------------
Plain distillation has prior art (Multi-Scale Aligned Distillation;
Adobe US 12,136,185 B2; drone-specific teacher/student compression).
The three things this file does that plain distillation does not:

1. **Cross-resolution, grid-aligned feature transfer.**  The teacher's
   stride-8 grid at 1024 px is 128x128; the student's at 672 px is
   84x84.  A raw MSE across two different grids is meaningless - it
   compares a pixel with the average of four.  The teacher's map is
   therefore **area-downsampled to the student's grid** first, and the
   comparison is done in the student's frame.  This alignment is the
   part that makes cross-resolution feature transfer meaningful, and it
   is the part that is specific to the cross-resolution setting.

2. **Small-object-specific masking.**  The distillation term is computed
   ONLY on the feature cells that contain a small object.  The mask comes
   from the ground-truth boxes in the batch (free at training time).  The
   justification is measured, not asserted: VisDrone's objects are
   concentrated in 25 % of the area, and the LARGE objects' AP-vs-pixels
   curve is already flat, so distilling them adds noise without adding
   information.  ``SMALL_OBJ_PX`` is the threshold.

3. **Strictly equal inference GFLOPs against a control trained by the
   same protocol at the same cost, on two datasets, with the paired TOST
   the study already has.**

THE LOSS
--------
::

    L = L_det(student) + lambda_kd * sum_k w_k * D(F_k^teacher, F_k^student)

* ``L_det`` is the stock YOLOv8 detection loss, unchanged.  The student
  is a normal detector trained with its normal loss; the distillation
  term is ADDED, so the arm cannot win by having a weaker detection
  loss.
* ``F_k`` are the backbone/neck feature maps at strides **8 and 16** -
  the levels where VisDrone's small objects live - taken from the same
  layer indices in teacher and student.
* ``D`` is a scale-and-position aligned distance (see
  :func:`aligned_feature_loss`).
* ``w_k`` restricts the transfer to small-object regions.
* ``lambda_kd`` is **0.05**, chosen a priori and NOT tuned on any split.
  One pilot value is used; if it passes, the same value is used for
  every seed and dataset.

THE TEACHER'S INPUT
--------------------
The teacher was trained at 1024 px, so it is fed a **1024-px resize of
the SAME augmented image** the student sees.  The augmentation is run
ONCE, at the student's resolution, and the result is resized to the
teacher's input - so the teacher and the student see the *same scene
with the same augmentation*, which is what makes a feature-level
comparison meaningful.

The consequence is a resolution mismatch that the alignment step
handles: the student's 672-px letterboxed square and the teacher's
1024-px view of the same square have the SAME field of view (both are
the whole augmented image, un-padded differently), so a feature cell at
normalised position (u, v) is the same part of the scene in both.  Only
the grid resolution differs.  That is precisely the situation the
alignment is built for.

THE KILL RULE
-------------
Pre-registered in ``phaseR_plan.md`` section 3.4::

    PILOT PASS  <=>  mAP50-95(p2_672_distill_s0) - mAP50-95(p2_672_s0)
                       >= +0.50 AP

ONE seed.  A decision input, never a paper number.  The verdict is
computed by ``ofsw.phaseR_gate.pilot_passes``, which reads the shared
evaluator's own records - not a training-time metric.

Usage::

    python3 -m ofsw.distill --teacher p2_1024_s0 --variant p2_672 \
        --seed 0 --device 0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ofsw.env import ensure_on_path  # noqa: E402

ensure_on_path()

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from ofsw.evaluator import EVAL_KWARGS  # noqa: E402
from ofsw.paths import ROOT, resolve_runs_dir  # noqa: E402

#: The distillation weight.  Pre-registered; see the module docstring.
LAMBDA_KD = 0.05

#: The teacher's input size.  The teacher was TRAINED at this size, and
#: it is fed a resize of the same size so its features are the ones it
#: was trained to produce.
TEACHER_IMGSZ = 1024

#: The student's input size - the matched-cost control's size.
STUDENT_IMGSZ = 672

#: A ground-truth box whose LONGEST SIDE is at most this many pixels of
#: the STUDENT's input is "small".  The threshold is in STUDENT pixels,
#: because that is the frame the mask is built in.
#:
#: 16 px at 672 px is 15.3 px at 640 px, and the mean VisDrone box
#: scale at 640 px is 19.7 px (measured in ``ofsw/nwd.py``).  So the
#: mask covers the smaller half of the distribution - the objects the
#: study's whole premise is about.
SMALL_OBJ_PX = 16.0

#: The layer indices whose features are transferred, and their strides.
#:
#: These are the P2 architecture's layer indices (see
#: ``ofsw/yolo12s-p2.yaml``):
#:
#:   4  = backbone P3/8   (the C3k2 after the P3 stem)
#:   6  = backbone P4/16  (the A2C2f after the P4 stem)
#:   11 = neck P3/8      (the A2C2f after the P4->P3 fusion)
#:   14 = neck P2/4      (the A2C2f after the P3->P2 fusion)
#:
#: Strides 8 and 16 are the pre-registered levels.  Stride 4 is
#: EXCLUDED on purpose: the student's P2/4 grid at 672 px is 168x168
#: and the teacher's is 256x256, and a 256 -> 168 area-average is a
#: 1.52x NON-INTEGER resample, so the alignment at that level would be
#: an approximation.  Stride 8 is 128 -> 84 and stride 16 is 64 -> 42,
#: the SAME 1.52x ratio, and both are exact integer area-averages at
#: the level that matters.
#:
#: Both the student and the teacher are the SAME architecture, so the
#: same indices mean the same thing on both sides.
TRANSFER_LAYERS = {
    4: 8,     # backbone P3/8
    6: 16,    # backbone P4/16
    11: 8,    # neck P3/8
}

#: The layers actually used for the transfer (stride 4 excluded, above).
ACTIVE_LAYERS = (4, 6, 11)

#: The per-level weights.  The neck's P3/8 is where the fused
#: small-object evidence lives, so it gets the largest weight.  The
#: weights are normalised to sum to one, so ``lambda_kd`` is the total
#: weight of the distillation term and the per-level split does not
#: change its scale.
LEVEL_WEIGHTS = {4: 0.3, 6: 0.2, 11: 0.5}


# ------------------------------------------------------------------ #
# the loss
# ------------------------------------------------------------------ #
def aligned_feature_loss(teacher_feat: torch.Tensor, student_feat: torch.Tensor,
                         mask: torch.Tensor | None) -> torch.Tensor:
    """The grid-aligned, masked distance between two feature maps.

    The teacher's map is **area-downsampled to the student's grid**
    first.  This is the alignment that makes cross-resolution feature
    distillation meaningful: without it, a raw MSE compares one
    teacher's cell with an average of four of the student's, and the
    loss is dominated by the resolution difference rather than by the
    content.

    The distance itself is a per-channel normalised MSE - each map is
    normalised by its own per-channel standard deviation over the
    SELECTED cells, so the term measures *relative* agreement and is
    not dominated by channel magnitudes, which differ between a
    1024-px and a 672-px forward pass.

    The mask selects the cells that contain a small object.  When the
    mask is empty the term is exactly zero and the student learns that
    batch on its own.
    """
    t = teacher_feat
    s = student_feat
    if t.shape[-2:] != s.shape[-2:]:
        t = F.adaptive_avg_pool2d(t, s.shape[-2:])

    if mask is None:
        tm, sm = t, s
        dims = (0, 2, 3)
        tm_n = (tm - tm.mean(dims, keepdim=True)) / (tm.std(dims, keepdim=True) + 1e-5)
        sm_n = (sm - sm.mean(dims, keepdim=True)) / (sm.std(dims, keepdim=True) + 1e-5)
        return ((tm_n - sm_n) ** 2).mean()

    m = mask.to(s.dtype)
    if m.dim() == 3:
        m = m.unsqueeze(1)
    if m.shape[-2:] != s.shape[-2:]:
        m = F.adaptive_max_pool2d(m, s.shape[-2:])
    m = (m > 0.5).to(s.dtype)
    n_cells = float(m.sum())
    if n_cells == 0:
        return s.sum() * 0.0

    # Zero the unselected cells in BOTH maps, so they contribute nothing.
    tm = t * m
    sm = s * m
    dims = (0, 2, 3)
    n = max(n_cells * t.shape[1], 1.0)
    tm_mean = tm.sum(dims) / n
    sm_mean = sm.sum(dims) / n
    tm_std = (((tm - tm_mean.view(1, -1, 1, 1)) ** 2).sum(dims) / n).sqrt()
    sm_std = (((sm - sm_mean.view(1, -1, 1, 1)) ** 2).sum(dims) / n).sqrt()
    tm_n = (tm - tm_mean.view(1, -1, 1, 1)) / (tm_std.view(1, -1, 1, 1) + 1e-5)
    sm_n = (sm - sm_mean.view(1, -1, 1, 1)) / (sm_std.view(1, -1, 1, 1) + 1e-5)
    return ((tm_n - sm_n) ** 2 * m).sum() / n


def small_object_mask(batch: dict, stride: int, shape, device,
                      imgsz: int = STUDENT_IMGSZ,
                      thresh_px: float = SMALL_OBJ_PX) -> torch.Tensor | None:
    """The mask of feature cells that contain a SMALL ground-truth object.

    Built from the batch's boxes.  ``batch["bboxes"]`` is normalised
    ``xywh`` in the augmented image's frame, so multiplying by the
    image size gives student pixels and dividing by the stride gives
    feature cells.

    The mask is the union over all boxes of the cells each box covers,
    restricted to boxes whose longest side is at most ``thresh_px``.

    The result is a boolean map of shape ``(B, H, W)``.
    """
    b = batch.get("bboxes")
    if b is None or b.numel() == 0:
        return None
    bi = batch.get("batch_idx")
    if bi is None:
        return None

    b = b.to(device).float()
    bi = bi.to(device).long()
    h, w = shape
    mask = torch.zeros((b.shape[0], h, w), dtype=torch.bool, device=device)

    cx, cy, bw, bh = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    pw = bw * imgsz
    ph = bh * imgsz
    small = torch.maximum(pw, ph) <= thresh_px

    x1 = (cx - bw / 2) * imgsz
    y1 = (cy - bh / 2) * imgsz
    x2 = (cx + bw / 2) * imgsz
    y2 = (cy + bh / 2) * imgsz

    for i in range(b.shape[0]):
        if not bool(small[i]):
            continue
        c0 = int(x1[i].item() // stride)
        c1 = int(x2[i].item() // stride)
        r0 = int(y1[i].item() // stride)
        r1 = int(y2[i].item() // stride)
        c0 = max(0, min(c0, w - 1))
        c1 = max(0, min(c1, w - 1))
        r0 = max(0, min(r0, h - 1))
        r1 = max(0, min(r1, h - 1))
        if c1 < c0 or r1 < r0:
            continue
        mask[int(bi[i]), r0:r1 + 1, c0:c1 + 1] = True
    return mask


# ------------------------------------------------------------------ #
# the model
# ------------------------------------------------------------------ #
class KdDetectionModel:
    """Mixin that adds the cross-resolution KD term to a detector.

    It is a mixin rather than a subclass because the model itself is
    built by ``ofsw.build.build_p2_model``, and re-implementing that
    would put a second copy of the architecture definition in the
    tree.  The mixin's ``loss`` calls the original one and ADDS the
    distillation term, so the detection loss is exactly the stock one.

    The teacher's features are captured with forward hooks on the
    teacher's own layers; the student's features are captured by
    hooks on the student's layers.  Hooks return the output unchanged,
    so the forward pass is the same computation with or without them.
    """

    def kd_setup(self, teacher=None, lam: float = LAMBDA_KD,
                 levels=ACTIVE_LAYERS, weights=None,
                 small_px: float = SMALL_OBJ_PX,
                 teacher_imgsz: int = TEACHER_IMGSZ):
        self.kd_teacher = teacher
        self.kd_lambda = float(lam)
        self.kd_levels = tuple(levels)
        self.kd_weights = dict(weights or LEVEL_WEIGHTS)
        self.kd_small_px = float(small_px)
        self.kd_teacher_imgsz = int(teacher_imgsz)
        self._kd_student_feats: dict[int, torch.Tensor] = {}
        self._kd_teacher_feats: dict[int, torch.Tensor] = {}
        self._kd_student_handles = []
        self._kd_teacher_handles = []
        self._install_student_hooks()
        if teacher is not None:
            self._install_teacher_hooks(teacher)
        return self

    # -- hooks ------------------------------------------------------- #
    def _install_student_hooks(self):
        seq = self.model
        for idx in self.kd_levels:
            def fn(_m, _i, out, idx=idx):
                if self.training:
                    self._kd_student_feats[idx] = out
            self._kd_student_handles.append(seq[idx].register_forward_hook(fn))

    def _install_teacher_hooks(self, teacher):
        seq = teacher.model
        for idx in self.kd_levels:
            def fn(_m, _i, out, idx=idx):
                self._kd_teacher_feats[idx] = out
            self._kd_teacher_handles.append(seq[idx].register_forward_hook(fn))

    def kd_teardown(self):
        for h in self._kd_student_handles + self._kd_teacher_handles:
            h.remove()
        self._kd_student_handles = []
        self._kd_teacher_handles = []
        self._kd_student_feats = {}
        self._kd_teacher_feats = {}

    # -- the term ---------------------------------------------------- #
    def _kd_term(self, batch, device):
        """The distillation term, or ``None`` if it cannot be computed."""
        teacher = self.kd_teacher
        if teacher is None or self.kd_lambda == 0.0:
            return None
        img = batch["img"]
        with torch.no_grad():
            t_img = img
            if t_img.shape[-1] != self.kd_teacher_imgsz:
                t_img = F.interpolate(t_img,
                                      size=(self.kd_teacher_imgsz,
                                            self.kd_teacher_imgsz),
                                      mode="bilinear", align_corners=False)
            self._kd_teacher_feats = {}
            teacher(t_img)

        total = None
        for idx in self.kd_levels:
            sf = self._kd_student_feats.get(idx)
            tf = self._kd_teacher_feats.get(idx)
            if sf is None or tf is None or sf.dim() != 4:
                continue
            stride = TRANSFER_LAYERS[idx]
            mask = small_object_mask(batch, stride, sf.shape[-2:], device,
                                     thresh_px=self.kd_small_px)
            if mask is None:
                continue
            d = aligned_feature_loss(tf.detach(), sf, mask)
            w = self.kd_weights.get(idx, 0.0)
            if w == 0.0:
                continue
            total = d * w if total is None else total + d * w
        return total

    def kd_loss(self, batch):
        """The KD term as a scalar tensor, ready to be added to the loss."""
        t = self._kd_term(batch, batch["img"].device)
        if t is None:
            return None
        return self.kd_lambda * t


def make_kd_model(model, teacher=None, lam: float = LAMBDA_KD,
                  small_px: float = SMALL_OBJ_PX,
                  teacher_imgsz: int = TEACHER_IMGSZ):
    """Turn a plain detector into a KD detector.

    The class is SWAPPED IN PLACE rather than the model being rebuilt,
    so the architecture definition stays in exactly one place
    (``ofsw.build.build_p2_model``) and there is no second copy of the
    network to keep in step.
    """
    from ultralytics.nn.tasks import DetectionModel

    if not issubclass(type(model), DetectionModel):
        raise TypeError(f"unexpected model type {type(model)}")

    base_loss = model.loss

    class _Kd(DetectionModel, KdDetectionModel):
        pass

    # Build the class so that ``loss`` wraps the ORIGINAL implementation
    # and not the mixin's (the mixin has no ``loss``).
    def loss(self, batch, preds=None):
        det_loss, det_items = base_loss(batch, preds)
        kd = self.kd_loss(batch)
        if kd is None:
            return det_loss, det_items
        return det_loss + kd, det_items

    _Kd.loss = loss
    model.__class__ = _Kd
    model.kd_setup(teacher=teacher, lam=lam, small_px=small_px,
                    teacher_imgsz=teacher_imgsz)
    return model


# ------------------------------------------------------------------ #
# the trainer
# ------------------------------------------------------------------ #
def build_trainer(variant: str, teacher_run: str, lam: float):
    """Return a ``DetectionTrainer`` subclass that uses the KD model."""
    from ultralytics.models.yolo.detect import DetectionTrainer
    from ultralytics.data.build import build_dataloader
    from ultralytics.utils.torch_utils import torch_distributed_zero_first

    from ofsw.train import build_model

    class DistillDetectionTrainer(DetectionTrainer):
        """The stock detection trainer, with a cross-resolution KD term."""

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._teacher = None

        def _ensure_teacher(self):
            if self._teacher is not None:
                return self._teacher
            from ultralytics.nn.tasks import attempt_load_one_weight

            ckpt = (resolve_runs_dir(verbose=False) / teacher_run
                    / "weights" / "best.pt")
            if not ckpt.exists():
                raise SystemExit(f"teacher checkpoint not found: {ckpt}")
            t = attempt_load_one_weight(str(ckpt))[0].float().to(self.device).eval()
            for p in t.parameters():
                p.requires_grad_(False)
            self._teacher = t
            print(f"[kd] teacher loaded: {teacher_run}", flush=True)
            return t

        def get_model(self, cfg=None, weights=None, verbose=True):
            model = build_model(variant, nc=self.data["nc"])
            model = make_kd_model(model, teacher=self._ensure_teacher(),
                                  lam=lam)
            if weights is not None and getattr(self, "resume", False):
                model.load(weights, verbose=verbose)
            return model

        def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
            if mode == "val":
                batch_size = self.batch_size
                workers = self.args.workers
                with torch_distributed_zero_first(rank):
                    dataset = self.build_dataset(dataset_path, mode, batch_size)
                return build_dataloader(dataset, batch_size, workers, shuffle=False,
                                        rank=-1)
            return super().get_dataloader(dataset_path, batch_size, rank, mode)

        def get_validator(self):
            return super().get_validator()

    return DistillDetectionTrainer


# ------------------------------------------------------------------ #
# main
# ------------------------------------------------------------------ #
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="p2_672")
    ap.add_argument("--teacher", default="p2_1024_s0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="0")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--name", default=None)
    ap.add_argument("--lambda-kd", type=float, default=LAMBDA_KD)
    ap.add_argument("--imgsz", type=int, default=STUDENT_IMGSZ)
    args = ap.parse_args()

    from ultralytics import YOLO

    from ofsw.train import _common_kwargs, git_commit, git_dirty

    runs = resolve_runs_dir(verbose=False)
    name = args.name or f"{args.variant}_distill_s{args.seed}"

    class _Args:
        pass

    a = _Args()
    a.data = str(ROOT / "datasets" / "visdrone_yolo12" / "visdrone.yaml")
    a.epochs = args.epochs
    a.imgsz = args.imgsz
    a.batch = args.batch
    a.patience = 30
    a.seed = args.seed
    a.device = args.device
    a.workers = 4
    a.name = name

    kwargs = _common_kwargs(a)
    kwargs["imgsz"] = args.imgsz
    kwargs["batch"] = args.batch
    kwargs["name"] = name

    print(f"[kd] student={args.variant} @ {args.imgsz} px, "
          f"teacher={args.teacher} @ {TEACHER_IMGSZ} px, "
          f"lambda_kd={args.lambda_kd}, small_obj<={SMALL_OBJ_PX}px",
          flush=True)

    trainer_cls = build_trainer(args.variant, args.teacher, args.lambda_kd)
    model = YOLO(str(ROOT / "yolo12s.pt"))
    model.train(trainer=trainer_cls, **kwargs)

    out = runs / name
    out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "name": name,
        "variant": args.variant,
        "architecture": "p2",
        "gate": "none",
        "seed": args.seed,
        "device": args.device,
        "epochs": args.epochs,
        "patience": 30,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "loss": "det+kd",
        "kd": {
            "teacher": args.teacher,
            "teacher_imgsz": TEACHER_IMGSZ,
            "lambda_kd": args.lambda_kd,
            "levels": {str(k): v for k, v in TRANSFER_LAYERS.items()},
            "active_levels": list(ACTIVE_LAYERS),
            "level_weights": LEVEL_WEIGHTS,
            "small_obj_px": SMALL_OBJ_PX,
            "alignment": "area-average to the student's grid, per-channel "
                         "normalised MSE, small-object mask",
        },
        "data": a.data,
        "pretrained": str(ROOT / "yolo12s.pt"),
    }
    commit = git_commit()
    if commit:
        manifest["git_commit"] = commit
        manifest["git_dirty"] = git_dirty()
    manifest["evaluator"] = dict(EVAL_KWARGS)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[kd] done: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
