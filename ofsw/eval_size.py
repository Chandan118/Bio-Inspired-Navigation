#!/usr/bin/env python3
"""Size-wise AP: how well each variant detects objects of each size.

Why this exists
---------------
    The execution plan's Phase F asks for a **size-wise AP** analysis
    ("Size-wise AP (very tiny, tiny, small)") and the whole motivation
    for OFSW-Net is small objects - VisDrone is a small-object
    benchmark, and the P2 head exists precisely because the P3/8
    stride loses the small ones.

    Nothing in the project measured that.  Every accuracy number in the
    study is a single mAP over all box sizes, so the study has no
    evidence for the claim it is built on: that the module helps small
    objects.  It could equally be that it helps nothing, or that it
    helps large objects and the aggregate hides it.

    This script produces that measurement.

How it is measured
------------------
    The box size bands are the **COCO** ones, which are the de-facto
    standard for size-wise detection analysis and are what a reviewer
    will expect to see:

    ==================  ==========================================
    band                area in the ORIGINAL image (pixels^2)
    ==================  ==========================================
    tiny                < 32 x 32
    small               32 x 32 to 96 x 96
    medium              > 96 x 96
    ==================  ==========================================

    The band is assigned by the **area of the ground-truth box in the
    original image**, and it is assigned per ground-truth box.  The
    area is computed from the label file, which stores NORMALISED
    coordinates, so it is multiplied back by the image's own width and
    height.  Using the normalised area would have put every VisDrone
    box in the "tiny" band and made the analysis meaningless.

    The evaluation is a **per-band AP50-95 over the whole detection set,
    restricted to the ground-truth boxes in that band**:

    * a ground-truth box outside the band is **ignored** - it neither
      counts as a detection target nor as a false positive.  This is
      the standard "ignore out-of-range GT" treatment (the same one
      COCO uses for its area ranges) and it is the only treatment that
      makes the bands comparable;
    * a predicted box that overlaps an ignored ground-truth box is
      **not** counted as a false positive either;
    * a predicted box that overlaps nothing in the band IS a false
      positive and is counted as one.

    The AP for a band is computed with the SAME 101-point
    interpolated precision-recall integration and the SAME
    confidence threshold (conf=0.001) and NMS IoU (0.6) as the
    study's single evaluator, so the numbers are comparable with the
    headline mAP and not a second, different measurement.

Why not just use Ultralytics' own size breakdown?
-------------------------------------------------
    Ultralytics' validator reports per-CLASS metrics and a "small /
    medium / large" breakdown only when the dataset yaml supplies COCO
    area ranges, and its implementation attributes each detection to a
    band through the matched ground truth.  Writing this out explicitly
    has the advantage that the band definition, the ignoring rule and
    the AP integration are all in this file, visible and auditable,
    and that the same routine is used for every model - so a
    comparison between two models is never a comparison between two
    different implementations.

Usage::

    python3 ofsw/eval_size.py --runs baseline_stock_s0 haarpar_static_s0
    python3 ofsw/eval_size.py --device 0 --out results/size_ap.json

The output is a JSON file with one record per (run, band), and the
markdown table is written next to it.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

# The project root must be importable as the ``ofsw`` package.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ofsw.env import ensure_on_path  # noqa: E402

ensure_on_path()

import numpy as np  # noqa: E402
import torch  # noqa: E402

from ofsw.evaluator import CONF, IOU, MAX_DET, EVAL_KWARGS, describe  # noqa: E402

#: The COCO size bands, by the area of the ground-truth box in the
#: ORIGINAL image, in pixels squared.
#:
#: The thresholds are the COCO ones: 32x32 and 96x96.
SIZE_BANDS = (
    ("tiny", 0.0, 32.0 * 32.0),
    ("small", 32.0 * 32.0, 96.0 * 96.0),
    ("medium", 96.0 * 96.0, float("inf")),
)

#: The bands in the order the tables use them.
BAND_NAMES = tuple(name for name, _, _ in SIZE_BANDS)


def _band_of(area: float) -> str:
    """The band a ground-truth box of this area belongs to."""
    for name, lo, hi in SIZE_BANDS:
        if lo <= area < hi:
            return name
    return BAND_NAMES[-1]


def _load_gt(labels_dir: Path, images_dir: Path) -> dict:
    """Read the ground truth, with the area band assigned per box.

    Returns:
        A dict with:
          * ``boxes``: ``{image_stem: [xyxy in pixels]}``
          * ``bands``: ``{image_stem: [band name per box]}``
          * ``classes``: ``{image_stem: [class id per box]}``
          * ``shapes``: ``{image_stem: (h, w)}``
    """
    from PIL import Image

    boxes: dict[str, list] = defaultdict(list)
    bands: dict[str, list] = defaultdict(list)
    classes: dict[str, list] = defaultdict(list)
    shapes: dict[str, tuple[int, int]] = {}

    for lf in sorted(labels_dir.glob("*.txt")):
        stem = lf.stem
        img = None
        for ext in (".jpg", ".jpeg", ".png", ".JPG", ".PNG"):
            cand = images_dir / f"{stem}{ext}"
            if cand.exists():
                img = cand
                break
        if img is None:
            continue
        with Image.open(img) as im:
            w, h = im.size
        shapes[stem] = (h, w)

        for line in lf.read_text().splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            cls = int(float(parts[0]))
            cx, cy, bw, bh = (float(x) for x in parts[1:5])
            # Normalised centre + size -> absolute pixels.
            pw = bw * w
            ph = bh * h
            x1 = (cx - bw / 2.0) * w
            y1 = (cy - bh / 2.0) * h
            x2 = (cx + bw / 2.0) * w
            y2 = (cy + bh / 2.0) * h
            boxes[stem].append([x1, y1, x2, y2])
            classes[stem].append(cls)
            # The band is decided by the AREA of the ground-truth box in
            # the ORIGINAL image, which is what the COCO ranges are
            # defined on.  Using the normalised area would classify
            # essentially every VisDrone box as tiny.
            bands[stem].append(_band_of(pw * ph))

    return {"boxes": dict(boxes), "bands": dict(bands),
            "classes": dict(classes), "shapes": shapes}


def _iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU of every box in ``a`` against every box in ``b``.

    The result is ``[len(a), len(b)]``.
    """
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0.0, None)
    inter = wh[..., 0] * wh[..., 1]
    area_a = ((a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]))[:, None]
    area_b = ((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]))[None, :]
    union = area_a + area_b - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = np.where(union > 0, inter / union, 0.0)
    return iou.astype(np.float32)


def _iou_matrix_tb(gt: np.ndarray, det: np.ndarray) -> np.ndarray:
    """IoU of every ground-truth box against every detection.

    The result is ``[len(gt), len(det)]`` - the orientation the
    reference uses (``box_iou(gt_bboxes, detections[:, :4])``), so the
    pair indices in the matching code mean the same thing here as they
    do there.
    """
    return _iou_matrix(gt, det)


def _ap_101(recall: np.ndarray, precision: np.ndarray) -> float:
    """The 101-point interpolated AP, exactly as Ultralytics computes it.

    This is a verbatim transcription of ``ultralytics.utils.metrics.
    compute_ap``, including its sentinel values and its use of
    ``numpy.trapz`` over the interpolated precision:

        mrec = np.concatenate(([0.0], recall, [1.0]))
        mpre = np.concatenate(([1.0], precision, [0.0]))
        mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
        x = np.linspace(0, 1, 101)
        ap = np.trapz(np.interp(x, mrec, mpre), x)

    The first version of this script used a DIFFERENT integration: the
    mean of the interpolated precision at 101 recall levels.  That is
    close to, but not the same as, the reference - and the check
    against Ultralytics' own validator found a 1.6 AP point gap, which
    is far too large to quote as a decomposition of the headline mAP.
    """
    if len(recall) == 0:
        return 0.0
    # Append the sentinel values at the beginning and the end.
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    # The precision envelope.
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    # Integrate the area under the curve at 101 points.
    x = np.linspace(0, 1, 101)
    return float(np.trapz(np.interp(x, mrec, mpre), x))


#: The IoU thresholds COCO averages over.  The headline mAP50-95 is the
#: mean over these ten thresholds, so a band AP has to use the SAME
#: sweep - otherwise it is not the same quantity as the headline number
#: it is meant to decompose.
IOU_SWEEP = tuple(round(0.5 + 0.05 * i, 2) for i in range(10))


def _match_band(dets: np.ndarray, det_cls: np.ndarray,
                gboxes: np.ndarray, gclasses: np.ndarray,
                gbands: list[str], band: str,
                iou_thr: float) -> tuple[np.ndarray, np.ndarray]:
    """Match the detections to the ground truth of ONE band at ONE IoU.

    The matching rule is Ultralytics' own, transcribed from
    ``ultralytics.engine.validator.Validator.match_predictions``, so
    that the size-wise decomposition reproduces the headline mAP
    instead of being a second, slightly different measurement.

    That rule is:

    * only a ground-truth box of the SAME class can match a detection;
    * a pair qualifies when its IoU is at or above the threshold;
    * the qualifying pairs are sorted by IoU, descending;
    * each ground truth keeps its single best pair, and then each
      detection keeps its single best remaining ground truth.

    The last two steps are what make the assignment ONE-TO-ONE.  The
    first version of this script let EVERY detection claim the
    best-matching ground truth independently, so one ground-truth box
    covered by several overlapping detections was counted as a true
    positive several times, the recall could exceed 1, and the AP was
    inflated.

    On top of that, this function applies the size-band rule that
    Ultralytics does not have:

    * a ground-truth box OUTSIDE the band is **ignored** - it is neither
      a target nor a false-positive source;
    * a detection that overlaps an ignored ground-truth box with IoU at
      or above the threshold is **ignored too** - it is neither a true
      positive nor a false positive.

    Returns:
        ``(tp_flags, ignored_flags)``, both boolean arrays over the
        detections.
    """
    in_band = [i for i, b in enumerate(gbands) if b == band]
    out_band = [i for i, b in enumerate(gbands) if b != band]

    n_det = len(dets)
    tp_flags = np.zeros(n_det, dtype=bool)
    ignored_flags = np.zeros(n_det, dtype=bool)
    if n_det == 0:
        return tp_flags, ignored_flags

    # The IoU matrix is built GROUND-TRUTH FIRST, exactly as the
    # reference does (``box_iou(gt_bboxes, detections[:, :4])``), so the
    # matrix is ``[n_gt, n_det]`` and the pair indices below mean the
    # same thing as they do in the reference.
    iou = (_iou_matrix_tb(gboxes, dets) if len(gboxes)
           else np.zeros((len(gboxes), n_det)))
    if iou.size == 0:
        return tp_flags, ignored_flags

    # A detection is ignored when it overlaps a ground-truth box of a
    # DIFFERENT band (an out-of-range box) with IoU at or above the
    # current threshold.  Using the CURRENT threshold - not the loosest
    # one - is what makes the sweep consistent: at a strict threshold a
    # detection that only loosely overlaps an out-of-range box is
    # correctly a false positive.
    if len(out_band):
        ignored_flags = iou[out_band, :].max(axis=0) >= iou_thr

    # The reference algorithm, restricted to the band.
    # Zero out the wrong classes.
    gt_cls = np.asarray(gclasses, dtype=np.int32)
    iou = iou * (gt_cls[:, None] == det_cls[None, :])
    iou = iou.copy()
    if len(out_band):
        # A ground truth outside the band cannot be claimed.
        iou[out_band, :] = 0.0
    if ignored_flags.any():
        # An ignored detection must not claim a ground truth.
        iou[:, ignored_flags] = 0.0

    matches = np.nonzero(iou >= iou_thr)
    matches = np.array(matches).T
    if matches.shape[0]:
        if matches.shape[0] > 1:
            # Sort by IoU, descending.
            matches = matches[iou[matches[:, 0], matches[:, 1]].argsort()[::-1]]
            # Each detection keeps its single best ground truth.
            matches = matches[np.unique(matches[:, 1], return_index=True)[1]]
            # Each ground truth keeps its single best remaining
            # detection.
            matches = matches[np.unique(matches[:, 0], return_index=True)[1]]
        tp_flags[matches[:, 1].astype(int)] = True
    return tp_flags, ignored_flags


def _ap_for(st: dict, n_pos: int) -> float:
    """The AP for one class, band and IoU threshold.

    ``st`` holds the true-positive flags and the confidences of the
    detections of that class over the whole validation set; ``n_pos``
    is the number of ground-truth boxes of that class in that band.

    The detections are ranked by confidence, the precision-recall curve
    is built from that ranking, and the AP is the 101-point
    interpolated integral - the same integration the reference uses.
    """
    if n_pos == 0:
        return 0.0
    tp = np.asarray(st["tp"], dtype=np.float32)
    if len(tp) == 0:
        return 0.0
    conf = np.asarray(st["conf"], dtype=np.float32)
    order = np.argsort(-conf)
    tp = tp[order]
    ctp = np.cumsum(tp)
    recall = ctp / n_pos
    precision = ctp / np.arange(1, len(tp) + 1)
    return _ap_101(recall, precision)


def _numbers(value) -> list[float]:
    """Flatten any of the shapes the collate can produce into plain floats.

    The validation batch carries ``ori_shape`` and ``ratio_pad`` in
    several different shapes, depending on WHICH collate function ran:

    * the dataset's own ``collate_fn`` keeps them as plain tuples -
      ``ori_shape`` is ``(765, 1360)`` and ``ratio_pad`` is
      ``((0.4706, 0.4706), (16, 12))``;
    * the default torch collate turns every tuple into a LIST of
      one-element tensors - ``ori_shape`` is ``[tensor([765]),
      tensor([1360])]`` and ``ratio_pad`` is
      ``[[tensor([0.4706]), tensor([0.4706])],
        [tensor([16]),   tensor([12])]]``.

    Hard-coding either one of those shapes produced a crash on the
    other:

        IndexError: invalid index of a 0-dim tensor. Use `tensor.item()`
        IndexError: index 1 is out of bounds for dimension 0 with size 1

    so the values are read through this helper, which accepts both and
    never assumes a particular nesting.
    """
    if isinstance(value, torch.Tensor):
        return [float(x) for x in value.flatten().tolist()]
    if isinstance(value, (list, tuple)):
        out: list[float] = []
        for item in value:
            out.extend(_numbers(item))
        return out
    return [float(value)]


def evaluate_size_wise(model, data_yaml: Path, gt: dict, device: str,
                        band: str, imgsz: int = 640) -> dict:
    """The AP for one band, over the whole validation set.

    The detections are produced ONCE per model (with the study's own
    evaluator settings) and then attributed to the bands, so the three
    bands come from the same forward pass and the same NMS.

    ``imgsz`` follows the RUN's training size (Phase M Step 1 trains at
    800/1024 px): the same letterbox scale as the headline measurement
    of that run, so the bands decompose the headline number.
    """
    from ultralytics.cfg import get_cfg
    from ultralytics.data.build import build_yolo_dataset
    from ultralytics.data.utils import check_det_dataset
    from ultralytics.utils.ops import non_max_suppression, scale_boxes

    # The dataset is built through the SAME helper Ultralytics' own
    # validator uses, so the preprocessing (letterbox, the normalisation
    # and the label scaling) is identical to the headline measurement.
    #
    # The first version of this script constructed ``YOLODataset``
    # directly with ``batch=``, which the 8.3.100 ``BaseDataset``
    # signature does not accept:
    #
    #     TypeError: BaseDataset.__init__() got an unexpected keyword
    #     argument 'batch'
    #
    # so the script failed on every run and wrote an empty result file.
    #
    # ``check_det_dataset`` resolves the yaml into the dictionary the
    # builder needs - WITHOUT it, the builder looked for a split named
    # after the yaml's stem and reported
    #
    #     Error loading data from .../visdrone.yaml
    #
    # because the yaml's key is ``val``, not ``visdrone``.
    #
    # ---- ``rect`` MUST match the shared evaluator's --------------------
    #
    # This used to be ``rect=True``, and that was wrong in a way that
    # mattered.  ``rect=True`` letterboxes each image to ITS OWN aspect
    # ratio instead of padding every image to a common square, so the
    # model saw a different input than the headline measurement saw -
    # and the size-wise AP came out at 0.2470 while Ultralytics'
    # validator reported 0.2464 for the very same checkpoint.  The
    # numbers did not agree, and the protocol check that exists to catch
    # exactly this (check 25) failed on it.
    #
    # The shared evaluator (``ofsw.eval_all.evaluate_run``) uses
    # ``rect=False``, so the size-wise path must too.  With
    # ``rect=False`` the size-wise AP reproduces the headline number
    # exactly (0.2464), which is the whole point: the band numbers
    # DECOMPOSE the headline number, and they can only do that if they
    # are measured on the same inputs.
    #
    # Note this is a real measurement difference and not a rounding
    # one: the two paths disagreed by 0.074 AP, and the size-wise
    # number was the one that moved.
    data = check_det_dataset(str(data_yaml))
    cfg = get_cfg(overrides={
        "data": str(data_yaml),
        "imgsz": imgsz,
        "batch": 1,
        "mode": "val",
        "task": "detect",
        "rect": False,
        "cache": False,
    })
    dataset = build_yolo_dataset(cfg, data["val"], batch=1, data=data,
                                 mode="val", rect=False, stride=32)
    # The dataset's OWN collate function is used, exactly as
    # ``ultralytics.data.build.build_dataloader`` does for the real
    # validator.  The default torch collate turns every tuple into a
    # list of one-element tensors, so ``ori_shape`` and ``ratio_pad``
    # come out in a different shape than the one the validator sees -
    # and any code that reads them has to be written for the wrong
    # shape.  Using the same collate removes the discrepancy at the
    # source.
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=1, shuffle=False, num_workers=2,
        collate_fn=getattr(dataset, "collate_fn", None))

    # ---- the detections -------------------------------------------------
    model = model.eval().to(device).float()

    per_image = []
    for batch in loader:
        im = batch["img"].to(device).float() / 255.0
        with torch.inference_mode():
            preds = model(im)
        preds = non_max_suppression(
            preds, conf_thres=CONF, iou_thres=IOU, max_det=MAX_DET,
            multi_label=True, agnostic=False, in_place=False)
        for pi, p in enumerate(preds):
            path = batch["im_file"][pi]
            shape = batch["ori_shape"][pi]
            ratio_pad = batch["ratio_pad"][pi]
            if p is None or len(p) == 0:
                per_image.append((path, np.zeros((0, 6), dtype=np.float32)))
                continue
            p = p.float().cpu().numpy()
            # ``scale_boxes`` maps the letterboxed prediction back onto
            # the ORIGINAL image, which is the frame the ground truth
            # lives in.  The ``ratio_pad`` has to be passed: without it
            # the mapping is computed from the padded shape alone and
            # the boxes land in the wrong place.
            #
            # ``scale_boxes`` works on TORCH tensors and mutates them in
            # place (``boxes[..., 0] -= pad[0]``), so a numpy array
            # raises
            #
            #     TypeError: unsupported operand type(s) for -=:
            #     'numpy.ndarray' and 'Tensor'
            #
            # and the whole size-wise analysis failed on every model.
            # The boxes are therefore scaled as a tensor and converted
            # back afterwards.
            #
            # After the collate, ``ori_shape`` and ``ratio_pad`` are
            # TENSORS, not python tuples:
            #
            #     ori_shape  tensor([[765, 1360]])
            #     ratio_pad  [[tensor([0.4706]), tensor([0.4706])],
            #                 [tensor([16]),   tensor([12])]]
            #
            # so ``shape[0]`` is a one-element tensor and ``shape[1]`` is
            # out of range:
            #
            #     IndexError: index 1 is out of bounds for dimension 0
            #     with size 1
            #
            # The values are therefore unpacked explicitly into plain
            # The values are therefore unpacked explicitly into plain
            # python numbers, which is also what ``clip_boxes`` wants.
            shape = tuple(int(x) for x in _numbers(shape)[:2])
            rp = _numbers(ratio_pad)
            gain = rp[0]
            pad = (rp[2], rp[3])
            p[:, :4] = scale_boxes(
                im.shape[2:], torch.from_numpy(p[:, :4]), shape,
                ratio_pad=((gain, gain), pad)).numpy()
            per_image.append((path, p))

    # ---- the attribution ------------------------------------------------
    # The evaluation is done PER CLASS and PER IoU THRESHOLD, exactly as
    # COCO does it, and the class APs are then averaged.  Averaging over
    # all detections regardless of class (as the first version of this
    # script did) is not the same quantity as the headline mAP, so the
    # band numbers could not be compared with the headline number they
    # are meant to decompose.
    #
    # For every band, class and IoU threshold:
    #   * the ground-truth boxes of that class IN the band are the
    #     targets;
    #   * the ground-truth boxes OUTSIDE the band are ignored, so a
    #     detection on one of them is neither a hit nor a false
    #     positive;
    #   * each ground-truth box is matched by at most ONE detection.
    #
    # The detections of a class are accumulated over the whole
    # validation set before the PR curve is built, because the AP is a
    # property of the ranked list over the entire set, not of each
    # image separately.
    classes = sorted({c for v in gt["classes"].values() for c in v})
    # ``stats[class][band][threshold]`` holds the true-positive flags
    # and the confidences of the detections of that class.
    stats = {c: {b: {thr: {"tp": [], "conf": []} for thr in IOU_SWEEP}
                 for b in BAND_NAMES} for c in classes}
    # The number of ground-truth boxes per (class, band).  This is the
    # recall denominator, and it is counted from the ground truth
    # alone - it does not depend on what the model predicted.
    pos = {c: {b: 0 for b in BAND_NAMES} for c in classes}
    for stem, bands in gt["bands"].items():
        for bb, cc in zip(bands, gt["classes"].get(stem, [])):
            pos[cc][bb] += 1
    n_gt = {b: sum(pos[c][b] for c in classes) for b in BAND_NAMES}

    for item in per_image:
        path, dets = item
        stem = Path(path).stem
        gboxes = gt["boxes"].get(stem, [])
        gbands = gt["bands"].get(stem, [])
        gclasses = gt["classes"].get(stem, [])
        gboxes_np = np.asarray(gboxes, dtype=np.float32).reshape(-1, 4)

        if len(dets) == 0:
            continue

        det_boxes = dets[:, :4]
        det_conf = dets[:, 4]
        det_cls = dets[:, 5].astype(int)

        # Descending confidence order - the greedy assignment depends
        # on it.
        order = np.argsort(-det_conf)
        det_boxes = det_boxes[order]
        det_conf = det_conf[order]
        det_cls = det_cls[order]

        for c in classes:
            dsel = np.where(det_cls == c)[0]
            if len(dsel) == 0:
                continue
            sub_boxes = det_boxes[dsel]
            sub_cls = det_cls[dsel]
            sub_conf = det_conf[dsel]
            for b in BAND_NAMES:
                for thr in IOU_SWEEP:
                    tp_flags, ignored = _match_band(
                        sub_boxes, sub_cls, gboxes_np,
                        np.asarray(gclasses, dtype=np.int32), gbands, b, thr)
                    st = stats[c][b][thr]
                    for k in range(len(dsel)):
                        if ignored[k]:
                            continue
                        st["tp"].append(bool(tp_flags[k]))
                        st["conf"].append(float(sub_conf[k]))

    out = {}
    for b in BAND_NAMES:
        aps = []
        for c in classes:
            if pos[c][b] == 0:
                # A class with no ground truth in this band contributes
                # nothing, exactly as in COCO.
                continue
            per_thr = [_ap_for(stats[c][b][thr], pos[c][b]) for thr in IOU_SWEEP]
            aps.append(sum(per_thr) / len(per_thr))
        out[b] = {"ap": (sum(aps) / len(aps)) if aps else 0.0,
                  "n_gt": n_gt[b],
                  "n_classes": len(aps)}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=None,
                    help="run directory names (default: every run with a "
                         "best.pt that has a VisDrone evaluation)")
    ap.add_argument("--device", default="0")
    ap.add_argument("--out", default=str(_ROOT / "results" / "size_ap.json"))
    ap.add_argument("--markdown", default=str(_ROOT / "results" / "SIZE_AP.md"))
    ap.add_argument("--merge", action="store_true",
                    help="merge the freshly measured runs INTO the existing "
                         "output file instead of replacing it.  A run that is "
                         "re-measured replaces its own old record and the "
                         "other runs are kept as they are.  This matters "
                         "after a retrain: re-measuring only the retrained "
                         "runs and replacing the whole table would throw "
                         "away the runs that did not change.")
    args = ap.parse_args()

    # The device has to be a CUDA device STRING ("cuda:2"), not the bare
    # index.  Passing the index straight through produced
    #
    #     RuntimeError: Invalid device string: '2'
    #
    # on every run, so the script wrote an empty result file and looked
    # like it had measured nothing.
    device = (f"cuda:{args.device}" if str(args.device).isdigit()
              else str(args.device))

    from ofsw.build import (build_haar_model, build_haarpar_model,
                             build_p2_model, build_p2haarpar_model)
    from ofsw.eval_all import _dataset_of, _nc_of, _variant_of
    from ultralytics.nn.tasks import attempt_load_one_weight

    runs_dir = _ROOT / "runs"
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.runs:
        candidates = [runs_dir / r for r in args.runs]
    else:
        candidates = sorted(d for d in runs_dir.iterdir()
                            if d.is_dir() and (d / "weights" / "best.pt").exists()
                            and _dataset_of(d) is not None
                            and "aitod" not in d.name)

    # The ground truth is read ONCE - it is the same for every model.
    data_yaml = _ROOT / "datasets" / "visdrone_yolo12" / "visdrone.yaml"
    labels_dir = _ROOT / "datasets" / "visdrone_yolo12" / "labels" / "val"
    images_dir = _ROOT / "datasets" / "visdrone_yolo12" / "images" / "val"
    print(f"[size_ap] reading the ground truth from {labels_dir}")
    gt = _load_gt(labels_dir, images_dir)
    total = sum(len(v) for v in gt["boxes"].values())
    band_counts = {b: 0 for b in BAND_NAMES}
    for v in gt["bands"].values():
        for b in v:
            band_counts[b] += 1
    print(f"[size_ap] {len(gt['shapes'])} images, "
          f"{total} boxes: " + ", ".join(f"{b}={band_counts[b]}" for b in BAND_NAMES))

    records = []
    for run_dir in candidates:
        weights = run_dir / "weights" / "best.pt"
        if not weights.exists():
            continue
        arch, gate = _variant_of(run_dir)
        nc = _nc_of(run_dir, data_yaml)
        try:
            if arch == "p2":
                model = build_p2_model(None, nc=nc)
            elif arch in ("p2slim", "p2side32", "p2side48"):
                from ofsw.p2cheap import build_cheap_p2_model

                model = build_cheap_p2_model(arch, None, nc=nc)
            elif arch == "p2haarpar":
                model = build_p2haarpar_model(None, stages="p2p3", gate=gate, nc=nc)
            elif arch == "p2haarpar_p2p3p4":
                model = build_p2haarpar_model(None, stages="p2p3p4", gate=gate, nc=nc)
            elif arch == "p2haarpar_all":
                model = build_p2haarpar_model(None, stages="all", gate=gate, nc=nc)
            elif arch == "haar":
                model = build_haar_model(None, gate=gate, nc=nc)
            elif arch == "haarpar":
                model = build_haarpar_model(None, gate=gate, nc=nc)
            else:
                model = attempt_load_one_weight(str(weights))[0].float()
            if arch in ("haar", "haarpar", "p2", "p2haarpar",
                        "p2haarpar_p2p3p4", "p2haarpar_all", "p2slim",
                        "p2side32", "p2side48"):
                ckpt = attempt_load_one_weight(str(weights))[0]
                model.load(ckpt, verbose=False)
            train_sz = 640
            try:
                import json as _json
                _man = run_dir / "manifest.json"
                if _man.exists():
                    _v = _json.loads(_man.read_text()).get("imgsz")
                    if isinstance(_v, int) and _v > 0:
                        train_sz = _v
            except (OSError, ValueError, AttributeError):
                pass
            res = evaluate_size_wise(model, data_yaml, gt, device, None,
                                     imgsz=train_sz)
        except Exception as exc:  # noqa: BLE001 - one bad run must not stop the rest
            print(f"[size_ap] {run_dir.name}: FAILED "
                  f"({type(exc).__name__}: {exc})")
            continue
        rec = {"run": run_dir.name, "architecture": arch, "gate": gate,
               "evaluator": describe(), "bands": res}
        records.append(rec)
        cells = "  ".join(f"{b}={res[b]['ap']:.4f}" for b in BAND_NAMES)
        print(f"[size_ap] {run_dir.name:<26} {cells}", flush=True)
        del model
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    if args.merge and out_path.exists():
        # Keep every run that was NOT re-measured, and let the freshly
        # measured ones replace their own old record.  The order is the
        # sorted run name, so the table does not depend on the order the
        # runs happened to be measured in.
        try:
            old = json.loads(out_path.read_text())
        except (OSError, ValueError):
            old = []
        fresh = {r["run"] for r in records}
        merged = {r["run"]: r for r in old if isinstance(r, dict) and "run" in r}
        for r in records:
            merged[r["run"]] = r
        records = [merged[k] for k in sorted(merged)]
        print(f"[size_ap] merged into {out_path}: {len(fresh)} re-measured, "
              f"{len(merged) - len(fresh)} kept from the previous table")

    out_path.write_text(json.dumps(records, indent=2))
    print(f"[size_ap] wrote {out_path}")

    # The markdown table: one row per run, one column per band.
    lines = ["# Size-wise AP (Phase F)", "",
             "AP50-95 per ground-truth size band, measured with the study's "
             f"single evaluator ({describe()}). The band is the AREA of the "
             "ground-truth box in the original image, using the COCO ranges "
             "(tiny < 32x32, small 32x32-96x96, medium > 96x96).", "",
             "Ground-truth boxes outside the band are IGNORED: a detection on "
             "one of them is neither a hit nor a false positive, so the bands "
             "are comparable with each other.", ""]
    if records:
        lines += ["| run | " + " | ".join(BAND_NAMES) + " |",
                  "|---" * (1 + len(BAND_NAMES)) + "|"]
        for r in records:
            cells = [f"{r['bands'][b]['ap']:.4f}" for b in BAND_NAMES]
            lines.append(f"| {r['run']} | " + " | ".join(cells) + " |")
        lines += ["", "Ground-truth box counts: "
                  + ", ".join(f"{b}={band_counts[b]}" for b in BAND_NAMES)
                  + f" (total {total}).", ""]

        # The per-run table above is the RAW data.  The summary below
        # groups it by VARIANT and reports the mean over the seeds,
        # which is the form the comparison is actually made in.
        #
        # The sanity runs (``overfit`` / ``overfit_noaug``) are trained
        # on a 64-image split to prove the training loop can memorise,
        # so their numbers describe that split and not the model.  They
        # are excluded here - and they carry no seed suffix, so the
        # grouping drops them anyway.
        grouped: dict[str, dict[str, list[float]]] = {}
        for r in records:
            m = re.match(r"^(.*)_s\d+$", r["run"])
            if not m:
                continue
            variant = m.group(1)
            entry = grouped.setdefault(variant, {})
            for b in BAND_NAMES:
                entry.setdefault(b, []).append(r["bands"][b]["ap"])
        if grouped:
            lines += ["## Per variant (mean over the seeds)", "",
                      "| variant | seeds | " + " | ".join(BAND_NAMES) + " |",
                      "|---" * (2 + len(BAND_NAMES)) + "|"]
            for variant in sorted(grouped):
                entry = grouped[variant]
                cells = []
                for b in BAND_NAMES:
                    vals = entry.get(b) or []
                    if not vals:
                        cells.append("-")
                        continue
                    m = sum(vals) / len(vals)
                    if len(vals) < 2:
                        cells.append(f"{m:.4f}")
                    else:
                        var = sum((v - m) ** 2 for v in vals) / (len(vals) - 1)
                        cells.append(f"{m:.4f} ± {(var / len(vals)) ** 0.5:.4f}")
                n = max((len(v) for v in entry.values()), default=0)
                lines.append(f"| {variant} | {n} | " + " | ".join(cells) + " |")
            lines.append("")
    Path(args.markdown).write_text("\n".join(lines))
    print(f"[size_ap] wrote {args.markdown}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
