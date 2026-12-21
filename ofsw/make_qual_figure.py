"""Qualitative detection figure on a real VisDrone val image.

The image is chosen by a WRITTEN RULE, not by looking for a good result:
    the first validation image (sorted by file name) with at least 30
    labelled objects.
That keeps the figure fair if a reviewer asks how it was picked.

Panels are saved separately and composited with OpenCV, so no matplotlib is
needed:
    panel_input.png   the original image, resized only for the figure
    panel_stem.png    p2_haarstem_1280_s0  predictions
    panel_plain.png   p2_s2d_1280_s0        predictions (same P2 info, S2D basis)
    zoom_*.png        the same crop of a dense region, boxes drawn on it

Run with::

    PYTHONPATH=/home/chandan/.ofsw/pylibs python3 ofsw/make_qual_figure.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ofsw.env import ensure_on_path  # noqa: E402

ensure_on_path()

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from ultralytics.nn.tasks import attempt_load_one_weight  # noqa: E402

from ofsw.flops import gflops_or_raise  # noqa: E402
from ofsw.p2haarstem import build_p2_haarstem_model  # noqa: E402

DATA = _ROOT / "datasets" / "visdrone_yolo12"
LABELS = DATA / "labels" / "val"
IMAGES = DATA / "images" / "val"
OUT = _ROOT / "figures"

STEM_RUN = _ROOT / "runs" / "p2_haarstem_1280_s0"
PLAIN_RUN = _ROOT / "runs" / "p2_s3"   # plain P2 head, 640 px (its own point)

IMGSZ = 1280         # the stem arm's operating point
PLAIN_IMGSZ = 640    # the plain P2 arm's operating point
CONF = 0.25          # display threshold (the evaluation uses 0.001)
IOU = 0.6
MIN_OBJECTS = 30     # the written rule
PANEL_W = 900        # figure width of each panel
ZOOM = (0.30, 0.30, 0.75, 0.75)  # x1,y1,x2,y2 in fractions of the image


def pick_image() -> Path:
    """First val image (sorted by name) with at least MIN_OBJECTS labels."""
    for lab in sorted(LABELS.glob("*.txt")):
        n = sum(1 for line in lab.read_text().splitlines() if line.strip())
        if n >= MIN_OBJECTS:
            img = IMAGES / (lab.stem + ".jpg")
            if img.exists():
                print(f"[fig] rule: first val image with >= {MIN_OBJECTS} objects"
                      f" -> {img.name} ({n} objects)")
                return img
    raise SystemExit("no validation image matched the rule")


def load_model(run_dir: Path, arch: str):
    """Load a checkpoint the same way ``ofsw.eval_all`` does.

    ``arch`` is ``"p2_haarstem"`` (the stem arm) or ``"p2"`` (the plain
    P2 head).  The architecture is rebuilt first and the checkpoint's
    weights are loaded on top, because the stem is a custom module and
    ``YOLO(ckpt)`` cannot rebuild it.
    """
    if arch == "p2_haarstem":
        manifest = json.loads((run_dir / "manifest.json").read_text())
        model = build_p2_haarstem_model(mode=manifest.get("gate", "haar"),
                                        levels=2, nc=10)
    elif arch == "p2":
        from ofsw.build import build_p2_model

        model = build_p2_model(None, nc=10)
    else:
        raise ValueError(arch)
    ckpt = attempt_load_one_weight(str(run_dir / "weights" / "best.pt"))[0]
    model.load(ckpt, verbose=False)
    model.float().eval()
    return model


def make_predictor(model, imgsz: int):
    """A Ultralytics predictor bound to the model, with the display settings.

    The model is a bare DetectionModel (its ``predict`` is the forward
    pass), so the predictor is set up explicitly instead of going through
    ``YOLO(...)`` - which would try to re-load a checkpoint and lose the
    custom stem.
    """
    from ultralytics.cfg import get_cfg
    from ultralytics.models.yolo.detect import DetectionPredictor

    args = get_cfg(overrides={
        "imgsz": imgsz, "conf": CONF, "iou": IOU, "save": False,
        "verbose": False, "device": "0", "task": "detect", "mode": "predict",
    })
    predictor = DetectionPredictor(overrides=args)
    predictor.setup_model(model=model, verbose=False)
    return predictor


def draw(img_bgr, boxes_xyxy, cls, conf):
    out = img_bgr.copy()
    thin = max(1, round(out.shape[1] / 900))
    for (x1, y1, x2, y2), c, p in zip(boxes_xyxy, cls, conf):
        color = (40, 200, 255)   # amber, visible on bright and dark scenes
        cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), color, thin)
    return out


def resize(bgr, width=PANEL_W):
    h, w = bgr.shape[:2]
    return cv2.resize(bgr, (width, round(h * width / w)),
                      interpolation=cv2.INTER_AREA)


def label(bgr, text):
    out = cv2.copyMakeBorder(bgr, 44, 0, 0, 0, cv2.BORDER_CONSTANT,
                             value=(255, 255, 255))
    cv2.putText(out, text, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.85,
                (0, 0, 0), 2, cv2.LINE_AA)
    return out


def crop_box(shape):
    h, w = shape[:2]
    return (int(ZOOM[0] * w), int(ZOOM[1] * h),
            int(ZOOM[2] * w), int(ZOOM[3] * h))


def zoom_crop(bgr, boxes_xyxy, cls, conf):
    x1, y1, x2, y2 = crop_box(bgr.shape)
    crop = bgr[y1:y2, x1:x2].copy()
    sel = (boxes_xyxy[:, 0] >= x1) & (boxes_xyxy[:, 1] >= y1) & \
          (boxes_xyxy[:, 2] <= x2) & (boxes_xyxy[:, 3] <= y2)
    b = boxes_xyxy[sel] - np.array([x1, y1, x1, y1])
    crop = draw(crop, b, cls[sel], conf[sel])
    return cv2.resize(crop, (PANEL_W, round(crop.shape[0] * PANEL_W / crop.shape[1])),
                      interpolation=cv2.INTER_NEAREST), int(sel.sum())


def main() -> int:
    OUT.mkdir(exist_ok=True)
    img_path = pick_image()
    img = cv2.imread(str(img_path))

    stem = load_model(STEM_RUN, "p2_haarstem")
    plain = load_model(PLAIN_RUN, "p2")

    # cost check against the paper's numbers (both at their operating size)
    for name, m, sz in (("stem", stem, IMGSZ), ("plain", plain, PLAIN_IMGSZ)):
        params = sum(p.numel() for p in m.parameters())
        gf = gflops_or_raise(m, imgsz=sz)
        print(f"[fig] {name}: {gf:.2f} GFLOPs @{sz}, {params:,} params")
    d_params = (sum(p.numel() for p in stem.parameters())
                - sum(p.numel() for p in plain.parameters()))
    print(f"[fig] param difference: {d_params:,}")

    res_stem = make_predictor(stem, IMGSZ)(source=str(img_path))[0]
    res_plain = make_predictor(plain, PLAIN_IMGSZ)(source=str(img_path))[0]
    bs = res_stem.boxes.xyxy.cpu().numpy()
    cs = res_stem.boxes.cls.cpu().numpy().astype(int)
    ps = res_stem.boxes.conf.cpu().numpy()
    bp = res_plain.boxes.xyxy.cpu().numpy()
    cp = res_plain.boxes.cls.cpu().numpy().astype(int)
    pp = res_plain.boxes.conf.cpu().numpy()
    print(f"[fig] conf>={CONF}: stem {len(bs)} detections, plain {len(bp)}")

    panels = [
        label(resize(img), "input  (VisDrone val, resized for the figure)"),
        label(resize(draw(img, bs, cs, ps)),
              f"P2 + Haar stem @1280  ({len(bs)} det, conf>={CONF})"),
        label(resize(draw(img, bp, cp, pp)),
              f"plain P2 @640  ({len(bp)} det, conf>={CONF})"),
    ]
    for name, p in zip(("input", "stem", "plain"), panels):
        cv2.imwrite(str(OUT / f"panel_{name}.png"), p)
    cv2.imwrite(str(OUT / "fig_qual_visdrone.png"),
                np.concatenate(panels, axis=0))

    x1, y1, x2, y2 = crop_box(img.shape)
    crop0 = cv2.resize(img[y1:y2, x1:x2],
                       (PANEL_W, round((y2 - y1) * PANEL_W / (x2 - x1))),
                       interpolation=cv2.INTER_NEAREST)
    z = [label(crop0, "input zoom (no boxes)")]
    for name, b, c, p in (("stem", bs, cs, ps), ("plain", bp, cp, pp)):
        crop, n = zoom_crop(img, b, c, p)
        z.append(label(crop, f"{name} zoom  ({n} det in crop)"))
    for name, p in zip(("input", "stem", "plain"), z):
        cv2.imwrite(str(OUT / f"zoom_{name}.png"), p)
    cv2.imwrite(str(OUT / "fig_qual_visdrone_zoom.png"),
                np.concatenate(z, axis=0))
    print(f"[fig] wrote {OUT / 'fig_qual_visdrone.png'} and "
          f"{OUT / 'fig_qual_visdrone_zoom.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
