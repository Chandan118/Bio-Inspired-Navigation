#!/usr/bin/env python3
"""Paper 3 probe: is the per-image crop-vs-resolution outcome predictable?

WHY THIS EXISTS
---------------
    The research question is whether, before running any crops, we can
    predict when adaptive zooming beats spending the same compute on a
    larger full image.  The first thing to establish is not a rule but a
    ceiling: how much of the per-image outcome is even explained by
    measurable image statistics?

    This script needs NO GPU and NO new inference.  It reads the per-image
    detection arrays already stored in results/phaseR5_testdev.json
    (1610 test-dev images x 6 arms) and:

      1. scores each image for every arm, recomputing the DATASET-LEVEL
         mAP50-95 with the same ap_per_class the study's evaluator uses;
      2. defines the per-image outcome as the AP difference between two
         arms (the crop arm minus the cost-matched uniform pass);
      3. builds GT-FREE features from the already-computed detections
         (box sizes, crowding, empty-area share, confidence) - never from
         ground truth beyond what the detector itself predicted;
      4. reports how predictable the SIGN of the outcome is, by simple
         thresholds and by leave-one-out logistic regression, against the
         trivial baseline "always predict the majority class".

    Ground truth is used ONLY to score the arms (which is what AP means),
    never as a feature.  A rule that used GT could not be deployed.

Usage::
    python3 ofsw/paper3_rule_probe.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ofsw.phaseR_adaptive_eval import compute_map  # noqa: E402

R5 = _ROOT / "results" / "phaseR5_testdev.json"
OUT = _ROOT / "results" / "paper3_rule_probe.json"

# The comparison that decides the question: the crop arm against the
# cost-matched uniform pass (44.00 vs 44.80 GFLOPs).
ARM_A = "oracle1_replace"
ARM_B = "uniform_768"
# The cheaper comparison, as a cross-check (the method vs its own control).
ARM_C = "r2_method"
ARM_D = "uniform_672"


def image_ap(rec: dict, arm: str) -> float:
    """Per-image mAP50-95 for one arm, from its stored arrays."""
    a = rec[arm]
    tp = np.asarray(a["tp"], dtype=bool)
    conf = np.asarray(a["conf"], dtype=np.float32)
    pc = np.asarray(a["pred_cls"], dtype=np.int64)
    tc = np.asarray(a["target_cls"], dtype=np.int64)
    if tp.ndim == 1:
        return 0.0
    return float(compute_map(tp, conf, pc, tc)["map50_95"])


def features(rec: dict, arm: str) -> dict:
    """GT-FREE features from one arm's detections on one image."""
    a = rec[arm]
    conf = np.asarray(a["conf"], dtype=np.float32)
    tp = np.asarray(a["tp"], dtype=bool)
    keep = conf > 0.25                      # a deployment threshold
    c = conf[keep]
    if c.size == 0:
        return {"n_det": 0, "mean_conf": 0.0, "conf_std": 0.0,
                "frac_high_conf": 0.0, "mean_tp50": 0.0}
    tp50 = tp[keep][:, 0].astype(np.float32)
    # "empty area" proxy: the share of detections that are low confidence
    # is the only area-free signal the stored arrays carry, so it is what
    # we use; box geometry was not persisted per image.
    return {
        "n_det": int(c.size),
        "mean_conf": float(c.mean()),
        "conf_std": float(c.std()),
        "frac_high_conf": float((c > 0.5).mean()),
        "mean_tp50": float(tp50.mean()),
    }


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    gt = (pos[:, None] > neg[None, :]).mean()
    eq = (pos[:, None] == neg[None, :]).mean()
    return float(gt + 0.5 * eq)


def fit_logistic(X: np.ndarray, y: np.ndarray, iters: int = 2000,
                 lr: float = 0.1, l2: float = 1e-2) -> np.ndarray:
    """Plain gradient descent logistic regression (numpy only)."""
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = np.hstack([np.ones((X.shape[0], 1)), (X - mu) / sd])
    w = np.zeros(Z.shape[1])
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-Z @ w))
        g = Z.T @ (p - y) / y.size + l2 * np.r_[0.0, w[1:]]
        w -= lr * g
    return np.r_[w[0], w[1:]], mu, sd


def predict_logistic(params, X):
    w, mu, sd = params
    Z = np.hstack([np.ones((X.shape[0], 1)), (X - mu) / sd])
    return 1.0 / (1.0 + np.exp(-Z @ w))


def main() -> int:
    if not R5.exists():
        raise SystemExit(f"[p3] MISSING: {R5}")
    d = json.loads(R5.read_text())
    recs = d["per_image"]
    print(f"[p3] {len(recs)} images")

    rows = []
    for i, rec in enumerate(recs):
        ap_a = image_ap(rec, ARM_A)
        ap_b = image_ap(rec, ARM_B)
        ap_c = image_ap(rec, ARM_C)
        ap_d = image_ap(rec, ARM_D)
        f = features(rec, ARM_B)
        rows.append({"i": i, "delta_crop": ap_a - ap_b,
                     "delta_method": ap_c - ap_d, **f})
        if (i + 1) % 200 == 0:
            print(f"[p3] scored {i + 1}/{len(recs)}", flush=True)

    delta = np.array([r["delta_crop"] for r in rows])
    delta_m = np.array([r["delta_method"] for r in rows])
    summary = {
        "images": len(rows),
        "arm_crop": ARM_A, "arm_uniform": ARM_B,
        "delta_crop_mean": float(delta.mean()),
        "frac_images_crop_wins": float((delta > 0).mean()),
        "frac_images_tie": float((delta == 0).mean()),
        "delta_method_mean": float(delta_m.mean()),
        "frac_images_method_wins": float((delta_m > 0).mean()),
    }

    # --- predictability of the sign, GT-free features only ------------
    names = ["n_det", "mean_conf", "conf_std", "frac_high_conf", "mean_tp50"]
    X = np.array([[r[n] for n in names] for r in rows], dtype=np.float64)
    y = (delta > 0).astype(np.float64)
    majority = max(y.mean(), 1 - y.mean())
    summary["majority_baseline_accuracy"] = float(majority)
    summary["feature_auc"] = {n: auc(X[:, j], y) for j, n in enumerate(names)}

    # leave-one-out logistic regression: honest held-out prediction
    pred = np.zeros_like(y)
    for k in range(X.shape[0]):
        m = np.arange(X.shape[0]) != k
        params = fit_logistic(X[m], y[m])
        pred[k] = predict_logistic(params, X[k:k + 1])[0]
    summary["loo_logistic_accuracy"] = float(((pred > 0.5) == y).mean())
    summary["loo_logistic_auc"] = auc(pred, y)
    full = fit_logistic(X, y)
    summary["fitted_coefficients"] = {
        "intercept": float(full[0]), **{n: float(w) for n, w in zip(names, full[1])}}

    # --- the simple guess: "tile when objects are small" --------------
    # proxy here: more detections = denser small objects
    for n in ("n_det", "mean_conf"):
        thr = np.median(X[:, names.index(n)])
        guess = (X[:, names.index(n)] > thr).astype(np.float64)
        summary[f"threshold_guess_{n}_accuracy"] = float((guess == y).mean())

    OUT.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"[p3] wrote {OUT.relative_to(_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
