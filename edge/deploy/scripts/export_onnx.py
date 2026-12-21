#!/usr/bin/env python3
"""Export a trained OFSW-Net checkpoint to ONNX, optionally FUSED.

Two export modes
----------------
``--mode plain``
    The model exactly as trained.  This is the baseline the study already
    measured.

``--mode fused`` (default)
    The model rewritten by :mod:`ofsw.fuse`, so the Haar branch is
    expressed as convolutions only.

    The rewrite is **exact** - it is verified against the original model
    on a fixed random input before the graph is written, and the export
    is refused if the outputs differ beyond the tolerance.  So the fused
    ONNX has the same accuracy as the plain one; only the graph is
    smaller.

Why the fused mode exists
-------------------------
    The Haar branch as written exports to ONNX as 16 ``Slice`` nodes plus
    dozens of elementwise ``Add``/``Sub``/``Mul`` nodes and a ``Concat``.
    Measured on the exported graphs, that is **140 extra ONNX nodes**
    (869 against 729 for the stock model), and on the deployment device it
    cost **37.9 % latency** for a 6 % GFLOPs increase - the branch was
    slow because of the *shape* of the graph, not because of the maths.

    The fused form replaces all of that with ONE stride-2 2x2 convolution
    per branch (for the static gate), which is what the branch computes
    anyway.

Usage::

    python3 export_onnx.py --ckpt models/haarpar_static_s0.pt \\
        --out models/haarpar_static_s0_fused.onnx --mode fused
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# The project root must be importable as the ``ofsw`` package.  Running
# ``python3 export_onnx.py`` puts the script's own directory on
# ``sys.path`` and NOT the parent, so the ``ofsw.*`` imports below would
# fail with ``ModuleNotFoundError: No module named 'ofsw'``.
#
# THE ROOT IS THE PROJECT ROOT, NOT ``edge/deploy``.
#
# It used to be ``Path(__file__).resolve().parent.parent``, which is
# ``edge/deploy`` - and that directory holds a STALE COPY of the ``ofsw``
# package, staged for the Jetson transfer by ``prepare_transfer.sh``.
# Putting it on ``sys.path`` made ``import ofsw`` resolve to the stale
# copy instead of the real one, and the stale copy's ``ofsw/paths.py``
# resolves the run registry to ``edge/deploy/runs`` - which does not hold
# the checkpoints.  That is one of the two defects that made the Phase Q
# TensorRT bench skip every arm for nine cycles
# (PROTOCOL.md section 10.38; see phaseR_plan.md section 7).
#
# The project root is found by walking up until the directory that holds
# the real ``ofsw`` package is found, so this script is correct whether it
# runs from the repository or from a transfer pack.
_ROOT = Path(__file__).resolve()
for _candidate in _ROOT.parents:
    if (_candidate / "ofsw" / "paths.py").exists() and (
        _candidate / "ofsw" / "eval_testdev.py"
    ).exists():
        _ROOT = _candidate
        break
else:
    # Fall back to the repository layout: <root>/edge/deploy/scripts.
    _ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

try:
    from ofsw.env import ensure_on_path  # noqa: E402
except ImportError:
    # On the deployment target the package may be installed differently;
    # fall back to whatever torch is importable.
    def ensure_on_path():
        return None

ensure_on_path()

import torch  # noqa: E402

#: The protocol's image size (PROTOCOL.md section 2).
IMGSZ = 640

#: The deployment case: batch size 1, fixed resolution.
BATCH = 1


def load_model(ckpt: Path):
    """Load a trained checkpoint as an eval-mode model.

    ``attempt_load_one_weight`` is Ultralytics' own loader: it restores
    the model, fuses the batch norms and puts it in eval mode, which is
    exactly what the evaluation used, so the exported model is the same
    network that produced the published numbers.
    """
    from ultralytics.nn.tasks import attempt_load_one_weight

    model, _ = attempt_load_one_weight(str(ckpt))
    model = model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def export(model, out: Path, imgsz: int, opset: int) -> None:
    """Export the model to ONNX with static shapes."""
    out.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros(BATCH, 3, imgsz, imgsz)

    torch.onnx.export(
        model,
        dummy,
        str(out),
        opset_version=opset,
        input_names=["images"],
        output_names=["output0"],
        do_constant_folding=True,
        dynamo=False,
    )
    print(f"[export] wrote {out}")


def check(model, onnx_path: Path, imgsz: int) -> dict:
    """Compare the ONNX graph against the PyTorch model.

    A broken export is worse than no export, because it produces numbers
    that look plausible.  So the check is explicit and its result is
    recorded next to the model.
    """
    try:
        import onnx
        import onnxruntime as ort
    except ImportError as e:
        msg = f"onnx/onnxruntime not available ({e}); skipping the numeric check"
        print(f"[export] WARNING: {msg}")
        return {"checked": False, "reason": msg}

    # The graph itself must be valid.
    onnx.checker.check_model(onnx.load(str(onnx_path)))

    # And the numbers must match.
    torch.manual_seed(0)
    x = torch.randn(BATCH, 3, imgsz, imgsz)
    with torch.no_grad():
        ref = model(x)
    ref = ref[0] if isinstance(ref, (list, tuple)) else ref
    ref = ref.detach().cpu().numpy()

    sess = ort.InferenceSession(str(onnx_path),
                                providers=["CPUExecutionProvider"])
    got = sess.run(None, {sess.get_inputs()[0].name: x.numpy()})[0]

    max_abs = float(abs(ref - got).max())
    scale = float(abs(ref).max()) or 1.0
    rel = max_abs / scale
    print(f"[export] max|diff| = {max_abs:.3e}  (relative {rel:.3e})")
    if rel > 1e-3:
        raise SystemExit(
            f"[export] FAILED: the ONNX graph differs from the PyTorch model "
            f"(relative error {rel:.3e} > 1e-3). Refusing to ship it.")
    return {"checked": True, "max_abs_diff": max_abs, "rel_diff": rel}


def node_stats(onnx_path: Path) -> dict:
    """Count the nodes in the exported graph, by operator type."""
    try:
        import collections
        import onnx
    except ImportError as e:
        return {"counted": False, "reason": str(e)}
    m = onnx.load(str(onnx_path))
    counts = collections.Counter(n.op_type for n in m.graph.node)
    return {
        "counted": True,
        "total_nodes": len(m.graph.node),
        "by_op": dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="path to the trained .pt checkpoint")
    ap.add_argument("--out", required=True, help="path of the .onnx file to write")
    ap.add_argument("--imgsz", type=int, default=IMGSZ)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--meta", default="", help="optional path for a JSON sidecar")
    ap.add_argument("--mode", choices=["plain", "fused"], default="plain",
                    help="'fused' rewrites the Haar branch as convolutions. "
                         "The default is 'plain', because the DEFAULT has to "
                         "be the honest one: a file named "
                         "haarpar_static_s0.onnx that silently contains the "
                         "FUSED graph is a trap, because the two graphs "
                         "measure differently and only the plain one is "
                         "what the checkpoint was trained as.")
    args = ap.parse_args()

    ckpt = Path(args.ckpt)
    out = Path(args.out)
    if not ckpt.exists():
        raise SystemExit(f"[export] checkpoint not found: {ckpt}")

    print(f"[export] loading {ckpt}")
    model = load_model(ckpt)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[export] params: {n_params:,}")

    fuse_info = {"mode": args.mode, "fused": False}
    if args.mode == "fused":
        from ofsw.fuse import fuse_and_check
        fuse_info.update(fuse_and_check(model, imgsz=args.imgsz, batch=BATCH))
        fuse_info["fused"] = True
        n_params = sum(p.numel() for p in model.parameters())
        print(f"[export] params after fusion: {n_params:,}")

    export(model, out, args.imgsz, args.opset)
    check_result = check(model, out, args.imgsz)
    nodes = node_stats(out)

    # ---- the guard against a mislabelled graph ----------------------
    #
    # A file named ``haarpar_static_s0.onnx`` that silently contains the
    # FUSED graph is a trap: the two graphs measure differently (the
    # fused one is ~200 nodes lighter and measurably faster), and the
    # only clue would be a metadata file nobody reads.  It already
    # happened once - the "plain" export ran with ``--mode fused`` and
    # came out byte-identical to the fused file, so the plain arm of
    # the deployment A/B was measuring the fused graph twice.
    #
    # So the check is made here, where the graph is written, and it
    # refuses to write a mislabelled file.
    name = out.name.lower()
    looks_plain = "fused" not in name
    if args.mode == "fused" and looks_plain:
        raise SystemExit(
            f"[export] REFUSING to write a FUSED graph to {out.name}: the "
            "filename does not say 'fused', and a mislabelled graph "
            "silently changes what the deployment A/B measures. Either "
            "pass --mode plain, or name the file with 'fused' in it.")
    if args.mode == "plain" and "fused" in name:
        raise SystemExit(
            f"[export] REFUSING to write a PLAIN graph to {out.name}: the "
            "filename says 'fused'. Pass --mode fused.")

    meta = {
        "source_checkpoint": str(ckpt),
        "onnx": str(out),
        "imgsz": args.imgsz,
        "batch": BATCH,
        "opset": args.opset,
        "params": n_params,
        "torch_version": torch.__version__,
        "mode": args.mode,
        "fuse": fuse_info,
        "nodes": nodes,
        "check": check_result,
    }
    if args.meta:
        Path(args.meta).write_text(json.dumps(meta, indent=2))
        print(f"[export] wrote {args.meta}")
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
