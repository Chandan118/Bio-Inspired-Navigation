"""The ONE evaluator configuration used by every measurement in this project.

Why this exists
---------------
    PROTOCOL.md section 2 declares the evaluator:

        conf = 0.001, iou = 0.6, max_det = 300, split = val

    But the training runs did NOT use it.  ``ofsw.train`` never passed
    ``iou`` to Ultralytics, so it took the library default of **0.7**,
    while ``ofsw.eval_weather`` did pass ``iou=0.6``.

    The consequence was silent and serious: the weather table and the
    baseline table were measured with two *different* NMS settings, so
    the Phase E robustness numbers could not be compared with the Phase B
    baseline numbers at all.  The clean (severity 0.0) weather row read
    0.40865 while the Phase B stock baseline read 0.4061 - a gap caused
    by the evaluator, not by the model, and nobody could tell.

Everything that produces a number now reads its settings from here, so
the evaluator is defined exactly once.  The constants are also asserted
against ``PROTOCOL.md`` by ``ofsw.check_protocol``, so the documentation
and the code cannot drift apart again.

Changing a value here changes it for *every* measurement, past and
future.  The already-trained checkpoints are re-measured by
``ofsw.eval_all`` rather than retrained, because the weights do not
depend on the NMS threshold - only the reported metrics do.
"""

from __future__ import annotations

#: Confidence threshold of the evaluator.  Low on purpose: mAP is computed
#: over the whole precision-recall curve, so a high threshold would
#: truncate it and make the numbers depend on the threshold.
CONF = 0.001

#: NMS IoU threshold.  The protocol says 0.6.  Ultralytics' own default is
#: 0.7, which is what the training runs silently used.
IOU = 0.6

#: Maximum detections per image.
MAX_DET = 300

#: The split every number is measured on.  ``test-dev`` is touched once,
#: at the very end, and never for model selection.
SPLIT = "val"

#: Evaluation image size.  Every number in the study is measured at 640.
#:
#: The plan lists a 1024 px reference set ("stock and best x 3 seeds",
#: ~32 GPU-hours) as a REFERENCE POINT a reviewer will compare against -
#: a baseline, not a contribution, and not part of the paper-claim rule.
#: PROTOCOL.md section 9.27 records that those runs were deliberately
#: NOT done, because the GPU went where the decision depends.  This
#: comment used to say the candidate set "is re-run at 1024", which
#: contradicted the protocol and would have led a reader to look for
#: a 1024 px table that does not exist.
IMGSZ = 640

#: Evaluation batch size.
BATCH = 16

#: The keys Ultralytics' validator accepts as evaluation arguments.
#: Every tool that builds a validator uses this dict, so no tool can
#: silently fall back to a library default again.
EVAL_KWARGS = {
    "conf": CONF,
    "iou": IOU,
    "max_det": MAX_DET,
    "imgsz": IMGSZ,
    "batch": BATCH,
    "split": SPLIT,
}


def describe() -> str:
    """A one-line human description of the evaluator."""
    return (f"conf={CONF} iou={IOU} max_det={MAX_DET} "
            f"imgsz={IMGSZ} split={SPLIT}")
