"""Normalized Wasserstein Distance (NWD) tiny-box loss.

Phase M Step 1 ceiling probe (NOT a contribution): a cheap, well-known
tiny-object trick with ZERO inference cost - it only changes the training
loss, so GFLOPs and latency are identical to the base architecture.

What it is
----------
    Small boxes are modelled as 2-D Gaussians ``N(m, Sigma)`` with
    ``m = (cx, cy)`` and ``Sigma = diag((w/2)^2, (h/2)^2)``.  The
    squared 2-Wasserstein distance between prediction and target is::

        W2^2 = (cx1-cx2)^2 + (cy1-cy2)^2 + ((w1-w2)/2)^2 + ((h1-h2)/2)^2

    and the similarity ``NWD = exp(-sqrt(W2^2) / C)`` replaces part of the
    CIoU term::

        box_loss = (1 - ((1-w)*CIoU + w*NWD)) * weight

    with ``w = NWD_W``.  CIoU collapses to near-zero gradient for tiny
    boxes (a 1-px shift can zero the overlap); NWD stays smooth, which is
    the whole point on VisDrone where the median object is ~14 px at
    640 px.

    ``C`` is the dataset constant.  It is set to the mean VisDrone box
    scale at 640 px (19.7 px, measured over the 343k training boxes) and
    scales linearly with the training image size, because the same
    normalized box covers more pixels at 800/1024 px::

        C = NWD_C_AT_640 * imgsz / 640

How it is wired in
------------------
    :class:`NwdDetectionLoss` subclasses Ultralytics' ``v8DetectionLoss``
    and reuses its assigner, its CIoU term and its DFL term unchanged.
    Only the box-loss scalar is blended with NWD, computed in PIXEL space
    (prediction and target multiplied back by their stride).  NWD cannot
    be computed inside ``BboxLoss``: that sees boxes in per-level cell
    units, where one constant ``C`` cannot fit strides 4 through 32 at
    once.
"""

from __future__ import annotations

import torch
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.utils.tal import make_anchors


def install_pickle_shim() -> None:
    """Make an NWD-trained checkpoint loadable, and keep new ones loadable.

    Why this exists
    ---------------
        The NWD trainer overrides the criterion by binding a bound method
        onto the model instance::

            model.init_criterion = types.MethodType(_nwd_init, model)

        Pickle serialises a bound method as ``(getattr, (obj, func.__name__))``
        - it stores the *function's* name, not the *attribute* it is bound
        to.  The function here was named ``_nwd_init`` but it was bound to
        the attribute ``init_criterion``, so unpickling the checkpoint did::

            getattr(model, "_nwd_init")

        and raised::

            AttributeError: 'DetectionModel' object has no attribute '_nwd_init'

        The checkpoint was therefore UNREADABLE - not just unusable for
        evaluation.  ``torch.load`` failed outright, so every NWD run
        (``stock_nwd``, ``p2_nwd``) was a dead artefact: it could not be
        evaluated, exported, benchmarked, or checked, and the Phase M
        Step 1 ceiling numbers for the NWD trick did not exist.

    Two different problems, two different fixes
    ---------------------------------------------
        The old checkpoints stored the name ``_nwd_init``.  They are
        repaired by giving the CLASS an attribute with that name, so the
        unpickler's ``getattr`` resolves.  The attribute is never
        *called* during evaluation - the criterion is a training-time
        object and the checkpoint's weights are plain ``DetectionModel``
        weights - so a no-op is enough to make the weights usable.

        NEW checkpoints must not have the problem in the first place.
        The fix there is in ``ofsw.train``: the criterion is selected by a
        CLASS-level method that reads the model's own ``_nwd_c``
        attribute, instead of an instance-bound method.  A class-level
        method pickles as the class's own attribute and needs no shim at
        all, so the checkpoint is readable by any process that has
        ``ofsw.nwd`` imported - and by one that has not, because the
        override is only reached when ``_nwd_c`` is set.

        This function installs the CLASS-level override (so new runs and
        new evaluations behave identically) and the legacy ``_nwd_init``
        name (so the checkpoints already on disk load).

    It is idempotent and safe to call on a process that never trains with
    NWD: the override is inert until ``_nwd_c`` is set on a model.
    """
    from ultralytics.nn.tasks import DetectionModel

    # The legacy name, for the checkpoints that were already written.
    if not hasattr(DetectionModel, "_nwd_init"):
        DetectionModel._nwd_init = lambda self: None

    # The class-level override, so a NEW checkpoint pickles cleanly.
    if not getattr(DetectionModel, "_nwd_criterion_override", None):
        # The ORIGINAL class method, kept so the override can fall back to
        # it.  Without this the override would recurse into itself.
        _stock_init_criterion = DetectionModel.init_criterion

        def _init_criterion(self):
            """The NWD criterion when the model asks for one, else the stock one.

            The model carries ``_nwd_c`` only when it was trained with the
            NWD loss, and it carries it as an ordinary instance attribute,
            so it survives pickling with the weights.
            """
            c = getattr(self, "_nwd_c", None)
            if c is None:
                return _stock_init_criterion(self)
            return NwdDetectionLoss(self, nwd_c=float(c))

        DetectionModel.init_criterion = _init_criterion
        DetectionModel._nwd_criterion_override = True


install_pickle_shim()

#: Dataset constant: mean VisDrone box scale at 640 px, in pixels.
NWD_C_AT_640 = 20.0

#: Blend weight of NWD against CIoU (0.5 / 0.5 keeps the loss scale.
NWD_W = 0.5


def nwd_similarity(pred_xyxy: torch.Tensor, target_xyxy: torch.Tensor,
                   c: float) -> torch.Tensor:
    """NWD similarity in (0, 1] for ``xyxy`` box pairs in the same units."""
    eps = 1e-7
    px1, py1, px2, py2 = pred_xyxy.chunk(4, -1)
    tx1, ty1, tx2, ty2 = target_xyxy.chunk(4, -1)
    p_cx, p_cy = (px1 + px2) / 2, (py1 + py2) / 2
    t_cx, t_cy = (tx1 + tx2) / 2, (ty1 + ty2) / 2
    p_w = (px2 - px1).clamp_min(0.0)
    p_h = (py2 - py1).clamp_min(0.0)
    t_w = (tx2 - tx1).clamp_min(0.0)
    t_h = (ty2 - ty1).clamp_min(0.0)
    w2 = ((p_cx - t_cx) ** 2 + (p_cy - t_cy) ** 2
          + ((p_w - t_w) / 2) ** 2 + ((p_h - t_h) / 2) ** 2)
    return torch.exp(-torch.sqrt(w2 + eps) / (c + eps)).squeeze(-1)


class NwdDetectionLoss(v8DetectionLoss):
    """``v8DetectionLoss`` with NWD blended into the box term.

    Everything except the box scalar is the parent's: same assigner, same
    ``tal_topk``, same classification loss, same DFL, same gain schedule.
    The difference is training-only, so a ``stock_nwd`` checkpoint has the
    stock architecture, stock GFLOPs and stock latency.
    """

    def __init__(self, model, nwd_c: float = NWD_C_AT_640,
                 nwd_w: float = NWD_W, tal_topk: int = 10):
        super().__init__(model, tal_topk=tal_topk)
        self.nwd_c = float(nwd_c)
        self.nwd_w = float(nwd_w)

    def __call__(self, preds, batch):
        """Calculate the loss with the NWD-blended box term."""
        loss = torch.zeros(3, device=self.device)  # box, cls, dfl
        feats = preds[1] if isinstance(preds, tuple) else preds
        pred_distri, pred_scores = torch.cat([xi.view(feats[0].shape[0], self.no, -1) for xi in feats], 2).split(
            (self.reg_max * 4, self.nc), 1
        )

        pred_scores = pred_scores.permute(0, 2, 1).contiguous()
        pred_distri = pred_distri.permute(0, 2, 1).contiguous()

        dtype = pred_scores.dtype
        batch_size = pred_scores.shape[0]
        imgsz = torch.tensor(feats[0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]  # image size (h,w)
        anchor_points, stride_tensor = make_anchors(feats, self.stride, 0.5)

        # Targets
        targets = torch.cat((batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["bboxes"]), 1)
        targets = self.preprocess(targets.to(self.device), batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
        gt_labels, gt_bboxes = targets.split((1, 4), 2)  # cls, xyxy
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)

        # Pboxes
        pred_bboxes = self.bbox_decode(anchor_points, pred_distri)  # xyxy, (b, h*w, 4)

        _, target_bboxes, target_scores, fg_mask, _ = self.assigner(
            pred_scores.detach().sigmoid(),
            (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
        )

        target_scores_sum = max(target_scores.sum(), 1)

        # Cls loss (unchanged)
        loss[1] = self.bce(pred_scores, target_scores.to(dtype)).sum() / target_scores_sum  # BCE

        # Bbox loss: CIoU + DFL in cell space (unchanged terms), blended
        # with NWD computed in PIXEL space on the same foreground pairs.
        # ``target_bboxes`` is still in pixels here - the division below
        # is NOT in place, unlike the parent, so the pixel version stays
        # available for the NWD term.
        if fg_mask.sum():
            loss_iou, loss_dfl = self.bbox_loss(
                pred_distri, pred_bboxes, anchor_points,
                target_bboxes / stride_tensor,
                target_scores, target_scores_sum, fg_mask,
            )
            n_anchors = fg_mask.shape[1]
            stride_sel = (stride_tensor.squeeze(-1).unsqueeze(0)
                          .expand(fg_mask.shape[0], n_anchors)[fg_mask]
                          .unsqueeze(-1))  # (M, 1)
            pred_px = pred_bboxes[fg_mask] * stride_sel
            tgt_px = target_bboxes[fg_mask]
            sim = nwd_similarity(pred_px, tgt_px, self.nwd_c).unsqueeze(-1)
            weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1)
            loss_nwd = ((1.0 - sim) * weight).sum() / target_scores_sum
            loss[0] = (1.0 - self.nwd_w) * loss_iou + self.nwd_w * loss_nwd
            loss[2] = loss_dfl

        loss[0] *= self.hyp.box  # box gain
        loss[1] *= self.hyp.cls  # cls gain
        loss[2] *= self.hyp.dfl  # dfl gain

        return loss * batch_size, loss.detach()  # loss(box, cls, dfl)
