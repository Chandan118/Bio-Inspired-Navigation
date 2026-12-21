"""Unit test for the border weight of the merge comparison (Paper 2 plan A).

The rule under test (paper2/STRENGTHEN_PLAN.md, section A, revision 3):

    keep = conf * tanh(d / (tau * s))

with ``d`` the distance from the tile box centre to the nearest INNER edge
of the crop window, ``s`` the window side, and an edge that is also the
image border ignored.

Three cases are required by the plan: an interior box keeps nearly all of
its confidence, a box on an inner window edge is strongly reduced, and a
box on the image border is not penalised.
"""
from __future__ import annotations

import numpy as np

from ofsw.paper2_merge_compare import border_weight

TAU = 0.25
W, H = 1000, 800


def _box(cx, cy, size=20):
    return np.array([[cx - size / 2, cy - size / 2,
                      cx + size / 2, cy + size / 2]], dtype=np.float32)


def test_interior_box_keeps_confidence():
    # window inset from every image border, box at its centre
    win = (200, 100, 584, 484)                    # 384 px window
    w = border_weight(_box(392, 292), win, W, H, TAU)
    assert w.shape == (1,)
    assert w[0] > 0.95, w


def test_inner_edge_box_is_strongly_reduced():
    win = (200, 100, 584, 484)
    w = border_weight(_box(202, 292), win, W, H, TAU)   # 2 px from left edge
    assert w[0] < 0.05, w


def test_image_border_box_is_not_penalised():
    # the window's left edge IS the image border (x1 = 0)
    win = (0, 100, 384, 484)
    w = border_weight(_box(4, 292), win, W, H, TAU)
    assert w[0] > 0.95, w


def test_monotone_from_edge_to_centre():
    win = (200, 100, 584, 484)
    xs = np.linspace(200, 392, 20)
    ws = [border_weight(_box(x, 292), win, W, H, TAU)[0] for x in xs]
    assert all(b >= a - 1e-6 for a, b in zip(ws, ws[1:])), ws


def test_full_image_window_no_penalty():
    win = (0, 0, W, H)
    w = border_weight(_box(3, 3), win, W, H, TAU)
    assert w[0] == 1.0, w
