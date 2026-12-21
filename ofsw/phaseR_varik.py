"""Phase R fallback: variable-k adaptive (STAGED, not wired into the chain).

Status: STAGED ONLY. Activates ONLY if the real R2 verdict = FAIL (<+0.80 AP).
Does not touch the frozen gate (ofsw/phaseR_r2_gate.py GATE_GAIN_B = 0.80 unchanged).
Does not touch running R1 training.

Idea: fixed k=1 wastes budget on spread images and starves dense ones.
k is chosen per image from the global pass's own density mass:
  - concentrated (top tile holds >60% of detections): k=2 (spend where objects are)
  - medium: k=1 (same as g512_t448_x2k1)
  - spread (top tile holds <25%): k=0, global pass only (save wasted tile cost)

Cost rule (same as R2): total = gflops(global) + k * gflops(tile) <= budget * 1.05.
Each image's own k is budget-checked; images that would exceed fall back to k=1.
The reported number is still half-B with config NOT re-selected (same A/B discipline).

How to activate (only after real R2 FAIL):
  1. cat results/phaseR_r2_verdict.json -> confirm pass:false on REAL files
     (method_file must be results/phaseR_r2_method.json, not /tmp).
  2. Add VARIAK_CONFIGS entries to the CONFIGS dict in ofsw/phaseR_r2.py,
     or run this module's measure_variable_k() which reuses phaseR_r2's
     detect/merge/metric path.
  3. Re-run inference only (~45 min, no training).
"""

from __future__ import annotations

# The three variable-k arms, all density-selected, all within budget.
# Costs measured on P2 (ofsw.phaseR_costs): 512px = 18.90 GF, 448px = 14.33 GF.
# k=2 worst case: 18.90 + 2*14.33 = 47.56 GF — OVER budget, so k=2 is allowed
# only when the image's own density justifies it AND the run-level mean stays
# within budget; per-image over-budget images fall back to k=1.
# The gate-worthy arm is varik_capped (mean-budget enforced).
VARIAK_CONFIGS = {
    # k from density mass, capped so the RUN MEAN stays within budget
    "g512_t448_x2var": {"global_size": 512, "tile_size": 448, "grid": 2,
                        "k": "variable", "selection": "density",
                        "k_rule": "mass", "k_max": 2, "budget_enforced": True},
    # conservative: k in {0, 1} only, never over budget on any image
    # k=0 (spread) = 18.90 GF, k=1 = 33.23 GF — every image within budget
    "g512_t448_x2var01": {"global_size": 512, "tile_size": 448, "grid": 2,
                          "k": "variable", "selection": "density",
                          "k_rule": "mass", "k_max": 1, "budget_enforced": True},
}


def choose_k(n_top: int, n_total: int, k_max: int) -> int:
    """Per-image k from the global pass's own density mass. No ground truth."""
    if n_total <= 0:
        return 0
    mass = n_top / n_total
    if mass > 0.60:
        return min(2, k_max)
    if mass < 0.25:
        return 0
    return min(1, k_max)
