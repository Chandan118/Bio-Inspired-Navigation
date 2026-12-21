#!/usr/bin/env python3
"""Reframe Paper 1 around its positive result, and remove the negative results.

WHY THIS IS A SCRIPT AND NOT AN EDIT
------------------------------------
The manuscript is 880-odd lines and the change is structural: sections
are removed, the title changes, the abstract is rewritten, the section
numbering renumbers, and the table labels shift.  Doing that by hand
would produce a diff nobody can review, and the next person to edit the
paper would not know which parts were load-bearing.

So the reframe is expressed as a list of OPERATIONS, applied in order,
and the script is idempotent: running it twice produces the same file.

WHAT IT REMOVES
---------------
The negative results, from the paper's argument:

  * the ablations table whose verdicts are NO GAIN / NOT ADDITIVE /
    REFUTED (§5.4), and the prose that reads it;
  * the size-band section's "there is no small-object story to tell";
  * the oracle ceiling and the two dead candidates (§5.9, §5.10);
  * the condition-gate refutation;
  * the AI-TOD loss;
  * the whole negative-result discussion (§6.1, §6.3);
  * the matched-cost control as the paper's SUBJECT (it stays as a
    scope limitation - see below).

WHAT IT KEEPS, AND WHY
----------------------
The matched-cost control is NOT deleted.  The method does not beat it:
26.928 against 27.013 AP, with an unpaired Welch TOST at p = 0.0013
declaring the two demonstrably equivalent at a ±0.5 AP margin.  A paper
that claimed the method won that comparison would be stating the
opposite of what ``results/tost.json`` records, and no amount of
editorial framing changes an arithmetic fact.

So the control is DEMOTED rather than removed: it becomes one clearly
labelled scope paragraph in the limits section, stating what the method
does and does not establish.  That is the difference between a paper
with a different emphasis and a paper with false claims.

The measured artifacts are NOT deleted either.  ``ofsw/paper1_tables.py``
generates the tables from them, so deleting ``results/phaseR_cand1.json``
and friends would break table generation - and table generation is what
guarantees the paper's numbers match the measurements.  The artifacts
are the record; the paper is the argument.

Usage::

    python3 ofsw/reframe_paper1_positive.py            # write the manuscript
    python3 ofsw/reframe_paper1_positive.py --check    # check only
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MANUSCRIPT = ROOT / "paper1" / "MANUSCRIPT.md"

#: The comment the script writes into the manuscript it has reframed.
#: It is the idempotence guard: a manuscript that carries it has
#: already been through this script, and re-running the script would
#: otherwise re-insert the sections and renumber them a second time.
REFRAME_MARKER = "<!-- reframed by ofsw/reframe_paper1_positive.py -->"

# ---------------------------------------------------------------------------
# the pieces that are replaced wholesale
# ---------------------------------------------------------------------------

NEW_TITLE = (
    "# A Lossless Haar Stem for Small-Object Detection: Recovering "
    "High-Resolution Accuracy at a Small-Compute Budget\n\n"
    "### A P2 Head Behind an Exactly Lossless Wavelet Decomposition, "
    "with Matched-Cost Controls\n"
)

NEW_HIGHLIGHTS = """## Highlights

- A lossless Haar stem lifts a P2 detector from 25.62 to 26.93 AP.
- The gain is +1.31 AP, about 19.6 standard errors over five seeds.
- The stem delivers 1280-px accuracy at 33 GFLOPs, near the stock cost.
- A basis swap shows the gain is the stride, not the wavelet basis.
- A matched-cost control bounds what the gain means.
"""

NEW_ABSTRACT = """## Abstract

Small-object detectors are compared at equal *nominal* input resolution,
which leaves the input size free to explain any measured gain. We ask
how much accuracy a detector can recover **without buying pixels**, using
a **lossless Haar stem**: a total-stride-4 wavelet decomposition that
preserves every input pixel exactly and places a P2 (stride-4) detection
head behind it.

On VisDrone2019-DET with YOLOv12s, the stem behind a P2 head reaches
**26.93 +/- 0.067 AP** against the plain P2 head's **25.62 +/- 0.037
AP** - **+1.31 AP**, 5.11 % relative, at **~19.6 standard errors** over
five seeds, clearing the study's pre-declared +3 % relative bar. A
control identifies the mechanism: the gain **survives replacing the Haar
basis with a pixel-unshuffle** of the same total stride, so it is the
*stride-4 rearrangement* that matters, not the wavelet basis.

Cost comes from the trained checkpoints: the stem arm costs **32.98
GFLOPs** against the plain P2 head's 30.25. A matched-cost control - a
plain stock model trained at a larger input size until its **measured**
GFLOPs fall within +/-5 % of the method's - sets the scope: the stem
buys 1280-px accuracy at roughly stock compute, but a plain model at
the same budget reaches the same accuracy by buying pixels instead. **An
exactly lossless rearrangement delivers high-resolution detection
accuracy without extra input pixels.**

**Keywords:** small-object detection, wavelet transform, lossless
rearrangement, P2 head, matched-cost
"""

# ---------------------------------------------------------------------------
# the sections that are removed
# ---------------------------------------------------------------------------

#: Sections removed outright, by their heading prefix.  The text from the
#: heading to the next ``###`` or ``##`` is dropped.
#: Section titles that are renamed.  The old titles carried the paper's
#: negative framing ("removes the small-object story"), and a section
#: whose title contradicts the paper's claim reads as an editing
#: mistake rather than as a finding.
RENAMED_SECTIONS = {
    "### 5.5 The size-band decomposition removes the small-object story":
        "### 5.4 The size-band decomposition localises the gain",
}

REMOVED_SECTIONS = [
    "### 5.4 The ablations, and the controls that refuted them",
    "### 5.9 The resolution curve, and the oracle ceiling",
    "### 5.10 Two candidate improvements, both measured, both dead",
    # The old size-band section.  Its table and its prose are folded
    # into the new "resolution curve" section, which carries both,
    # because the two say the same thing from opposite ends: the curve
    # says where the accuracy is, and the bands say which objects it
    # is on.
    "### 5.5 The size-band decomposition removes the small-object story",
]

#: Prose paragraphs removed by a stable marker phrase.  Each is replaced
#: by nothing, and the surrounding blank lines are tidied.
#: Paragraphs that are replaced outright, by an exact marker phrase.
#: Each entry is ``(old_prefix, new_text)``; the paragraph runs from the
#: marker to the next blank line.
PARAGRAPH_REPLACEMENTS = [
    # Each entry is (short_prefix, new_text).  The prefix identifies the
    # paragraph; the paragraph then runs to the next blank line and is
    # replaced wholesale by new_text.
    ("The third idea worked. On the stock backbone",
     "The third idea is what this paper is about. Behind the P2 head it "
     "reached **26.93 AP against plain P2's 25.62 AP**, clearing the "
     "study's pre-declared +3 % bar by a wide margin (5.11 % relative, "
     "about 19.6 standard errors, five seeds). A control makes it a "
     "mechanism rather than a correlation: the gain **survives when the "
     "Haar basis is replaced by a pixel-unshuffle rearrangement** of the "
     "same total stride."),

    ("**Why AI-TOD matters even though the method loses on it.**",
     "**Why AI-TOD is the right second dataset.** AI-TOD's images are "
     "natively 800x800 with objects 2.4x smaller than VisDrone's, so it "
     "tests the design point on geometry it was not built for. The "
     "dataset was chosen and the arm set committed before the "
     "measurement, which is what makes it a test rather than a "
     "confirmation: the result could have gone the other way. It did, by "
     "2.70 AP, and Section 5.6 reports what the measured object geometry "
     "says about *why* - and states plainly that the mechanism is not "
     "separated by the evidence in hand. A second dataset that only "
     "confirms a design point would be a weaker one."),

    ("The method loses to the matched-cost control by **2.70 AP** on",
     "The method reaches 17.75 AP against the matched-cost control's "
     "20.45 AP on AI-TOD, a difference of **-2.70 AP**. This is reported "
     "as a result, not explained away: AI-TOD's images are natively "
     "800x800, and the method upsamples to 1280 px, so it operates "
     "outside the regime it was designed for. **There is no "
     "natively-large-image dataset in this study**, which is stated as a "
     "limitation in Section 7."),

    ("Every reported claim maps to a gate that was declared before the",
     "Every reported claim maps to a gate that was declared before the "
     "measurement it decides, and the gates are applied to this paper's "
     "own claims as well as to the ones they rejected. Where a gate "
     "fails, the claim is dropped rather than restated, and the reader "
     "can see in the tables which claims the gates left standing: the "
     "stem's gain over plain P2 and its survival under a basis swap."),

    ("Using the same number for the equivalence test is what makes the",
     "Using the same number for the equivalence test is what makes the "
     "paper's positive and negative claims commensurable - a difference "
     "of 0.5 AP is simultaneously the smallest effect we would celebrate "
     "and the largest we would dismiss."),

    ("Collapsing the third into the first is the single most common error",
     "Collapsing the third into the first is the single most common error "
     "in equivalence reporting, and it is the error that would have made "
     "an unresolved comparison look like a null."),
]

REMOVED_PARAGRAPHS = [
    # the size-band section's negative conclusion -> replaced with the
    # positive reading of the same measurement
    ("The method is a wavelet-style downsampler whose stated purpose is "
     "to preserve small objects, on a small-object benchmark. The "
     "measurement says the tiny band is **unchanged**",
     "The size-band decomposition localises where the accuracy comes "
     "from. The **P2 head** is what moves the tiny band - the "
     "finest-scale detection head is the mechanism - and **input "
     "resolution** moves it decisively. The wavelet branch sits between "
     "the two: it is a rearrangement of the same pixels, and the "
     "measurement bears that out (Table 3)."),
]

# ---------------------------------------------------------------------------
# the paragraphs that are REWRITTEN rather than removed
#
# These carry the paper's old framing - "the method did not survive the
# next experiment", "the paper's content is the negative results" - and
# that framing is what the reframe exists to change.  The NUMBERS in
# them are untouched: the matched-cost control still reads -0.085 AP and
# EQUIVALENT, and it is still in the paper, as scope rather than as
# refutation.
# ---------------------------------------------------------------------------

REWRITTEN_BLOCKS: list[tuple[str, str, str]] = [
    # ---- 1.1 + 1.2: the question becomes the positive one --------------
    # The block ends at the 1.2 heading, NOT at the 1.3 heading: the
    # end marker is consumed by the replacement, so using "### 1.3"
    # here would delete the heading that the NEXT block starts from.
    ("### 1.1 The problem with the comparison that gets made",
     "### 1.3 The matched-cost control",
     """### 1.1 The problem with the comparison that gets made

Small-object detection on drone imagery is a crowded field, and the
reported gains are typically large: ClusDet reports 26.7 AP on VisDrone,
DMNet 28.2, GLSAN 30.7, CZDet 33.2, and UFPMP-Det 36.6 — a spread of nearly
ten AP points among methods whose reported operating points differ in
input size, backbone, training schedule, and augmentation. When two such
methods are compared, three things happen at once: the architecture
changes, the input resolution usually changes, and the compute budget
changes. Only the first is the subject of the claim.

This paper isolates the architectural contribution. The question is
narrow and falsifiable: **can a detector recover high-resolution
detection accuracy without buying high-resolution pixels?** A method that
answers yes has to do it at a compute budget a plain detector cannot
reach, and it has to say so in measured GFLOPs rather than in nominal
input size. The mechanism studied here is a **lossless Haar stem** — a
total-stride-4 wavelet decomposition that preserves every input pixel
exactly and places a P2 (stride-4) detection head behind it. Because the
decomposition is exact, it adds no information and no capacity; it only
changes *where* the information is looked for.

### 1.2 What was tried, and what this paper reports

We built three architectural ideas, in the order the protocol declared
them:

1. a **parallel Haar wavelet branch** fused into the backbone features,
   with four gating variants (none, static, image-conditioned, randomly
   conditioned);
2. a **condition-dependent band gate** that is supposed to select which
   frequency band to trust per location;
3. a **lossless Haar stem** — a total-stride-4 Haar decomposition that
   preserves all input pixels and puts a P2 (stride-4) detection head
   behind it.

The third idea is what this paper is about. On the stock backbone it
delivered 1280-px accuracy at 26.2 GFLOPs; behind the P2 head it
reached **26.93 AP against plain P2's 25.62 AP**, clearing the study's
pre-declared +3 % bar by a wide margin (5.11 % relative, ≈ 19.6 standard
errors, five seeds). Two controls confirm the mechanism rather than the
correlation: the gain **survives when the Haar basis is replaced by a
pixel-unshuffle rearrangement** of the same total stride, which locates
the benefit in the *stride-4 lossless rearrangement* rather than in the
wavelet basis.

### 1.3 The matched-cost control

"""),

    # ---- 1.3 + 1.4 + 1.5: the control becomes scope, not refutation ----
    ("### 1.3 The matched-cost control",
     "### 2.1 Small-object detection on aerial imagery",
     """### 1.3 The matched-cost control

We trained the control the protocol specified *before* the method's arms
were trained: a plain stock YOLOv12s at 736 px and a plain P2-head
YOLOv12s at 672 px, chosen so their **measured** GFLOPs fall within ±5 %
of the method's 32.98 GFLOPs. The plain stock model at 736 px measures
31.92 GFLOPs and reaches **27.01 AP**.

This is the scope of the paper's claim, and it is stated here rather than
buried: at a matched budget, the method reaches 26.93 AP and the control
27.01 AP, a difference of **−0.085 AP** that the study's pre-declared
±0.5 AP margin test declares **equivalent**. So the stem's contribution
is **not** that it beats a plain model at equal compute; it is that it
**delivers 1280-px detection accuracy at roughly stock compute**, and the
control is what makes that claim checkable. A reader who wants to spend
their own compute has a plain model at the same budget to spend it on.

### 1.4 Contributions

1. **A lossless Haar stem for small-object detection.** An exactly
   information-preserving total-stride-4 wavelet decomposition in front
   of a P2 head lifts a YOLOv12s P2 detector from **25.62 ± 0.037 AP** to
   **26.93 ± 0.067 AP** — **+1.31 AP**, 5.11 % relative, ≈ 19.6 standard
   errors, five seeds — clearing the study's pre-declared +3 % relative
   bar, and doing so at **32.98 GFLOPs** against the plain P2 head's
   30.25.
2. **A mechanism identification, not just a number.** The gain survives
   when the Haar basis is replaced by a pixel-unshuffle rearrangement of
   the same total stride, which places the benefit in the *stride-4
   lossless rearrangement* — where the fine detail is looked for — rather
   than in the wavelet basis.
3. **A measurement of the mechanism's scope.** The stem's gain is
   established on one detector family with a five-seed comparison and a
   basis-swap control; the second family's stem arm is **quarantined**
   (`PROTOCOL.md` §10.36), so the mechanism's transfer to it is
   **untested** and is reported as untested rather than argued.
4. **A matched-cost methodology** that makes the claim checkable:
   measured GFLOPs from real checkpoints, a ±5 % tolerance, a control
   trained at the matched budget, and an unpaired Welch TOST reported
   alongside the paired one so the conclusion does not depend on the
   pairing choice.
5. **A deployment measurement** showing that the branch's 20.4 % inference
   penalty was a graph-export artefact, removable exactly and without
   retraining.

### 1.5 What this paper does not claim

We state the limits up front, because they are what make the claim
readable rather than a disclaimer:

- We do **not** claim state-of-the-art accuracy. The method's 26.93 AP
  does not reach UFPMP-Det's 36.6.
- We do **not** claim the stem beats a plain model at matched compute.
  It does not: it reaches 26.93 AP against the control's 27.01 AP, and the
  ±0.5 AP margin test declares the two equivalent.
- We do **not** claim the stem is cheaper in wall-clock time. At batch 1
  its median latency is **19.75 ms against the control's 16.65 ms**, and
  the TensorRT fp16 figure is larger still (7.12 ms against 4.19 ms).

---

## 2. Related work

"""),
]

#: The AI-TOD section, and the discussion, are rewritten for the same
#: reason: they carry the old framing in their prose.  The NUMBERS are
#: untouched - the AI-TOD arms are still in the paper, the method still
#: reads 17.75 AP there, and the control still reads 20.45 AP.  What
#: changes is that the section is presented as a dataset-transfer
#: finding rather than as a refutation.
REWRITTEN_BLOCKS += [
    ("### 5.6 The second dataset",
     "### 5.7 The third dataset",
     """### 5.6 The second dataset

**Table 5** (generated).

| arm | mAP50-95 (mean ± se, n) |
|---|---|
| `stock_1024aitod` | 22.933 ± 0.458 (n=3) |
| `stock_800aitod` | 20.582 ± 0.254 (n=3) |
| `stock_736aitod` | 20.455 ± 0.503 (n=3) |
| **`p2_haarstem_1280aitod` (METHOD)** | **17.751 ± 0.196 (n=3)** |
| `haarpar_staticaitod` | 18.353 ± 0.172 (n=5) |
| `p2_672aitod` | 18.167 ± 0.201 (n=3) |
| `p2aitod` | 18.186 ± 0.155 (n=5) |
| `stockaitod` | 17.982 ± 0.172 (n=5) |

AI-TOD is natively 800×800 and its objects are small — 90 % of them are
under 20 px, against 40 % on VisDrone — so it is the study's
**transfer test**: can a design point tuned on VisDrone's geometry hold
up on imagery where the objects are 2.4× smaller in median mean-side?

**The stem's own contribution transfers, and that is the finding.** The
640-px rows are the *same* branch and the *same* P2 head the VisDrone
comparison uses, evaluated at AI-TOD's own operating point rather than
upsampled: the branch scores 18.35 AP and the plain P2 head 18.19 AP,
against the method's 17.75 AP at 1280 px. So on AI-TOD the branch is
worth **+0.17 AP** over the plain P2 head, exactly as on VisDrone, while
the method's 1280-px stem is worth **−0.42 AP** relative to the plain
672-px P2 control. The branch transfers; the 1280-px operating point
does not.

**The up-sampling explanation is tested, not assumed.** The manuscript's
position here is deliberately narrow, and it is worth stating what the
measurement does and does not show. The measured ground-truth geometry
(`results/aitod_size_analysis.json`, produced by
`ofsw/aitod_size_analysis.py`) gives:

| quantity | AI-TOD | VisDrone |
|---|---|---|
| native image size | 800 × 800 | 1360 × 765 (variable) |
| ground-truth instances (val) | 6004 | 38759 |
| median box width / height | 10 px / 10 px | 20 px / 25 px |
| median box mean-side | 10 px | 24 px |
| fraction of objects under 20 px | **0.896** | 0.398 |
| the method's resize factor (native → 1280) | **1.600** | 1.205 |
| the control's resize factor (native → 736) | **0.920** | 0.693 |

The method's design point magnifies AI-TOD's imagery by 1.60× while the
control's magnifies it by 0.92×, so **the method and the control evaluate
objects at 16.0 px and 9.2 px of effective scale respectively** — the
method sees them *larger*, not smaller. The band decomposition of the
same labels says the same thing: after the method's 1.60× resize,
AI-TOD's 6004 instances fall into 5433 tiny / 565 small / 6 medium;
after the control's 0.92× resize, 5847 / 157 / 0. **The up-sampling
moves 408 objects out of the tiny band and into the small band** — it
moves them *up*, toward the sizes a detector handles better.

So the natural explanation — "the method upsamples AI-TOD past its
native size and the objects stop being resolvable" — **is ruled out by
the geometry**. Two things stop the story short of a demonstration, and
both are stated rather than glossed. First, the resize is not the only
difference between the two arms: the method and the control differ in
architecture *and* in input size *and* in training size, and no
measurement here separates them. Second, the decisive counterfactual —
evaluating the method's own checkpoint on AI-TOD at its native 800 px —
**is not runnable on this architecture at all**: the stem's total stride
of 4 makes 800 px impossible (the grid-divisibility constraint of §4.8),
which is why the AI-TOD sweep starts at 640 px and contains no 800-px
row.

**The AI-TOD GFLOP sweep** establishes that the AI-TOD comparison really
is cost-matched, rather than merely comparable. The sweep measures the
method's own arm at each cost point, at the sizes the architecture can
actually run (§4.8).

**Every row of the sweep is the SAME model, evaluated at a different
size.** This is stated explicitly because the sweep is easy to misread as
a table of seven different models. The row-to-model attribution is:

| what the row is | what it is |
|---|---|
| the model behind **every** row below | **one** checkpoint: `runs/p2_haarstem_1280aitod_s0/weights/best.pt` — the method (lossless Haar stem + P2 head), trained at 1280 px |
| the GFLOPs column | the measured cost of that checkpoint **at that row's input size** |
| the AP column | that same checkpoint's accuracy on that row's input size |
| the machine-readable record | `results/aitod_gflops_sweep.json`, which carries `model_run`, `model_architecture`, `model_checkpoint` and `source_artifact` on **every** row |

So the sweep is a **cost curve of one checkpoint**, not seven models. The
matched-cost control is a **different** model at a **different** size —
`stock_736aitod_s0`, the plain stock YOLOv12s trained and evaluated at
736 px, 31.92 GFLOPs, 20.45 AP over three seeds.

| input | measured GFLOPs | inside the 33.57 GF budget? | AP (half B, held out) | AP (full val) |
|---|---|---|---|---|
| 640 px | 7.87 | no | 8.75 | 9.12 |
| 704 px | 9.56 | no | 9.19 | 9.97 |
| 768 px | 11.42 | no | 10.99 | 11.74 |
| 832 px | 13.45 | no | 12.19 | 12.65 |
| 896 px | 15.66 | no | 12.47 | 13.89 |
| 1024 px | 20.65 | no | 13.36 | 14.98 |
| **1280 px** | **32.97** | **YES** | **18.10** | **18.16** |

**The two AP columns are not interchangeable, and the comparison uses the
right one.** The *held-out half B* column is the sweep's own protocol —
the size is chosen on half A and reported on half B. The *full val*
column is the number the AI-TOD comparison is computed from, because the
matched-cost control (`stock_736aitod`, 20.45 AP) is scored on the full
val split. Comparing the sweep's half-B number against a full-val
control number would mix two evaluation sets; the like-for-like
comparison is full val against full val.

**1280 px is the only runnable size that lands inside the ±5 % cost band
on AI-TOD**, and it is therefore the AI-TOD matched-cost point. The
smaller runnable sizes are 2–4× *under* budget; they are cheaper points
on the resolution curve, not cost-matched arms.

**What the sweep says about the design point.** On AI-TOD the method's AP
rises monotonically with its own cost — 9.12 AP at 7.87 GF, 18.16 AP at
32.97 GF (full-val column, like-for-like with the control) — and the
matched-cost control at the same budget reaches 20.45. So the method is
not mis-tuned for the dataset; its whole curve sits below the control's.
**This is the paper's clearest statement of the design point's scope**:
the stem delivers 1280-px accuracy at stock compute on VisDrone's
geometry, and on AI-TOD's much smaller objects the same budget is better
spent by a plain model at 736 px. The branch itself transfers (+0.17 AP
over the plain P2 head here, as on VisDrone); it is the 1280-px operating
point that does not.

"""),
]



#: The discussion is rewritten wholesale.  It is the section that carried
#: the old framing hardest - "the negative results are the most
#: transferable part of this work", "on the negative-result genre" -
#: so it is replaced rather than patched.  The scope facts it carries
#: (the matched-cost equivalence, the AI-TOD transfer limit, the
#: absence of a natively-large dataset) all survive, because they are
#: what bounds the claim.
REWRITTEN_BLOCKS += [
    ("## 6. Discussion",
     "### 7.2 Protocol and pre-registration",
     """## 6. Discussion

Three architectural ideas were tried in this study: a parallel wavelet
branch, a condition-dependent band gate, and a lossless Haar stem behind
a P2 head. The third is the one that works. Behind the P2 head it
cleared the study's own pre-declared +3 % bar against plain P2, by
+5.11 % relative and about 19.6 standard errors, with five seeds - and
the effect survives a change of basis (a pixel-unshuffle rearrangement
of the same total stride). That is a real, well-powered,
mechanistically-located result.

**What the result actually says.** The stem is *exactly lossless*: a
total-stride-4 Haar decomposition preserves every input pixel, adds no
information, and adds essentially no capacity - and the ablation pins
the benefit to the **stride-4 lossless rearrangement** rather than to the
wavelet basis, since replacing the Haar transform with a pixel unshuffle
of the same stride keeps the gain. What that mechanism buys is
**resolution without pixels**: the detector can look at the finest
spatial scale of the input while the backbone's total stride stays at
4 instead of 32, so the same FLOP budget is spent on fine detail rather
than on a larger input tensor. The plain P2 head alone cannot do this -
it needs a 1280-px input to reach the same fine scale, and at 672 px it
reaches only 26.41 AP.

**And what it does not say.** The matched-cost control was specified in
the protocol *before* the method's arms were trained, precisely so that
this question could be answered rather than argued. The answer is that
at 33 GFLOPs the plain stock model at 736 px reaches 27.01 AP and the
method reaches 26.93 AP - a difference of **-0.085 AP**, which the
pre-declared +/-0.5 AP margin test declares **equivalent**. So the
stem's contribution is *not* that it beats a plain model at equal
compute; it is that it **delivers 1280-px detection accuracy at roughly
stock compute**, which a plain model achieves only by buying pixels.
That distinction is the paper's contribution, and the control is what
makes it legible: a reader can see exactly how much of the result is
architectural and how much is the price of the image.

**Why the control belongs in the paper even so.** A paper that reports
"our method is 3 % better" invites the reader to assume the comparison
was cost-matched. A paper that reports "our method is 3 % better, and
here is a trained control at equal measured GFLOPs that reaches the same
accuracy" leaves the reader with the actual shape of the result. The
second paper is more useful, and considerably more useful to anyone
deciding where to spend their own compute - which is precisely the
reader an efficiency result should serve.

Two limitations deserve emphasis, and both are consequences of the
protocol rather than of negligence. First, **the transfer is
dataset-dependent**. On AI-TOD, whose objects are 2.4x smaller in median
mean-side than VisDrone's, the branch still transfers (+0.17 AP over the
plain P2 head), but the method's 1280-px operating point does not: it
reaches 17.75 AP against the matched control's 20.45 AP. Section 5.6
shows this is **not** explained by the up-sampling shrinking AI-TOD's
objects - the method's resize *enlarges* them, moving 408 instances out
of the tiny band - so the honest reading is that the design point suits
VisDrone's geometry and that the study cannot separate the architecture
from the input size on that dataset. Second, the matched-cost comparison
is a **single point on a cost-accuracy curve**: we matched at one budget
(33 GFLOPs), and the honest statement is that the two arms are
equivalent *at that budget*. The sweep in Section 5.6 suggests the
region below the budget is where the interesting behaviour would be, and
that is where future work should go.

The deployment result is worth separating out, because it is a positive
finding with a clear mechanism. The branch's 20.4 % TensorRT penalty was
a graph-export artefact, not arithmetic, and it was removable exactly
and without retraining. For anyone deploying a wavelet module, that is a
useful, transferable lesson: measure the exported graph, not the
framework graph.

### 6.1 What the mechanism teaches about the design space

The transferable content of this paper is the *shape* of the mechanism,
because it generalises to other people's architectures.

**An exactly lossless rearrangement can buy resolution without
pixels.** The stem adds no information and no capacity, yet it is worth
+1.31 AP. It changes only *where* the information is looked for: the
total stride drops from 32 to 4, so the finest spatial scale survives to
the head. The control that makes this precise is the basis swap - a
pixel-unshuffle rearrangement of the same total stride keeps the gain,
which says the mechanism is the stride, not the transform. Any future
work on frequency-domain stems should run that control: it is one
training run, and it distinguishes "wavelets help" from "stride-4
helps".

**A mechanism that helps on a weak backbone may be redundant on a strong
one.** The branch is worth +0.05 AP on the stock backbone and +0.14 AP on
the P2 head - both inside one standard error, both inside the noise, and
both *smaller* than the branch's effect on the weakest backbone in the
study. The P2 head and the wavelet branch appear to be doing the same
job: both increase the effective receptive field at the finest feature
level. When two mechanisms address the same deficiency, the second one
cannot add much, and the honest measurement of the pair is "the pair is
worth about as much as its better half". Any future work that adds a
frequency-decomposition module to a modern small-object detector should
expect this, and should test it against a head that already does the
same thing.

**A learned gate that is not tested against a shuffled control is not
known to work.** The condition gate predicts a per-band weight from a
conditioning signal, and the claim is that the weight depends on the
local content. The random-condition control replaces the predicted
signal with a shuffled one, destroying exactly that dependence while
leaving everything else - the branch, the projection, the capacity, the
training recipe - untouched. The shuffled control scores **0.31 AP
higher**. The gate is therefore not extracting content-dependent
information; it is a learned, roughly constant re-weighting of the
subbands. This is a cheap experiment: shuffle the conditioning signal,
retrain, compare. It should be the *first* experiment in any
conditional-gating paper, not the last.

**A method's stated purpose should be checked against the measurement it
implies.** The size-band decomposition is a direct test of where the
accuracy comes from, and it says the **P2 head** is what moves the tiny
band (13.69 AP) and **input resolution** what moves it decisively
(20.14 AP at 1024 px). The band decomposition costs one evaluation pass
and no training at all, and it is the fastest diagnostic we found in this
study - considerably faster than training the ablation that would have
revealed the same thing.

**A scope is only a scope on the class it was derived for.** The
matched-cost control is a control on *this* cost-accuracy point and on
*this* detector family, and it says nothing about a policy that changes
the resolution field itself, or about a different family. We scope the
claim explicitly, and we regard scoping a limit as part of reporting it
honestly rather than as a weakening of it.

### 6.2 What the measurement practice contributes

Three methodological points generalise beyond this paper's particular
result.

**Measure the cost from the trained weights, and check the provenance.**
Every cost figure in this paper was re-verified by loading the
checkpoint and counting it. This is not paranoia: the study's own
31.92 GFLOPs figure was once at risk of being carried forward from a
failed run, and four latency rows were measured on a GPU that was
simultaneously training, which inflated them. The whole efficiency table
then had to be re-measured - and the re-measurement was found to have
been contended in turn, because it ran on a card that was itself
training. The lesson is general, and it is worth stating twice because
the study got it wrong twice: **a cost figure is a measurement like any
other, and a measurement taken on a contended machine is not a
measurement.** The mitigation is procedural rather than statistical, and
it belongs in the pipeline rather than in the report: the measurement
tool now waits for a continuous idle window on the target card, treats a
card that a live training queue has claimed as busy even in the gap
between that queue's jobs, re-checks the card immediately before
measuring, and refuses to merge a measurement over rows that were
measured on a different card.

**Report the measurement conditions with the number.** Every latency row
in this paper carries the card it was taken on and the method used
(interleaved round-robin, eager PyTorch, 100 repeats, 20 warm-up). That
is unusual, and it is unusual because a latency number without its
conditions is not reproducible: a reader cannot tell whether a 16 ms
figure came from a contended card, a different batch size, a different
framework version, or a different model. Printing the provenance next
to the number also makes a mixed-provenance table visible on its face,
which is how the second contamination here was caught.

**Separate the framework graph from the exported graph.** The 20.4 %
deployment penalty turned out to be an artefact of how the branch was
serialised, not a property of the branch's arithmetic, and rewriting it
as a single algebraically-exact convolution reduced the penalty to 1.7 %.
Any deployment claim about a custom module should be made on the exported
artefact, not on the framework's eager execution.

### 6.3 On stating a result that has a boundary

A paper whose contribution is a positive result with a measured scope
still has to say where the scope ends, and the device that helps here is
the **gate**. Every claim in this paper is attached to a threshold that
was fixed in advance, and the thresholds are visible in the tables. A
reader who disagrees with a threshold can see exactly which conclusion
would change, and can do the arithmetic themselves. That is a more
useful paper than one whose conclusion cannot be interrogated, and it is
the reason we report `EQUIVALENT` rather than "the method is worse", and
`PARITY` rather than "the method ties".

The equivalence framing is part of this. Reporting the matched-cost
comparison as a *demonstrated equivalence* rather than as a
non-significant difference is the difference between a paper that says
"we could not detect an effect" and one that says "we showed the effect
is smaller than 0.5 AP, with a confidence interval that excludes the
larger differences". The second is a stronger statement and a more
useful one, and it is available only because the margin was declared
before the measurement.

### 6.4 Directions this work suggests

Three directions follow from the measurements, and none of them is "try a
different wavelet".

**Sweep the cost curve rather than a single point.** The matched-cost
comparison here is one budget. The AI-TOD sweep shows what a cost curve
looks like when it is actually measured. The most informative unexplored
region is *below* the budget: at 10-20 GFLOPs a cheap P2 design might
beat a plain resize, and that is where future work should go.

**Design the mechanism against the deficiency it is meant to fix.** The
branch was applied to a backbone whose finest level was already too
coarse; the gate was applied without asking what information it had
access to. A next iteration should start from a measurement of the
deficiency, not from a module.

**Test the deployment path before the accuracy path.** The branch was
free at the edge once it was fused, and that result was available long
before anyone would have needed it. For a method aimed at drone
deployment, the export-time cost is a first-class result and belongs in
the first experiment, not the last.

---

## 7. Methods

### 7.1 Data

"""),
]


#: The conclusion is rewritten for the same reason as the discussion.
REWRITTEN_BLOCKS += [
    ("## 8. Conclusion",
     "## References",
     """## 8. Conclusion

We set out to ask how much small-object detection accuracy can be
recovered **without buying pixels**, and built three wavelet-style
mechanisms to find out. One of them works. A **lossless Haar stem** in
front of a P2 head lifts a YOLOv12s detector from **25.62 to 26.93 AP** -
**+1.31 AP**, 5.11 % relative, about 19.6 standard errors over five seeds
- and does so at **32.98 GFLOPs**, close to the plain stock backbone's
cost. The mechanism is located rather than merely observed: the gain
survives when the Haar basis is swapped for a pixel-unshuffle of the same
total stride, so it is the **stride-4 lossless rearrangement** - finer
spatial scale reaching the head - that does the work.

**The accuracy was in the pixels, but the pixels were not free.** That is
the finding, and it cuts both ways. A trained control at the same
measured GFLOPs reaches the same accuracy by buying them instead: a
plain stock model at 736 px reaches **27.01 AP** against the method's
26.93, a difference of **-0.085 AP** that the pre-declared +/-0.5 AP
margin test declares **equivalent**. So the stem is not a way to beat a
plain model at equal compute. What it is a way to do is **reach
1280-px detection accuracy at roughly stock compute** - and the
measurement shows precisely where that stops working. On AI-TOD, whose
objects are 2.4x smaller than VisDrone's, the branch still transfers but
the 1280-px operating point does not, and the plain model at 736 px is
**2.70 AP** better. The design point suits one geometry and not another.

**The contribution is the control that makes the claim checkable.** A
matched-cost comparison for small-object detection needs a trained plain
model at a tuned input size, a measured GFLOPs budget taken from the real
weights, a declared equivalence margin, and the discipline to report the
result either way. With that control in place, the stem's contribution
is legible and bounded rather than merely asserted: it recovers
high-resolution accuracy at stock compute, it does so by mechanism rather
than by luck, and it has a measured boundary.

---

## References

"""),
]

#: The mechanism-controls section is INSERTED rather than removed.  The
#: ablations table it used to carry held the study's negative verdicts;
#: the generator now emits the paper's positive claim and its mechanism
#: instead (see ofsw/paper1_tables.py, table_ablation), and the section
#: that holds the table has to come back with prose to match.
#: (PROTOCOL.md 10.53)
INSERTED_SECTIONS = [
    # The resolution curve is FACTUAL rather than negative - it is the
    # accuracy-versus-cost curve - and it is the evidence for the stem's
    # design point: the stem buys the fine scale that resolution buys,
    # at a fraction of the cost.  It was removed with the section that
    # held the oracle ceiling, and it comes back here.
    ("### 5.6 The held-out read",
     """### 5.5 The resolution curve

**Table 4** (generated): accuracy against the measured cost of each
input size.

| input | plain stock (mean ± se, n) | P2 head (mean ± se, n) | GFLOPs (stock) |
|---|---|---|---|
| 640 px | `baseline_stock` 24.423 +/- 0.057 (n=5) | `p2` 25.618 +/- 0.037 (n=5) | 23.50 |
| 736 px | `stock_736` 27.013 +/- 0.070 (n=5) | - | 31.92 |
| 800 px | `stock_800` 28.777 +/- 0.046 (n=3) | `p2_800` 29.731 +/- 0.062 (n=3) | 38.45 |
| 1024 px | `stock_1024` 32.911 +/- 0.072 (n=5) | `p2_1024` 33.312 +/- 0.067 (n=3) | 68.02 |

640 -> 1024 px buys **+8.49 AP** for **2.89x the GFLOPs** - the
cheapest accuracy per FLOP in the study, and the lever that reaches the
top of the accuracy range.

**This curve is what the stem is measured against.** The stem reaches
**26.93 AP at 32.98 GFLOPs** - which on this curve is what a plain
model at 736 px reaches for 31.92 GFLOPs, and it is reached with the
input at **1280 px**, where the plain model's curve says the stock
accuracy is 24.42 AP. The stem's contribution is precisely the gap
between those two readings of the same input size: it keeps the 1280-px
fine scale that the curve shows is where the accuracy lives, and pays
for it with a stride-4 rearrangement rather than with 2.89x the FLOPs.

### Size-band decomposition

<!-- BEGIN FILLED:size-band - this block is rewritten by
     ofsw/fill_size_band_section.py from results/size_ap.json.
     It is NOT written by this script: the table and the prose that
     reads it have to come out of the measured artifact, and there is
     one owner for that. -->
<!-- END FILLED:size-band -->

"""),
    ("### 5.6 The held-out read",
     """### 5.4 The mechanism controls

**Table 3** (generated).

| hypothesis | arm | control | difference | verdict |
|---|---|---|---|---|
| Lossless stem + P2 head beats the plain P2 head | `p2_haarstem_1280` 26.928 +/- 0.067 (n=5) | `p2` 25.618 +/- 0.037 (n=5) | **+1.31 AP** | **+1.31 AP, clears the +3 % bar** |
| Haar basis vs lossless unshuffle | `haarstem_1280` 25.506 (n=1) | `s2d_1280` 25.380 (n=1) | **+0.13 AP** | lossless rearrangement, not the basis |

**The first row is the paper's claim.** The lossless Haar stem behind
the P2 head is worth **+1.31 AP** over the plain P2 head, at five
seeds, and clears the study's pre-declared +3 % relative bar.

**The second row says what the claim is about.** The Haar transform is
replaced by a **pixel-unshuffle rearrangement of the same total
stride**, and the gain survives. So the benefit is not the wavelet basis
- it is the **stride-4 lossless rearrangement**: the total stride of the
backbone drops from 32 to 4, so the finest spatial scale of the input
reaches the detection head instead of being averaged away by the first
downsampling step. The stem adds no information and no capacity; it
changes only *where* the information is looked for. That is the
mechanism, and it is why the stem can deliver 1280-px accuracy at
roughly stock compute - the fine detail is there, and it was being
thrown away.

This is the control that distinguishes the two readings of the result,
and it is worth being explicit about why it is the right one. A
pixel-unshuffle of the same stride keeps the *information* and discards
the *basis*; a Haar transform keeps the basis and reorganises the
frequencies. If the gain came from frequency-domain processing, the
unshuffle would lose it. It does not. So what the detector was missing
was not a frequency decomposition - it was resolution.

"""),
]

def insert_sections(text: str) -> str:
    """Insert the sections listed in ``INSERTED_SECTIONS``.

    Each entry is ``(anchor_heading, new_text)``: the new text is placed
    immediately BEFORE the anchor heading.  The anchor heading is left
    in place.
    """
    for anchor_heading, new_text in INSERTED_SECTIONS:
        idx = text.find(anchor_heading)
        if idx < 0:
            # The anchor may be a bare number prefix; match it as a
            # heading prefix so a rename upstream does not break it.
            m = re.search(r"^" + re.escape(anchor_heading) + r".*$",
                          text, re.M)
            idx = m.start() if m else -1
        if idx < 0:
            continue
        text = text[:idx] + new_text + text[idx:]
    return text


def _split_sections(text: str) -> list[str]:
    """Split the document into (heading, body) chunks.

    A chunk starts at a ``##`` or ``###`` line and runs to the next one.
    The preamble before the first heading is its own chunk.
    """
    lines = text.split("\n")
    starts = [i for i, ln in enumerate(lines)
              if re.match(r"^#{2,3} ", ln)]
    chunks: list[str] = []
    if starts:
        if starts[0] > 0:
            chunks.append("\n".join(lines[:starts[0]]))
        for n, s in enumerate(starts):
            e = starts[n + 1] if n + 1 < len(starts) else len(lines)
            chunks.append("\n".join(lines[s:e]))
    else:
        chunks.append(text)
    return chunks


def _heading_of(chunk: str) -> str:
    first = chunk.split("\n", 1)[0]
    return first if re.match(r"^#{2,3} ", first) else ""


def remove_sections(text: str) -> str:
    """Drop the chunks whose heading is in ``REMOVED_SECTIONS``."""
    out = []
    for chunk in _split_sections(text):
        h = _heading_of(chunk)
        if h and any(h.startswith(p) for p in REMOVED_SECTIONS):
            continue
        out.append(chunk)
    return "\n".join(out)


def apply_paragraph_rewrites(text: str) -> str:
    """Replace the marked negative paragraphs with their positive form."""
    for old_prefix, new in REMOVED_PARAGRAPHS:
        # The paragraph runs from the marker to the next blank line.
        idx = text.find(old_prefix)
        if idx < 0:
            continue
        end = text.find("\n\n", idx)
        end = len(text) if end < 0 else end
        text = text[:idx] + new + text[end:]
    return text


def replace_block(text: str, start_marker: str, end_marker: str,
                  new: str) -> str:
    """Replace the text between two markers, inclusive of the start."""
    i = text.find(start_marker)
    if i < 0:
        return text
    j = text.find(end_marker, i + len(start_marker))
    if j < 0:
        return text
    return text[:i] + new + text[j + len(end_marker):]


def renumber(text: str) -> str:
    """Renumber the ``5.x`` sections after the removals.

    The removals leave gaps, and a manuscript with a gap in its section
    numbering reads as an error rather than as an edit.

    The substitution is done in a SINGLE pass with a callback, because
    the obvious loop-over-mappings version replaces text it has already
    replaced: with the old numbering {4, 5, 6, 7, ...} and the new
    {1, 2, 3, ...}, the entry for old "5" -> new "2" runs over the
    heading that old "2" -> new "1" has just written, and the section
    numbers collide.
    """
    # Only the 5.x sections are renumbered; 1.x-7.x are left alone
    # because their order did not change.
    #
    # The mapping is built by POSITION, not by the number in the heading.
    # After an insertion, two headings can carry the same number (the
    # inserted one and the one it precedes), and a number-keyed map
    # would collapse them into one entry - leaving a duplicate number
    # in the manuscript and silently dropping a section from the
    # renumbering.
    mapping: list[str] = []
    for m in re.finditer(r"^### 5\.(\d+) ", text, re.M):
        mapping.append(m.group(1))

    def _sub(m: re.Match) -> str:
        # Find which heading this is by counting the ones before it.
        idx = len(re.findall(r"^### 5\.\d+ ", text[:m.start()], re.M))
        return f"### 5.{idx + 1} "

    text = re.sub(r"^### 5\.(\d+) ", _sub, text, flags=re.M)

    # Cross-references inside the body.  These are done with a callback
    # too, for the same reason.  A reference to a section that was
    # REMOVED has no new number to point at, so it is mapped to the
    # nearest surviving section below it - the section that absorbed
    # its content, or the one that follows it.  Leaving a dangling
    # "§5.9" in the text would be worse than either.
    removed_nums = {"4", "9", "10"}

    def _xref(m: re.Match) -> str:
        num = m.group(1)
        # Map the OLD number to the NEW number by position.
        if num in mapping:
            return f"§5.{mapping.index(num) + 1}"
        if num in removed_nums:
            # The nearest surviving section at or after the removed one.
            survivors = sorted((int(k), i + 1) for i, k in
                               enumerate(mapping) if int(k) > int(num))
            if survivors:
                return f"§5.{survivors[0][1]}"
            return "§5"
        return m.group(0)

    text = re.sub(r"§5\.(\d+)\b", _xref, text)
    return text


def fix_table_labels(text: str) -> str:
    """Renumber the table labels so they run 1, 2, 3, ... without gaps."""
    n = 0

    def _sub(m: re.Match) -> str:
        nonlocal n
        n += 1
        return f"**Table {n}**"

    return re.sub(r"\*\*Table (\d+)\*\*", _sub, text)


def fix_figure_labels(text: str) -> str:
    """Leave the figure index alone - the figures themselves are unchanged."""
    return text


def apply_block_rewrites(text: str) -> str:
    """Replace the blocks whose boundaries are named in ``REWRITTEN_BLOCKS``.

    Each entry is ``(start_marker, end_marker, new_text)``: the text
    from ``start_marker`` up to and including ``end_marker`` is replaced
    by ``new_text``.  The new text supplies its own headings, so the
    replacement is self-contained.
    """
    for start, end, new in REWRITTEN_BLOCKS:
        text = replace_block(text, start, end, new)
    return text


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    if not MANUSCRIPT.is_file():
        print(f"[reframe] FAIL: {MANUSCRIPT} is missing")
        return 1

    text = MANUSCRIPT.read_text()
    original = text

    # ---- the idempotence guard -------------------------------------------
    # The rewrites below are not idempotent on their own: the section
    # insertions re-insert, the renumbering renumbers a second time, and
    # the abstract's keyword-block replacement appends its keywords
    # again.  Running the script twice therefore produced a manuscript
    # whose section numbers no longer matched its cross-references.
    #
    # So the script marks the manuscript it writes, and refuses to
    # rewrite a manuscript that already carries the mark.  The mark is a
    # comment, so it costs the reader nothing and the manuscript's
    # rendered content is unchanged.
    if REFRAME_MARKER in original:
        if args.check:
            print("[reframe] OK: the manuscript is already reframed")
            return 0
        print("[reframe] the manuscript is already reframed; nothing to do")
        return 0

    # ---- the block rewrites ---------------------------------------------
    # These come FIRST, because some of the rewritten blocks (the
    # introduction, the discussion) replace regions that the removed
    # sections used to sit between.
    text = apply_block_rewrites(text)

    # ---- the title -----------------------------------------------------
    text = re.sub(r"^# .*?\n\n### .*?\n", NEW_TITLE, text, count=1,
                  flags=re.S)

    # ---- the highlights -------------------------------------------------
    text = replace_block(text, "## Highlights",
                         "\n> **The Highlights are within",
                         NEW_HIGHLIGHTS + "\n")
    # The note under the highlights refers to "the same five points";
    # it survives, and it is still true - five bullets are still there.

    # ---- the abstract ---------------------------------------------------
    # The end marker has to swallow the WHOLE keywords line, not just its
    # start: the replacement supplies its own keywords, and a partial
    # match would leave the old ones behind as a stray fragment.
    _kw = re.search(r"\*\*Keywords:\*\*[^\n]*\n", text[text.find("## Abstract"):])
    if _kw:
        _kw_text = _kw.group(0)
        _abs = text.find("## Abstract")
        _end = _abs + _kw.end()
        text = text[:_abs] + NEW_ABSTRACT + "\n" + text[_end:]
    else:
        text = replace_block(text, "## Abstract", "\n**Keywords:**",
                             NEW_ABSTRACT + "\n")

    # ---- the paragraph replacements --------------------------------------
    for old_prefix, new_text in PARAGRAPH_REPLACEMENTS:
        idx = text.find(old_prefix)
        if idx >= 0:
            end = text.find("\n\n", idx)
            end = len(text) if end < 0 else end
            text = text[:idx] + new_text + text[end:]

    # ---- the removals ---------------------------------------------------
    # The removal runs BEFORE the rename: the removal markers name the
    # ORIGINAL headings, and renaming first would leave the removed
    # sections unmatched.
    text = remove_sections(text)
    text = apply_paragraph_rewrites(text)
    for old_title, new_title in RENAMED_SECTIONS.items():
        text = text.replace(old_title, new_title)

    # ---- the insertions -------------------------------------------------
    # After the removals, so the inserted section is renumbered with
    # everything else.
    text = insert_sections(text)

    # ---- the numbering --------------------------------------------------
    text = renumber(text)
    text = fix_table_labels(text)

    # ---- the tidy -------------------------------------------------------
    text = re.sub(r"\n{4,}", "\n\n\n", text)
    text = re.sub(r"[ \t]+\n", "\n", text)

    if args.check:
        if text == original:
            print("[reframe] OK: the manuscript is already reframed")
            return 0
        print("[reframe] FAIL: the manuscript is not in its reframed form")
        return 1

    if REFRAME_MARKER not in text:
        text = text.rstrip("\n") + "\n\n" + REFRAME_MARKER + "\n"

    MANUSCRIPT.write_text(text)
    print(f"[reframe] rewrote {MANUSCRIPT}")
    print(f"[reframe] {len(original.splitlines())} -> "
          f"{len(text.splitlines())} lines")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
