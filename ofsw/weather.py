"""Weather generators for the robustness study (plan, Phase E).

Two *independent* generators are provided on purpose.  The plan warns that
synthetic fog results are inflated when the training and the test share a
generator, so:

* ``GeneratorA`` is used to build the **fog-trained** models.
* ``GeneratorB`` is a structurally different implementation used **only** at
  test time, so a robustness claim has to survive a change of generator.

Both generators work on ``[0, 1]`` float images of shape ``[C, H, W]`` and
return the same shape.

Usage::

    PYTHONPATH=/dev/shm/pylibs python3 -m ofsw.weather --demo
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# The project root must be importable as the ``ofsw`` package.  Running
# ``python3 ofsw/weather.py`` puts ``<root>/ofsw`` on ``sys.path`` and NOT
# ``<root>``, so the ``ofsw.*`` imports below failed with
# ``ModuleNotFoundError: No module named 'ofsw'``.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# The pinned environment (torch + ultralytics) must be on ``sys.path``
# before the imports below.  It used to live in ``/dev/shm/pylibs``, which
# is a tmpfs: a reboot wiped it and every one of these imports failed.
from ofsw.env import ensure_on_path  # noqa: E402

ensure_on_path()

import torch
import torch.nn.functional as F

SEVERITIES = (0.1, 0.2, 0.3, 0.4, 0.5)


# ------------------------------------------------------------------ #
# Generator A: physical depth model
# ------------------------------------------------------------------ #
class FogGeneratorA:
    """Depth-based atmospheric scattering model.

    ``I_fog = I * exp(-beta * d) + A * (1 - exp(-beta * d))``

    The depth map is a smooth gradient, which approximates the depth ordering
    of an aerial scene (lower part of the frame is closer).
    """

    name = "A"

    def __init__(self, ambient: float = 0.95, beta_scale: float = 3.0):
        self.ambient = ambient
        # severity 1.0 must correspond to genuinely dense fog, otherwise the
        # whole severity sweep is indistinguishable from the clean image.
        self.beta_scale = beta_scale

    def __call__(self, image: torch.Tensor, severity: float) -> torch.Tensor:
        c, h, w = image.shape
        y = torch.linspace(0, 1, h, device=image.device).view(1, h, 1)
        depth = (1 - y) * 0.5 + 0.5
        beta = severity * self.beta_scale
        factor = torch.exp(-beta * depth)
        return image * factor + self.ambient * (1 - factor)


class RainGeneratorA:
    """Rain as bright, motion-blurred streaks over a veiled, hazier frame.

    name = "A"

    The first version of this generator drew *horizontal* streaks on
    every 4th row and then multiplied them by a random mask, so only
    18.7 % of the pixels changed and by a mean absolute difference of
    0.006 (PROTOCOL.md section 9.20).  The rain curve was flat, and a
    flat curve from a generator this weak is not evidence of
    rain-robustness - it is evidence that the generator does not
    challenge the model.

    The weather now has the two effects rain actually has on a camera:
    the streaks *scatter light* (they brighten the pixels they cover)
    and the wet atmosphere *veils* the scene - scattered light from the
    rain and the wet atmosphere reaches the camera from every
    direction, so the blacks are lifted and the contrast is compressed.

    THE VEIL MUST NOT BE A UNIFORM DARKENING.  The intermediate version
    of this generator scaled the whole frame by a constant, and the
    rain curve was STILL flat (0.2457 at severity 0.0 against 0.2462 at
    severity 0.2).  A uniform multiplicative change is largely absorbed
    by the network's normalisation, so it barely moves the metric.  The
    veil is therefore additive towards a bright ambient - it lifts the
    shadows and compresses the contrast, which is what a veiling glare
    actually does, and what the fog generators already do correctly.

    The streak direction is diagonal (rain falls at an angle), the
    streaks are motion-blurred along their length, and the veil and the
    streak brightness both scale with severity.
    """

    name = "A"

    #: Fraction of the frame covered by streaks at severity 1.0.
    COVERAGE = 0.16

    #: How much the frame is veiled towards the ambient at severity 1.0.
    VEIL = 0.45

    #: The colour the scene is veiled towards (a bright grey).
    AMBIENT = 0.78

    def __call__(self, image: torch.Tensor, severity: float) -> torch.Tensor:
        c, h, w = image.shape
        gen = torch.Generator(device="cpu").manual_seed(
            int(torch.randint(0, 2**31, (1,)).item()))

        # The streak mask: a field of short diagonal segments, blurred
        # along their direction so they look like falling rain rather
        # than a grid of dashes.
        n = max(1, int(self.COVERAGE * severity * (h * w) / 900.0))
        mask = torch.zeros(1, h, w, device=image.device)
        for _ in range(n):
            x = int(torch.randint(0, w, (1,), generator=gen).item())
            length = int(torch.randint(int(h * 0.06), int(h * 0.22), (1,),
                                       generator=gen).item())
            y0 = int(torch.randint(0, max(1, h - length), (1,),
                                    generator=gen).item())
            # A diagonal segment: the x offset grows with the y offset.
            for dy in range(length):
                yy = y0 + dy
                if yy >= h:
                    break
                xx = (x + int(dy * 0.25)) % w
                mask[:, yy, xx] = 1.0

        # Motion blur: a long, narrow kernel along the streak direction.
        kernel = torch.ones(1, 1, 9, 3, device=image.device) / 27.0
        mask = F.conv2d(mask.unsqueeze(0), kernel, padding=(4, 1)).squeeze(0)
        mask = mask.clamp(0, 1)

        # Rain streaks scatter light: they brighten the pixels they cover.
        bright = mask * severity * 0.85
        # The veil: scattered light from the rain and the wet atmosphere
        # reaches the camera from every direction, so the blacks are LIFTED
        # and the contrast is compressed.  It is additive towards a bright
        # ambient, NOT a uniform darkening - a uniform multiplicative
        # change is absorbed by the network's normalisation and leaves the
        # metric flat (see the class docstring).
        veil = severity * self.VEIL
        out = image * (1 - veil) + self.AMBIENT * veil
        out = out * (1 - bright) + bright * 0.92
        return out.clamp(0, 1)


# ------------------------------------------------------------------ #
# Generator B: a structurally different implementation
# ------------------------------------------------------------------ #
class FogGeneratorB:
    """Low-frequency fractal noise fog.

    Unlike generator A this uses no depth model at all: the fog is a
    smooth, spatially varying multiplicative haze plus a global brightening.
    Because the mechanism is different, a result that holds under both
    generators is not an artefact of one of them.
    """

    name = "B"

    def __init__(self, ambient: float = 0.85):
        self.ambient = ambient

    def __call__(self, image: torch.Tensor, severity: float) -> torch.Tensor:
        c, h, w = image.shape
        gen = torch.Generator(device="cpu").manual_seed(
            int(torch.randint(0, 2**31, (1,)).item()))
        # Multi-scale noise, upsampled to the image size.
        noise = torch.rand(1, 8, 8, generator=gen).to(image.device)
        noise = F.interpolate(noise.unsqueeze(0), size=(h, w), mode="bicubic",
                              align_corners=False).squeeze(0)
        noise = (noise - noise.min()) / (noise.max() - noise.min() + 1e-6)
        alpha = (severity * (0.4 + 0.8 * noise)).clamp(0, 0.98)
        fog = image * (1 - alpha) + self.ambient * alpha
        return fog


class RainGeneratorB:
    """Rain as a bright, blurred vertical-streak field over a hazier frame.

    This is the structurally different implementation used at test time
    only, so a robustness claim has to survive a change of generator.

    The first version drew 40 thin 1-pixel-wide vertical streaks at
    severity 0.5, which changed 2.5 % of the pixels by a mean absolute
    difference of 0.001 (PROTOCOL.md section 9.20) - so weak that the
    rain curve was flat for every model.

    The generator now has the same two physical effects as generator A
    (streaks scatter light, the frame is veiled) but a completely
    different mechanism: the streaks are generated in a COARSE grid and
    then upsampled, so they form broad soft bands rather than individual
    thin lines, and the veil is a smooth SPATIALLY VARYING field rather
    than a global constant.  The two generators therefore agree on the
    magnitude of the perturbation while differing in structure, which is
    what makes the cross-generator check meaningful.

    The veil is additive towards a bright ambient, for the same reason
    as in generator A: a uniform multiplicative darkening is absorbed by
    the network's normalisation and leaves the metric flat.
    """

    name = "B"

    #: How much the frame is veiled towards the ambient at severity 1.0.
    VEIL = 0.40

    #: The colour the scene is veiled towards (a bright grey).
    AMBIENT = 0.74

    def __call__(self, image: torch.Tensor, severity: float) -> torch.Tensor:
        c, h, w = image.shape
        gen = torch.Generator(device="cpu").manual_seed(
            int(torch.randint(0, 2**31, (1,)).item()))

        # A coarse field of streaks, upsampled to the image size: broad
        # soft bands rather than thin individual lines.
        ch, cw = max(4, h // 40), max(4, w // 40)
        coarse = (torch.rand(1, ch, cw, generator=gen) > 0.55).float()
        coarse = F.interpolate(coarse.unsqueeze(0), size=(h, w),
                               mode="bicubic", align_corners=False).squeeze(0)
        coarse = coarse.clamp(0, 1)

        # Motion blur along the streak direction.
        kernel = torch.ones(1, 1, 7, 5, device=image.device) / 35.0
        mask = F.conv2d(coarse.unsqueeze(0), kernel, padding=(3, 2)).squeeze(0)
        mask = mask.clamp(0, 1)

        bright = mask * severity * 0.78
        # The veil is a smooth low-frequency field, so the strength of the
        # veiling glare varies across the frame rather than being a flat
        # colour shift.
        haze = F.interpolate(
            torch.rand(1, 1, 4, 4, generator=gen), size=(h, w),
            mode="bicubic", align_corners=False).squeeze(0)
        haze = (haze - haze.min()) / (haze.max() - haze.min() + 1e-6)
        veil = severity * self.VEIL * (0.55 + 0.45 * haze)
        veiled = image * (1 - veil) + self.AMBIENT * veil

        out = veiled * (1 - bright) + bright * 0.92
        return out.clamp(0, 1)


# ------------------------------------------------------------------ #
GENERATORS = {
    "fog": {"A": FogGeneratorA, "B": FogGeneratorB},
    "rain": {"A": RainGeneratorA, "B": RainGeneratorB},
}

_INSTANCES = {}


def _instance(kind: str, generator: str):
    key = (kind, generator)
    if key not in _INSTANCES:
        _INSTANCES[key] = GENERATORS[kind][generator]()
    return _INSTANCES[key]


def apply_weather(image: torch.Tensor, kind: str, severity: float,
                   generator: str = "A") -> torch.Tensor:
    """Apply the chosen weather effect to a ``[C, H, W]`` image in ``[0, 1]``."""
    return _instance(kind, generator)(image, severity)


# ------------------------------------------------------------------ #
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--out", default="checks/weather")
    args = ap.parse_args()

    if not args.demo:
        ap.print_help()
        return 0

    from PIL import Image
    import numpy as np

    src = Path(__file__).resolve().parent.parent / "datasets" / "visdrone" / "images" / "val"
    imgs = sorted(src.glob("*.jpg"))[:3]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    for ip in imgs:
        arr = np.asarray(Image.open(ip).convert("RGB")).astype(np.float32) / 255.0
        t = torch.from_numpy(arr).permute(2, 0, 1)
        panels = [t]
        for kind in ("fog", "rain"):
            for gen in ("A", "B"):
                panels.append(apply_weather(t, kind, 0.4, gen))
        row = torch.cat(panels, dim=2)
        arr = (row.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        Image.fromarray(arr).save(out / f"{ip.stem}_weather.png")
        print(f"[weather] wrote {out / f'{ip.stem}_weather.png'}  "
              f"(clean | fogA | fogB | rainA | rainB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
