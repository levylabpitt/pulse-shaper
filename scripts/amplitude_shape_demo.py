"""Amplitude-shaping demo: ramp up | zero | Gaussian | zero | step up, then ramp down.

    uv run scripts/amplitude_shape_demo.py            # shape, plot, leave shape on the SLM
    uv run scripts/amplitude_shape_demo.py --iters 0  # open loop only (no feedback)
    uv run scripts/amplitude_shape_demo.py --no-show  # save plot, reset SLM, no window

The output spectrum (per SLM stripe) is made proportional to the profile below across
the band covered by the input (short -> long wavelength), with flat phase. See
pulseshaping/amplitude.py. Saves to data/amplitude_shape/<timestamp>/.
"""

import argparse
from datetime import datetime
from pathlib import Path

import matplotlib
import numpy as np


def target_profile(wl: np.ndarray) -> np.ndarray:
    x = (wl - wl.min()) / (wl.max() - wl.min())  # 0 = short-wavelength edge
    t = np.zeros_like(x)
    seg = lambda a, b: (x >= a) & (x < b)
    t[seg(0.00, 0.22)] = x[seg(0.00, 0.22)] / 0.22                     # ramp up
    g = seg(0.30, 0.62)                                                 # (0.22-0.30 zero)
    t[g] = np.exp(-0.5 * ((x[g] - 0.46) / 0.05) ** 2)                  # Gaussian
    t[seg(0.70, 0.74)] = (x[seg(0.70, 0.74)] - 0.70) / 0.04            # (0.62-0.70 zero), step up
    t[seg(0.74, 1.0001)] = 1 - (x[seg(0.74, 1.0001)] - 0.74) / 0.26    # ramp down
    return np.clip(t, 0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exposure", type=float, default=1.5)
    ap.add_argument("--avg", type=int, default=5)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--no-show", action="store_true")
    ap.add_argument("--sim", action="store_true", help="simulated instruments")
    args = ap.parse_args()
    if args.no_show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from pulseshaping.amplitude import plot_result, shape_spectrum

    out = Path(__file__).resolve().parents[1] / "data" / "amplitude_shape" / (datetime.now().strftime("%Y%m%d_%H%M%S") + ("_sim" if args.sim else ""))
    out.mkdir(parents=True, exist_ok=True)
    r = shape_spectrum(target_profile, exposure_ms=args.exposure, avg=args.avg, iters=args.iters,
                       leave_on=not args.no_show, sim=args.sim)
    r.save(out / "data.npz")
    fig = plot_result(r, "Spectrum: ramp | zero | Gaussian | zero | step + ramp")
    fig.savefig(out / "amplitude_shape.png", dpi=90)
    print(f"Saved to {out}")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
