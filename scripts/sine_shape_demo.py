"""Amplitude-shaping demo: sinusoidally modulated spectrum.

    uv run scripts/sine_shape_demo.py                       # 5 periods, full depth
    uv run scripts/sine_shape_demo.py --periods 8 --depth 0.6
    uv run scripts/sine_shape_demo.py --no-show             # save plot, reset SLM, no window

Target spectral intensity across the band: (1 + depth * cos(2 pi * periods * x)) / (1 + depth),
with x linear in optical FREQUENCY (0..1 across the band), flat phase. A spectrum
modulated with frequency period dnu corresponds in time to the main pulse plus
satellite pulses at +-1/dnu (shown in the flat-phase time panel).
See pulseshaping/amplitude.py. Saves to data/sine_shape/<timestamp>/.
"""

import argparse
from datetime import datetime
from pathlib import Path

import matplotlib
import numpy as np

C_NM_FS = 299.792458


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--periods", type=float, default=5.0, help="sine periods across the band")
    ap.add_argument("--depth", type=float, default=1.0, help="modulation depth 0..1 (1 = down to zero)")
    ap.add_argument("--phase", type=float, default=np.pi,
                    help="sine phase offset (rad); default pi puts minima at the weak band edges")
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

    info = {}

    def target(wl):
        nu = C_NM_FS / wl  # PHz
        x = (nu.max() - nu) / (nu.max() - nu.min())  # 0 at short wavelength, linear in frequency
        info["dnu_THz"] = 1e3 * (nu.max() - nu.min()) / args.periods
        return (1 + args.depth * np.cos(2 * np.pi * args.periods * x + args.phase)) / (1 + args.depth)

    out = Path(__file__).resolve().parents[1] / "data" / "sine_shape" / (datetime.now().strftime("%Y%m%d_%H%M%S") + ("_sim" if args.sim else ""))
    out.mkdir(parents=True, exist_ok=True)
    r = shape_spectrum(target, exposure_ms=args.exposure, avg=args.avg, iters=args.iters,
                       leave_on=not args.no_show, sim=args.sim)
    r.save(out / "data.npz")
    sat_fs = 1e3 / info["dnu_THz"]
    print(f"Modulation period {info['dnu_THz']:.1f} THz -> satellite pulses at +-{sat_fs:.0f} fs (flat phase)")
    fig = plot_result(r, f"Spectrum: sinusoidal modulation, {args.periods:g} periods, depth {args.depth:g} "
                         f"(period {info['dnu_THz']:.1f} THz)", t_range=max(400, 2.5 * sat_fs))
    for t0 in (-sat_fs, sat_fs):
        fig.axes[-1].axvline(t0, color="C0", ls=":", lw=0.8)
    fig.savefig(out / "sine_shape.png", dpi=90)
    print(f"Saved to {out}")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
