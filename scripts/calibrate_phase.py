"""Per-stripe phase calibration of the SLM-S640d with the spectrometer (parallel polarizers).

    uv run scripts/calibrate_phase.py [--mode LO] [--threshold 5] [--step 0.12] [--avg 3] [--sim]

Each mask is swept against the other at HIGH/4095; every stripe whose light exceeds
--threshold % of the peak gets its own retardance curve (factory curve shape fixes the
2pi branch, measured phases refine it). Unlit stripes use the scaled factory model.
Afterwards the calibration is verified with amplitude/phase targets.

Writes calibration/history/phase_<mode>_<timestamp>.npz and makes it the default
(calibration/phase_<mode>.npz) unless --no-default; plots in data/phase_cal/<timestamp>/.
Same routines as the GUI's Calibration tab (pulseshaping/routines/calibration.py).
"""

import argparse
import shutil
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pulseshaping.rig import Context, open_rig
from pulseshaping.routines.calibration import phase_calibration, verify
from pulseshaping.slm import CAL_DIR, N_PIXELS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="LO", choices=["LO", "HI"])
    ap.add_argument("--exposure", type=float, default=1.5)
    ap.add_argument("--avg", type=int, default=3)
    ap.add_argument("--step", type=float, default=0.12, help="phase step at 633 nm between sweep levels (rad)")
    ap.add_argument("--threshold", type=float, default=5.0, help="calibrate stripes above this %% of the peak")
    ap.add_argument("--no-default", action="store_true", help="only save to history, keep the current default")
    ap.add_argument("--sim", action="store_true", help="simulated instruments")
    args = ap.parse_args()

    out = Path(__file__).resolve().parents[1] / "data" / "phase_cal" / (datetime.now().strftime("%Y%m%d_%H%M%S") + ("_sim" if args.sim else ""))
    out.mkdir(parents=True, exist_ok=True)
    ctx = Context()

    with open_rig(sim=args.sim, exposure_ms=args.exposure) as rig:
        if rig.pixelmap is None:
            raise SystemExit("No stripe map (calibration/pixelmap.json): run scripts/system_test.py --accept first")
        res = phase_calibration(rig, ctx, args.mode, args.step, args.avg, args.threshold / 100)
        swl = rig.pixelmap.wavelength()
        for m in "AB":
            info = res.info[m]
            idx = np.where(info["lit"])[0]
            print(f"Mask {m}: {idx.size} stripes ({swl[idx.max()]:.0f}-{swl[idx.min()]:.0f} nm), fit rms in T "
                  f"median {np.nanmedian(info['rms'][info['lit']]):.3f}; s(800 nm) = {np.polyval(info['s_fit'], 1 / 800):.3f}")
        t = res.temps
        print(f"SLM temperature {t[0]:.1f}/{t[1]:.1f} -> {t[2]:.1f}/{t[3]:.1f} C")

        stamp = out.name
        res.cal.meta.update(date=stamp, sim=args.sim)
        res.cal.save(out / f"phase_{args.mode}.npz")
        if not args.sim:
            hist = CAL_DIR / "history"
            hist.mkdir(parents=True, exist_ok=True)
            res.cal.save(hist / f"phase_{args.mode}_{stamp}.npz")
            if not args.no_default:
                shutil.copy(hist / f"phase_{args.mode}_{stamp}.npz", CAL_DIR / f"phase_{args.mode}.npz")
                print(f"New default: calibration/phase_{args.mode}.npz")

        rig.cal = res.cal
        print("\nVerification:")
        ver = verify(rig, ctx, args.avg)
        for name, v in ver.items():
            print(f"  {name:24s}: target T {v['target']:.3f}, measured {v['measured']:.3f}, rms error {v['rms']:.3f}")

    np.savez(out / "raw.npz", wl=res.wl, **{f"{m}_{k}": v for m in "AB"
                                           for k, v in zip(("levels", "S", "R", "Rmean"), res.raw[m])})
    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    for r, m in enumerate("AB"):
        levels, S, R, _ = res.raw[m]
        T = S / np.where(R > 0, R, np.nan)
        lit = res.info[m]["lit"]
        band = (res.wl > swl[lit].min()) & (res.wl < swl[lit].max())
        ax[r, 0].imshow(T[:, band], aspect="auto", vmin=0, vmax=1.1,
                        extent=[res.wl[band].min(), res.wl[band].max(), levels[-1], levels[0]])
        ax[r, 0].set(title=f"Mask {m}: T(level, nm)", xlabel="nm", ylabel="level")
        ax[r, 1].plot(np.arange(N_PIXELS), res.info[m]["rms"], ".", ms=3)
        ax[r, 1].set(title=f"Mask {m}: fit rms per stripe", xlabel="stripe", ylabel="rms (T)")
        phi = res.cal.phi_a if m == "A" else res.cal.phi_b
        lv = res.cal.levels_a if m == "A" else res.cal.levels_b
        for j in np.where(lit)[0][:: max(1, lit.sum() // 6)]:
            ax[r, 2].plot(lv, phi[j], lw=0.8, label=f"{swl[j]:.0f} nm")
        ax[r, 2].set(title=f"Mask {m} retardance", xlabel="level", ylabel="rad")
        ax[r, 2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "phase_cal.png", dpi=85)
    print(f"\nPlots/data: {out}")


if __name__ == "__main__":
    main()
