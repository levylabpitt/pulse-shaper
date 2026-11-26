"""Calibration routines: polarizer/extinction check, stripe map, per-stripe phase calibration, verification.

All take a :class:`~pulseshaping.rig.Rig` (real or simulated instruments) and a
:class:`~pulseshaping.rig.Context`, and assume parallel polarizers.
Live partial results go out through ``ctx.data`` (names documented per routine).
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from ..rig import Context, Rig
from ..slm.dualmask import N_PIXELS, PhaseCalibration, PixelMap, StripeCalibration

REF_EVERY = 10  # phase sweep: fresh reference every N levels (the source drifts)
REF_SETTLE_S = 1.0  # extra LC settling after a reference (mode switch + large level jump)


# -- 1. checks ------------------------------------------------------------------------------

def polarizer_check(rig: Rig, ctx: Context, avg: int = 3) -> dict:
    """Equal levels on both masks (pure phase) should leave T ~ 1; extinction from a B sweep.

    ctx.data: "check_equal" (level, wl, T), "check_extinction" (levels, mean T so far).
    """
    ref = rig.reference_hi(avg)
    band = ref > 0.2 * ref.max()
    for m in "AB":
        rig.set_mode(m, False)
    equal = {}
    levels = [0, 1000, 2000, 3000]
    for i, lv in enumerate(levels):
        ctx.progress(i / 20, f"A = B = {lv}")
        rig.set_levels(lv, lv)
        T = rig.spectrum(avg, settle=True) / np.where(ref > 0, ref, np.nan)
        equal[lv] = float(np.nanmean(T[band]))
        ctx.data("check_equal", (lv, rig.wavelength, T))
    sweep = np.arange(400, 1401, 50)
    tmean = []
    for i, lv in enumerate(sweep):
        ctx.progress(0.2 + 0.8 * i / len(sweep), f"extinction: A = 4095, B = {lv}")
        rig.set_levels(4095, lv)
        T = rig.spectrum(avg, settle=True) / np.where(ref > 0, ref, np.nan)
        tmean.append(float(np.nanmean(T[band])))
        ctx.data("check_extinction", (sweep[: i + 1], np.array(tmean)))
    rig.set_levels(0, 0)
    tmin = min(tmean)
    eq_dev = max(abs(v - 1) for lv, v in equal.items() if lv >= 1000)
    return {"equal": equal, "extinction_levels": sweep, "extinction_T": np.array(tmean),
            "T_min": tmin, "extinction_ratio": 1 / max(tmin, 1e-6), "level_min": int(sweep[int(np.argmin(tmean))]),
            "equal_ok": eq_dev < 0.06, "extinction_ok": tmin < 0.05}


# -- 2. stripe map ------------------------------------------------------------------------------

def stripe_map(rig: Rig, ctx: Context, block: int = 8, avg: int = 3, mode: str = "LO") -> dict:
    """Darken blocks of stripes on mask B (A transparent) and locate the dips.

    ctx.data: "map_dip" (stripe centre, wavelength, depth, ratio spectrum).
    Returns centres/dips/depths of accepted dips and the fitted PixelMap.
    """
    wl = rig.wavelength
    ref0 = rig.reference_hi(avg)
    band = ref0 > 0.1 * ref0.max()
    wl_c = float(np.average(wl[band], weights=ref0[band]))
    fac = PhaseCalibration.from_factory(mode)
    order = np.argsort(fac.phi_b)
    lv_pi = int(np.interp(np.pi * wl_c / fac.ref_wavelength_nm, fac.phi_b[order], fac.levels[order]))
    for m in "AB":
        rig.set_mode(m, mode == "HI")
    starts = list(range(0, N_PIXELS - block + 1, 2 * block))
    noise = np.std([rig.spectrum(1)[band] / ref0[band] for _ in range(3)], axis=0).mean()
    rows = []
    for i, start in enumerate(starts):
        ctx.progress(i / len(starts), f"stripes {start}-{start + block - 1}")
        rig.set_levels(4095, 4095)
        ref = rig.spectrum(avg, settle=True)
        b = np.full(N_PIXELS, 4095)
        b[start:start + block] = lv_pi
        rig.set_levels(np.full(N_PIXELS, 4095), b)
        r = rig.spectrum(avg, settle=True) / np.where(ref > 0, ref, np.nan)
        loss = np.convolve(np.nan_to_num(np.where(band, 1 - r, 0)), np.ones(15) / 15, mode="same")
        k = int(loss.argmax())
        win = slice(max(k - 60, 0), k + 60)
        w = np.clip(loss[win], 0, None)
        dip = float(np.sum(wl[win] * w) / max(np.sum(w), 1e-12))
        rows.append((start + (block - 1) / 2, dip, float(loss.max())))
        ctx.data("map_dip", (rows[-1][0], dip, rows[-1][2], wl, r))
    rig.set_levels(0, 0)
    depths = np.array([d for _, _, d in rows])
    thresh = max(0.3 * depths.max(), 5 * noise)
    ok = depths >= thresh
    centres = np.array([c for c, _, _ in rows])[ok]
    dips = np.array([d for _, d, _ in rows])[ok]
    if ok.sum() < 3:
        raise RuntimeError(f"only {ok.sum()} dips found; check light/polarizers")
    pm = PixelMap.fit(centres, dips, deg=2)
    resid = dips - pm.wavelength(centres)
    return {"centres": centres, "dips": dips, "depths": depths[ok], "all": rows, "pixelmap": pm,
            "rms_nm": float(resid.std()), "level_pi": lv_pi, "threshold": thresh,
            "nm_per_stripe": float(np.mean(np.gradient(pm.wavelength())))}


# -- 3. phase calibration ---------------------------------------------------------------------------

def sweep_levels(curve633: np.ndarray, step: float) -> np.ndarray:
    """Levels 0..4095 such that the factory retardance changes by ~``step`` rad between them."""
    targets = np.arange(curve633[-1], curve633[0], step)
    lv = np.interp(targets, curve633[::-1], np.arange(4096)[::-1])
    return np.unique(np.concatenate([[0, 4095], np.rint(lv)])).astype(int)


def fit_stripe(T: np.ndarray, f: np.ndarray, eps: float):
    """Retardance curve from transmission T(levels), factory shape f (633 nm) fixing the branch.

    Model: dphi = s * (f - eps) + c ; T = cos^2(dphi/2). Returns (phi_abs, s, c, rms_T).
    """
    def cost(s, c):
        return np.mean((T[None] - np.cos(0.5 * (s[:, None] * (f - eps)[None] + c)) ** 2) ** 2, axis=-1)

    s_grid = np.linspace(0.4, 1.2, 801)
    s0 = s_grid[np.argmin(cost(s_grid, 0.0))]
    best = (np.inf, s0, 0.0)
    for c in np.linspace(-0.6, 0.6, 61):
        ss = np.linspace(s0 - 0.02, s0 + 0.02, 81)
        e = cost(ss, c)
        k = np.argmin(e)
        if e[k] < best[0]:
            best = (e[k], ss[k], c)
    err, s, c = best
    model = s * (f - eps) + c
    a = np.arccos(np.sqrt(np.clip(T, 0, 1)))
    k = np.round(model / 2 / np.pi)
    cands = np.stack([2 * (k * np.pi + a), 2 * (k * np.pi - a), 2 * ((k + 1) * np.pi - a), 2 * ((k - 1) * np.pi + a)])
    pick = np.argmin(np.abs(cands - model[None]), axis=0)
    meas = np.take_along_axis(cands, pick[None], axis=0)[0]
    good = (T > 0.08) & (T < 0.92)
    corr = np.zeros_like(model)
    if good.sum() > 5:
        idx = np.arange(len(T))
        corr = np.interp(idx, idx[good], (meas - model)[good])
        corr = np.convolve(np.pad(corr, 2, mode="edge"), np.ones(5) / 5, mode="valid")
    dphi = np.minimum.accumulate(model + corr)
    return dphi + s * eps, float(s), float(c), float(np.sqrt(err))


@dataclass
class PhaseCalResult:
    cal: StripeCalibration
    raw: dict  # mask -> (levels, S, R, Rmean)
    info: dict  # mask -> dict(lit, s, c, rms, s_fit)
    wl: np.ndarray
    temps: tuple


def phase_calibration(rig: Rig, ctx: Context, mode: str = "LO", step: float = 0.12, avg: int = 3,
                      threshold: float = 0.05, max_fit_rms: float = 0.1) -> PhaseCalResult:
    """Sweep each mask against the other at HIGH/4095 and fit every illuminated stripe.

    ``threshold``: a stripe is calibrated if its light exceeds this fraction of the peak
    (lower = wider coverage, noisier wings). Stripes whose fit rms exceeds ``max_fit_rms``
    fall back to the scaled factory model.
    ctx.data: "phasecal_row" (mask, index, n_levels, level, wl, T row).
    """
    pm = rig.pixelmap
    if pm is None:
        raise RuntimeError("phase calibration needs a stripe map")
    wl = rig.wavelength
    stripe_wl = pm.wavelength()
    fac = PhaseCalibration.from_factory(mode)
    fac_hi = PhaseCalibration.from_factory("HI")
    fcurve = {"A": fac.phi_a, "B": fac.phi_b}
    eps633 = {"A": fac_hi.phi_b[-1], "B": fac_hi.phi_a[-1]}
    slm = rig.slm
    temps0 = (slm.temperature("A"), slm.temperature("B"))
    raw = {}
    for mi, mask in enumerate("AB"):
        other = "B" if mask == "A" else "A"
        levels = sweep_levels(fcurve[mask], step)
        rig.set_mode(other, True)

        def reference():
            rig.set_mode(mask, True)
            rig.set_levels(4095, 4095)
            s = rig.spectrum(avg, settle=True)
            rig.set_mode(mask, mode == "HI")
            return s

        refs, refs_i, data = [reference()], [0], []
        after_ref = True
        for i, lv in enumerate(levels):
            ctx.progress((mi + i / len(levels)) / 2, f"mask {mask}: level {lv} ({i + 1}/{len(levels)})")
            if i and i % REF_EVERY == 0:
                refs.append(reference())
                refs_i.append(i)
                after_ref = True
            full_other = np.full(N_PIXELS, 4095)
            full_mask = np.full(N_PIXELS, lv)
            rig.set_levels(*((full_mask, full_other) if mask == "A" else (full_other, full_mask)))
            if after_ref:  # the jump back from HIGH/4095 needs longer than the usual settle time
                time.sleep(REF_SETTLE_S)
                rig.spectrum(1)
                after_ref = False
            s = rig.spectrum(avg, settle=True)
            data.append(s)
            ctx.data("phasecal_row", (mask, i, len(levels), int(lv), wl, s / np.where(refs[-1] > 0, refs[-1], np.nan)))
        refs.append(reference())
        refs_i.append(len(levels))
        # reference at each sweep point: linear interpolation between the bracketing references
        rs, ri = np.array(refs), np.array(refs_i, float)
        R = []
        for i in range(len(levels)):
            k = int(np.clip(np.searchsorted(ri, i, side="right"), 1, len(ri) - 1))
            w = float(np.clip((i - ri[k - 1]) / max(ri[k] - ri[k - 1], 1e-12), 0, 1))
            R.append(rs[k - 1] * (1 - w) + rs[k] * w)
        raw[mask] = (levels, np.array(data), np.array(R), rs.mean(0))
        rig.set_mode(other, mode == "HI")
    temps1 = (slm.temperature("A"), slm.temperature("B"))
    rig.set_levels(0, 0)

    ctx.progress(0.99, "fitting stripes")
    half_w = np.maximum(0.5 * np.abs(np.gradient(stripe_wl)), 0.25)
    phis, info = {}, {}
    for mask in "AB":
        levels, S, R, Rmean = raw[mask]
        T = S / np.where(R > 0, R, np.nan)
        f = np.interp(levels, np.arange(4096), fcurve[mask])
        lit = np.zeros(N_PIXELS, bool)
        phi = np.zeros((N_PIXELS, len(levels)))
        s_arr, c_arr, rms = (np.full(N_PIXELS, np.nan) for _ in range(3))
        for j in range(N_PIXELS):
            sel = np.abs(wl - stripe_wl[j]) <= half_w[j]
            if not sel.any() or Rmean[sel].mean() < threshold * Rmean.max():
                continue
            ctx.check()
            Tj = np.nanmean(T[:, sel], axis=1)
            phi[j], s_arr[j], c_arr[j], rms[j] = fit_stripe(Tj, f, eps633[mask])
            lit[j] = rms[j] <= max_fit_rms
        good = lit & np.isfinite(rms)
        if good.sum() < 5:
            raise RuntimeError(f"mask {mask}: only {good.sum()} stripes calibrated; check light/alignment")
        p = np.polyfit(1 / stripe_wl[good], s_arr[good], 1)
        c_med = float(np.median(c_arr[good]))
        for j in np.where(~lit)[0]:
            phi[j] = np.polyval(p, 1 / stripe_wl[j]) * f + c_med
        phis[mask] = (levels, phi)
        info[mask] = dict(lit=lit, s=s_arr, c=c_arr, rms=rms, s_fit=p)

    cal = StripeCalibration(phis["A"][0], phis["A"][1], phis["B"][0], phis["B"][1],
                            meta=dict(mode=mode, temperature=[*temps0, *temps1], measured_a=info["A"]["lit"],
                                      measured_b=info["B"]["lit"], pixelmap=list(pm.coeffs), threshold=threshold))
    return PhaseCalResult(cal, raw, info, wl, (*temps0, *temps1))


# -- 4. verification ----------------------------------------------------------------------------------

def verify(rig: Rig, ctx: Context, avg: int = 3) -> dict:
    """Amplitude/phase targets through the active calibration; T measured vs |a|^2 per stripe.

    ctx.data: "verify" (name, stripes, target, measured).
    """
    cal = rig.cal
    lit = np.asarray(cal.meta["measured_a"]) & np.asarray(cal.meta["measured_b"])
    j = np.arange(N_PIXELS)
    chirp = 0.002 * (j - np.mean(np.where(lit)[0])) ** 2
    tests = {
        "amp 1, phase 0": (np.ones(N_PIXELS), np.zeros(N_PIXELS)),
        "amp 1, chirp": (np.ones(N_PIXELS), chirp),
        "amp 0.7": (np.full(N_PIXELS, 0.7), np.zeros(N_PIXELS)),
        "amp 0.4": (np.full(N_PIXELS, 0.4), np.zeros(N_PIXELS)),
        "amp 0.4, chirp": (np.full(N_PIXELS, 0.4), chirp),
        "amp cos (40 stripes)": (0.55 + 0.45 * np.cos(2 * np.pi * j / 40), np.zeros(N_PIXELS)),
    }
    out = {}
    for i, (name, (amp, ph)) in enumerate(tests.items()):
        ctx.progress(i / len(tests), name)
        ref = rig.per_stripe(rig.reference_hi(avg))
        rig.apply_shape(amp, ph)
        T = rig.per_stripe(rig.spectrum(avg, settle=True)) / np.where(ref > 0, ref, np.nan)
        target = amp ** 2
        err = (T - target)[lit]
        out[name] = {"target": float(np.mean(target[lit])), "measured": float(np.nanmean(T[lit])),
                     "rms": float(np.sqrt(np.nanmean(err ** 2)))}
        ctx.data("verify", (name, j[lit], target[lit], T[lit]))
    rig.apply_shape(np.ones(N_PIXELS), np.zeros(N_PIXELS))
    return out
