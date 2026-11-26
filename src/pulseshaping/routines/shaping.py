"""Applying shapes: open loop and closed loop (spectrometer feedback on the amplitude)."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

from ..rig import Context, Rig
from ..shapes import Design

EDGE_STRIPES = 2  # band-edge stripes excluded from the error: spectrometer blur mixes in the neighbours
DARK_T = 0.01  # target transmission below which a stripe is nulled by search instead of scaled
NULL_STEP = 0.15  # probe step of the dark-stripe null (amplitude units)


@dataclass
class ShapeRun:
    amplitude: np.ndarray  # final per-stripe field amplitude sent (signed)
    phase: np.ndarray
    levels_a: np.ndarray
    levels_b: np.ndarray
    spectrum: np.ndarray  # final measured spectrum (spectrometer pixels)
    per_stripe: np.ndarray  # final measured output per stripe
    input_per_stripe: np.ndarray  # unshaped (amplitude 1, same phase) per stripe, last measured
    rms: list  # per iteration, relative to the target peak (nan if no target)
    open_loop_spectrum: np.ndarray
    dark_leak: list  # per iteration: mean output in dark-target stripes / target peak


def _core(band):
    sel = band.copy()
    idx = np.where(sel)[0]
    if idx.size > 2 * EDGE_STRIPES + 2:
        sel[idx[:EDGE_STRIPES]] = False
        sel[idx[-EDGE_STRIPES:]] = False
    return sel


def _rms(out, target, band):
    sel = _core(band & np.isfinite(target))
    if not sel.any():
        return float("nan")
    peak = np.nanmax(target[sel])
    return float(np.sqrt(np.mean(((out - target)[sel] / max(peak, 1e-12)) ** 2)))


def run_shape(rig: Rig, ctx: Context, d: Design, iterations: int = 0, avg: int = 3,
              strategy: str = "smooth") -> ShapeRun:
    """Apply a design; with ``iterations`` > 0, refine the amplitude from spectrometer feedback.

    Feedback target: in output mode the absolute per-stripe output ``d.target_out``; in mask
    mode the transmission ``d.T`` relative to a freshly measured unshaped input.
    Bright stripes are corrected multiplicatively. Dark-target stripes (T < DARK_T, with dark
    neighbours) are nulled with a signed amplitude: near a null T(a) = c + k (a + e)^2, so one probe
    step gives the calibration error e and the next setting is a = -e (refined by a parabola fit
    once three points exist; a step that made a stripe worse is undone).
    """
    from ..slm.dualmask import StripeCalibration
    ones = np.ones_like(d.amplitude)
    n_steps = 2 * iterations + 2
    w = d.weights
    # choose the phase of free (unlit / dark) stripes once and keep it fixed: re-choosing it while
    # the null search moves the amplitude would shift the operating point between iterations
    phase = d.phase
    if d.free is not None and isinstance(rig.cal, StripeCalibration) and strategy != "highest":
        phase = rig.cal.free_phase(d.amplitude, d.phase, d.free)
    ctx.progress(0, "measuring unshaped input")
    rig.apply_shape(ones, phase, w, strategy)
    s_in = rig.spectrum(avg, settle=True)
    i_in = rig.per_stripe(s_in)
    amp = d.amplitude.astype(float).copy()
    mask_mode = d.k is None
    rms, leak, open_loop = [], [], None
    # null-search state for dark stripes
    best_amp = amp.copy()
    best_T = np.full(amp.size, np.inf)
    hist_a: list = []
    hist_T: list = []
    for it in range(iterations + 1):
        ctx.progress((2 * it + 1) / n_steps, f"iteration {it}/{iterations}" if iterations else "applying")
        la, lb = rig.apply_shape(amp, phase, w, strategy)
        s = rig.spectrum(avg, settle=True)
        o = rig.per_stripe(s)
        want = i_in * d.T if mask_mode else d.target_out
        target = np.where(d.band, want, np.nan)
        rms.append(_rms(o, target, d.band))
        valid = i_in > 0.02 * max(i_in.max(), 1e-12)
        T_want = d.T if mask_mode else np.clip(np.nan_to_num(d.target_out) / np.where(valid, i_in, np.inf), 0, 1)
        dark = _core(d.band) & valid & (T_want <= DARK_T)
        # only stripes whose neighbours are dark too: at the edge of a dark region the spectrometer
        # blur mixes in bright neighbours, which the null model cannot account for
        dark[1:-1] &= dark[:-2] & dark[2:]
        dark[[0, -1]] = False
        peak = np.nanmax(np.where(_core(d.band), target, np.nan)) if np.isfinite(target).any() else 1.0
        leak.append(float(np.mean(o[dark]) / max(peak, 1e-12)) if dark.any() else float("nan"))
        if open_loop is None:
            open_loop = s
        ctx.data("shape_iteration", {"iteration": it, "spectrum": s, "per_stripe": o, "rms": rms[-1],
                                     "target": want, "dark_leak": leak[-1]})
        if it == iterations:
            break
        ctx.progress((2 * it + 2) / n_steps, f"iteration {it}: refreshing input")
        rig.apply_shape(ones, phase, w, strategy)
        i_in = rig.per_stripe(rig.spectrum(avg, settle=True))
        valid = i_in > 0.02 * max(i_in.max(), 1e-12)
        T_meas = np.clip(o / np.where(valid, i_in, np.inf), 1e-4, None)

        # bright stripes: multiplicative correction of |a|
        bright = d.band & valid & (T_want > DARK_T)
        gain = np.where(bright, np.sqrt(np.clip(T_want, 0, 1) / T_meas), 1.0)
        amp = np.where(bright, np.clip(np.abs(amp) * gain ** 0.8, 0, 1), amp)

        # dark stripes: model-based null. Near a null T(a) = c + k (a + e)^2 (c: polarizer floor,
        # e: calibration error). After a probe step, solve for e and jump to a = -e.
        hist_a.append(amp.copy())
        hist_T.append(T_meas.copy())
        improved = dark & (T_meas < best_T)
        best_T = np.where(improved, T_meas, best_T)
        best_amp = np.where(improved, amp, best_amp)
        A, Tm = np.array(hist_a), np.array(hist_T)
        new = amp.copy()
        for j in np.where(dark)[0]:
            a, t = A[:, j], Tm[:, j]
            if len(a) < 2 or np.ptp(a) < 1e-3:
                new[j] = a[-1] + NULL_STEP  # probe
                continue
            if len(a) >= 3 and np.ptp(a) > 1e-3:
                with warnings.catch_warnings():  # ill-conditioned when the probes are close: handled below
                    warnings.simplefilter("ignore")
                    k2, k1, _ = np.polyfit(a, t, 2)
                e = k1 / (2 * k2) if k2 > 0.2 else (np.polyfit(a, t - a ** 2, 1)[0] / 2)
            else:  # two points, unit curvature: T - a^2 is linear in a with slope 2e
                e = np.polyfit(a, t - a ** 2, 1)[0] / 2
            new[j] = -e
        # safeguard: where the last model step made things worse (blur from bright neighbours can
        # mislead the model on narrow dark features), go back to the best setting measured so far
        regressed = dark & (len(hist_T) >= 3) & (T_meas > 1.15 * best_T + 1e-3)
        new = np.where(regressed, best_amp, new)
        if it + 1 == iterations:  # last application: no untested jumps far from the best setting
            new = np.where(np.abs(new - best_amp) > 0.15, best_amp, new)
        amp = np.where(dark, np.clip(new, -0.5, 0.5), amp)
    ctx.progress(1, "done")
    return ShapeRun(amp, phase, la, lb, s, o, i_in, rms, open_loop, leak)
