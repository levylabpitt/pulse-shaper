"""Target shapes for the pulse shaper (pure numpy, no hardware).

Amplitude presets are defined across a band of stripes; each preset function receives
``wl`` (stripe wavelengths in the band, nm), ``x`` (0 at the short-wavelength edge ->
1 at the long edge), ``nu`` (PHz) and a parameter dict, and returns the relative spectral
intensity 0..1 (a transmission T for "mask" mode, or the output spectrum shape for
"output" mode).

The spectral phase is a Taylor expansion around lambda0 (GDD, TOD, FOD in fs^2, fs^3,
fs^4) plus an optional sinusoidal phase and a free formula.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

C_NM_FS = 299.792458
SLOPE_WARN = 0.5  # rad/stripe: above this the shaper starts to lose light
SLOPE_MAX = np.pi  # rad/stripe: aliasing limit


@dataclass
class Param:
    key: str
    label: str
    default: float | str
    lo: float = 0.0
    hi: float = 1.0
    step: float = 0.1
    decimals: int = 2
    suffix: str = ""


@dataclass
class Preset:
    params: list[Param]
    fn: object
    help: str = ""


def _seg(x, a, b):
    return (x >= a) & (x < b)


def _composite(wl, x, nu, p):
    t = np.zeros_like(x)
    t[_seg(x, 0, 0.22)] = x[_seg(x, 0, 0.22)] / 0.22
    g = _seg(x, 0.30, 0.62)
    t[g] = np.exp(-0.5 * ((x[g] - 0.46) / 0.05) ** 2)
    t[_seg(x, 0.70, 0.74)] = (x[_seg(x, 0.70, 0.74)] - 0.70) / 0.04
    t[_seg(x, 0.74, 1.0001)] = 1 - (x[_seg(x, 0.74, 1.0001)] - 0.74) / 0.26
    return t


def _formula(wl, x, nu, p):
    expr = str(p["expr"]).strip() or "1"
    return np.broadcast_to(np.asarray(eval(expr, {"np": np, "__builtins__": {}},  # noqa: S307 (local user input)
                                           {"x": x, "wl": wl, "nu": nu, "pi": np.pi}), float), x.shape)


def _xnu(nu):
    """0..1 linear in frequency, 0 at the short-wavelength (high-frequency) edge."""
    return (nu.max() - nu) / max(nu.max() - nu.min(), 1e-12)


PRESETS: dict[str, Preset] = {
    "Flat": Preset([Param("level", "Level", 1.0, 0, 1, 0.05)],
                   lambda wl, x, nu, p: np.full_like(x, p["level"])),
    "Gaussian": Preset([Param("center", "Centre", 800.0, 400, 1100, 1, 1, "nm"),
                        Param("fwhm", "FWHM", 40.0, 1, 500, 1, 1, "nm")],
                       lambda wl, x, nu, p: np.exp(-4 * np.log(2) * ((wl - p["center"]) / p["fwhm"]) ** 2)),
    "Super-Gaussian": Preset([Param("center", "Centre", 800.0, 400, 1100, 1, 1, "nm"),
                              Param("fwhm", "FWHM", 80.0, 1, 500, 1, 1, "nm"),
                              Param("order", "Order", 4.0, 1, 20, 1, 0)],
                             lambda wl, x, nu, p: np.exp(-np.log(2) * np.abs(2 * (wl - p["center"]) / p["fwhm"])
                                                         ** (2 * p["order"]))),
    "Sine": Preset([Param("periods", "Periods", 5.0, 0.5, 40, 0.5, 1),
                    Param("depth", "Depth", 1.0, 0, 1, 0.05),
                    Param("phase", "Phase", 3.14159, -6.3, 6.3, 0.1, 2, "rad")],
                   lambda wl, x, nu, p: (1 + p["depth"] * np.cos(2 * np.pi * p["periods"] * _xnu(nu) + p["phase"]))
                   / (1 + p["depth"]),
                   "Periodic in frequency -> satellite pulses at ±1/period (flat phase)."),
    "Notch": Preset([Param("center", "Centre", 800.0, 400, 1100, 1, 1, "nm"),
                     Param("width", "Width (FWHM)", 5.0, 0.5, 200, 0.5, 1, "nm"),
                     Param("depth", "Depth", 1.0, 0, 1, 0.05)],
                    lambda wl, x, nu, p: 1 - p["depth"] * np.exp(-4 * np.log(2) * ((wl - p["center"]) / p["width"]) ** 2)),
    "Ramp": Preset([Param("start", "Start (short λ)", 0.0, 0, 1, 0.05),
                    Param("end", "End (long λ)", 1.0, 0, 1, 0.05)],
                   lambda wl, x, nu, p: p["start"] + (p["end"] - p["start"]) * x),
    "Ramp|gap|Gaussian|gap|ramp": Preset([], _composite, "The demo shape from scripts/amplitude_shape_demo.py."),
    "Formula": Preset([Param("expr", "T =", "0.5 + 0.5*np.cos(2*pi*6*x)")], _formula,
                      "numpy expression of x (0..1 across band), wl (nm), nu (PHz); np and pi available."),
}


@dataclass
class PhaseSpec:
    lam0: float = 800.0  # nm
    gdd: float = 0.0  # fs^2
    tod: float = 0.0  # fs^3
    fod: float = 0.0  # fs^4
    sine_amp: float = 0.0  # rad
    sine_tau: float = 100.0  # fs (sine phase  A sin(tau * (w - w0)))
    sine_phase: float = 0.0  # rad
    formula: str = ""  # extra phase (rad) as expression of w (rad/fs, offset from w0), wl, x

    def evaluate(self, wl: np.ndarray, x: np.ndarray | None = None) -> np.ndarray:
        w = 2 * np.pi * C_NM_FS / np.asarray(wl, float)  # rad/fs
        dw = w - 2 * np.pi * C_NM_FS / self.lam0
        phi = self.gdd / 2 * dw ** 2 + self.tod / 6 * dw ** 3 + self.fod / 24 * dw ** 4
        if self.sine_amp:
            phi = phi + self.sine_amp * np.sin(self.sine_tau * dw + self.sine_phase)
        if self.formula.strip():
            x = np.zeros_like(dw) if x is None else x
            phi = phi + np.broadcast_to(np.asarray(eval(self.formula, {"np": np, "__builtins__": {}},  # noqa: S307
                                                        {"w": dw, "wl": wl, "x": x, "pi": np.pi}), float), dw.shape)
        return phi

    def is_flat(self) -> bool:
        return not (self.gdd or self.tod or self.fod or self.sine_amp or self.formula.strip())


@dataclass
class ShapeSpec:
    """Everything needed to reproduce a shape (saved as JSON)."""

    band: tuple[float, float] = (742.0, 885.0)  # nm
    outside: str = "pass"  # stripes outside the band: "pass" (T=1) or "block" (T=0)
    mode: str = "mask"  # "mask": T(lambda) = profile ; "output": output spectrum ∝ profile
    preset: str = "Flat"
    params: dict = field(default_factory=dict)
    phase: PhaseSpec = field(default_factory=PhaseSpec)

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        d["band"] = list(self.band)
        d["phase"] = dict(self.phase.__dict__)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> ShapeSpec:
        d = dict(d)
        d["band"] = tuple(d["band"])
        d["phase"] = PhaseSpec(**d.get("phase", {}))
        return cls(**d)


@dataclass
class Design:
    band: np.ndarray  # bool per stripe
    profile: np.ndarray  # 0..1 per stripe (0 outside band)
    T: np.ndarray  # requested SLM transmission per stripe
    amplitude: np.ndarray  # sqrt(T)
    phase: np.ndarray  # rad per stripe
    predicted: np.ndarray | None  # per-stripe output prediction (counts) if an input was given
    target_out: np.ndarray | None  # per-stripe output target (counts) for closed loop
    k: float | None  # output mode scale
    slope: np.ndarray  # |dphi| per stripe (rad)
    warnings: list[str]
    lit: np.ndarray  # stripes carrying transmitted light (phase matters there)
    weights: np.ndarray | None = None  # per-stripe importance for the 2pi-branch choice
    free: np.ndarray | None = None  # stripes whose phase is irrelevant (no transmitted light)


def design(spec: ShapeSpec, stripe_wl: np.ndarray, input_per_stripe: np.ndarray | None = None,
           usable: np.ndarray | None = None, profile_fn=None) -> Design:
    """Turn a ShapeSpec into per-stripe transmission + phase (+ prediction if the input is known).

    ``usable``: stripes that may be shaped (e.g. calibrated ones); default all.
    ``profile_fn``: optional custom profile ``f(wl_band_nm) -> 0..1`` instead of the preset.
    """
    n = stripe_wl.size
    lo, hi = sorted(spec.band)
    band = (stripe_wl >= lo) & (stripe_wl <= hi)
    if usable is not None:
        band &= usable
    warnings = []
    profile = np.zeros(n)
    if band.sum() >= 2:
        wl = stripe_wl[band]
        x = (wl - wl.min()) / max(wl.max() - wl.min(), 1e-12)
        nu = C_NM_FS / wl
        if profile_fn is not None:
            profile[band] = np.clip(profile_fn(wl), 0, 1)
        else:
            p = {q.key: spec.params.get(q.key, q.default) for q in PRESETS[spec.preset].params}
            profile[band] = np.clip(PRESETS[spec.preset].fn(wl, x, nu, p), 0, 1)
    else:
        warnings.append("Band contains no usable stripes")

    outside_T = 1.0 if spec.outside == "pass" else 0.0
    k = None
    target_out = None
    if spec.mode == "output":
        if input_per_stripe is None:
            warnings.append("Output mode needs a reference spectrum")
            T = np.where(band, profile, outside_T)
        else:
            sel = band & (profile > 0.2) & (input_per_stripe > 0)
            if sel.any():
                k = float(np.percentile(input_per_stripe[sel] / profile[sel], 5))
                T = np.where(band, np.clip(k * profile / np.where(input_per_stripe > 0, input_per_stripe, np.inf), 0, 1),
                             outside_T)
                target_out = np.where(band, k * profile, np.nan)
            else:
                T = np.where(band, profile, outside_T)
                warnings.append("No light in the band")
    else:
        T = np.where(band, profile, outside_T)
        if input_per_stripe is not None:
            target_out = np.where(band, input_per_stripe * profile, np.nan)

    xs = (stripe_wl - lo) / max(hi - lo, 1e-12)
    phase = spec.phase.evaluate(stripe_wl, xs)
    if not np.all(np.isfinite(phase)):
        warnings.append("Phase formula gave non-finite values; set to 0 there")
        phase = np.nan_to_num(phase)
    # where no light is transmitted (dark target, or no input light) the phase is irrelevant: mark
    # those stripes free, so the level computation can pick a phase that keeps both masks on the
    # flat, well-calibrated part of their curves without wraps (see StripeCalibration.free_phase)
    care = T > DONT_CARE_T
    if input_per_stripe is not None:
        care &= input_per_stripe > 0.01 * max(input_per_stripe.max(), 1e-12)
    free = ~care
    slope = np.zeros(n)
    slope[1:] = np.abs(np.diff(phase))
    # stripes that carry transmitted light: the phase only matters there
    lit = band.copy()
    if input_per_stripe is not None:
        lit |= (input_per_stripe > 0.05 * max(input_per_stripe.max(), 1e-12)) & (T > 0.01)
    worst = slope[lit].max() if lit.any() else 0.0
    if worst > SLOPE_MAX:
        warnings.append(f"Phase slope up to {worst:.2f} rad/stripe > pi: aliased (shape not realisable)")
    elif worst > SLOPE_WARN:
        warnings.append(f"Phase slope up to {worst:.2f} rad/stripe: expect light loss (> {SLOPE_WARN} rad/stripe)")
    predicted = None if input_per_stripe is None else input_per_stripe * T
    weights = branch_weights(T, band, input_per_stripe)
    return Design(band, profile, T, np.sqrt(T), phase, predicted, target_out, k, slope, warnings, lit, weights, free)


def branch_weights(T: np.ndarray, band: np.ndarray, input_per_stripe: np.ndarray | None = None) -> np.ndarray:
    """Per-stripe importance for choosing 2pi branches: where light arrives, and most where the
    target is dark (calibration errors and wrap leaks show up as light that should not be there)."""
    if input_per_stripe is not None:
        light = input_per_stripe > 0.02 * max(input_per_stripe.max(), 1e-12)
    else:
        light = band
    return 0.03 + light * (1.0 + 3.0 * (1.0 - np.clip(T, 0, 1)))


DONT_CARE_T = 0.01  # stripes transmitting less than this carry no phase information


def time_window_fs(stripe_wl: np.ndarray, band: np.ndarray) -> float:
    """Largest delay the stripe sampling supports (pi phase step per stripe)."""
    if band.sum() < 2:
        return float("nan")
    w = 2 * np.pi * C_NM_FS / stripe_wl[band]
    return float(np.pi / np.median(np.abs(np.diff(w))))
