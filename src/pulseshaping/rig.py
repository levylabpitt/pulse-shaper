"""Instrument-agnostic access to the shaper (real or simulated instruments).

:class:`Rig` wraps a spectrometer and an SLM (either may be ``None``) plus the active
calibration, and provides the operations every routine needs: averaged spectra with
LC settling, per-stripe binning, tracked SLM state and HIGH/4095 references.

:class:`Context` carries progress reporting and cancellation for long routines; the GUI
passes one that emits Qt signals, scripts can use the default (prints progress).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from .slm.dualmask import N_PIXELS, PixelMap, StripeCalibration, shape_to_levels

SETTLE_S = 0.3  # LC response margin after changing the SLM


class Cancelled(Exception):
    pass


def stripe_bins(wl: np.ndarray, pixelmap: PixelMap) -> list[np.ndarray]:
    """Spectrometer-pixel masks for each SLM stripe."""
    swl = pixelmap.wavelength()
    half = np.maximum(0.5 * np.abs(np.gradient(swl)), 0.25)
    return [np.abs(wl - swl[j]) <= half[j] for j in range(N_PIXELS)]


def bin_per_stripe(s: np.ndarray, bins: list[np.ndarray]) -> np.ndarray:
    return np.array([s[b].mean() if b.any() else 0.0 for b in bins])


@dataclass
class Context:
    """Progress + cancellation hooks for long routines."""

    on_progress: Callable[[float, str], None] | None = None
    on_data: Callable[[str, object], None] | None = None  # live partial results (name, payload)
    is_cancelled: Callable[[], bool] = lambda: False
    _last_msg: str = field(default="", repr=False)

    def progress(self, fraction: float, message: str = "") -> None:
        if self.is_cancelled():
            raise Cancelled()
        if self.on_progress:
            self.on_progress(fraction, message)
        elif message and message != self._last_msg:
            print(f"[{fraction * 100:5.1f} %] {message}")
            self._last_msg = message

    def data(self, name: str, payload) -> None:
        if self.on_data:
            self.on_data(name, payload)

    def check(self) -> None:
        if self.is_cancelled():
            raise Cancelled()


class Rig:
    def __init__(self, spec=None, slm=None, pixelmap: PixelMap | None = None,
                 cal: StripeCalibration | None = None):
        self.spec = spec
        self.slm = slm
        self.pixelmap = pixelmap
        self.cal = cal
        self.dark: np.ndarray | None = None  # optional extra background (on top of the CCD dark level)
        self.levels_a = np.zeros(N_PIXELS, dtype=np.uint16)
        self.levels_b = np.zeros(N_PIXELS, dtype=np.uint16)
        self.high = {"A": False, "B": False}
        self._bins_key = None
        self._bins = None

    # -- spectrometer ------------------------------------------------------------

    @property
    def wavelength(self) -> np.ndarray:
        return self.spec.wavelength

    def spectrum(self, avg: int = 1, settle: bool = False) -> np.ndarray:
        """Averaged dark-subtracted spectrum. ``settle``: wait for the LC and flush one frame."""
        if settle:
            time.sleep(SETTLE_S)
            self.spec.get_raw_frame()
        s = np.mean([self.spec.get_spectrum()[1] for _ in range(max(1, avg))], axis=0)
        return s - self.dark if self.dark is not None else s

    def stripe_bins(self) -> list[np.ndarray]:
        """Spectrometer-pixel masks for each SLM stripe (needs a pixel map)."""
        key = (tuple(self.pixelmap.coeffs), id(self.spec))
        if self._bins_key != key:
            self._bins = stripe_bins(self.wavelength, self.pixelmap)
            self._bins_key = key
        return self._bins

    def per_stripe(self, s: np.ndarray) -> np.ndarray:
        return bin_per_stripe(s, self.stripe_bins())

    # -- SLM -----------------------------------------------------------------------

    def set_levels(self, a, b) -> None:
        a = np.broadcast_to(np.asarray(a), (N_PIXELS,)).astype(np.uint16)
        b = np.broadcast_to(np.asarray(b), (N_PIXELS,)).astype(np.uint16)
        self.slm.set_levels(a, b)
        self.levels_a, self.levels_b = a.copy(), b.copy()

    def set_mode(self, mask: str, high: bool) -> None:
        self.slm.set_high_voltage(mask, high)
        self.high[mask] = bool(high)

    def init_slm(self) -> None:
        self.slm.init()
        self.levels_a[:] = 0
        self.levels_b[:] = 0
        self.high = {"A": False, "B": False}

    def apply_shape(self, amplitude, phase, weights=None, strategy: str = "smooth",
                    free=None) -> tuple[np.ndarray, np.ndarray]:
        """Amplitude (-1..1) + phase (rad) per stripe through the active calibration.

        ``weights``/``strategy``: 2pi-branch choice, see StripeCalibration.levels_for."""
        if self.cal is None or self.pixelmap is None:
            raise RuntimeError("no calibration loaded")
        for m in "AB":
            mode_high = self.cal.meta.get("mode", "LO") == "HI"
            if self.high[m] != mode_high:
                self.set_mode(m, mode_high)
        la, lb = shape_to_levels(np.clip(amplitude, -1, 1), phase, self.pixelmap, self.cal, weights, strategy, free)
        self.set_levels(la, lb)
        return la, lb

    def reference_hi(self, avg: int = 3) -> np.ndarray:
        """Spectrum with both masks HIGH/4095 (nearly inactive, T ~ 1); restores the modes after."""
        prev = dict(self.high)
        for m in "AB":
            self.set_mode(m, True)
        self.set_levels(4095, 4095)
        s = self.spectrum(avg, settle=True)
        for m in "AB":
            self.set_mode(m, prev[m])
        return s


class open_rig:
    """Context manager for scripts: connect (real or simulated) instruments + load the default calibration.

        with open_rig(sim=False, exposure_ms=1.5) as rig:
            ...
    The SLM is initialised on entry; on exit it is reset unless ``leave_on`` is True.
    """

    def __init__(self, sim: bool = False, exposure_ms: float = 1.5, load_calibration: bool = True,
                 leave_on: bool = False):
        self.sim, self.exposure_ms, self.load, self.leave_on = sim, exposure_ms, load_calibration, leave_on
        self.rig = None

    def __enter__(self) -> Rig:
        from .slm import CAL_DIR
        if self.sim:
            from .sim import SimSLM, SimSpectrometer, SimWorld
            world = SimWorld()
            spec, slm = SimSpectrometer(world, exposure_ms=self.exposure_ms), SimSLM(world)
        else:
            from .slm import JenoptikSLM
            from .spectrometer import ASEQSpectrometer
            spec = ASEQSpectrometer(exposure_ms=self.exposure_ms)
            try:
                slm = JenoptikSLM()
            except Exception:
                spec.close()
                raise
        pm = cal = None
        if self.load:
            if (CAL_DIR / "pixelmap.json").exists():
                pm = PixelMap.load(CAL_DIR / "pixelmap.json")
            if (CAL_DIR / "phase_LO.npz").exists():
                cal = StripeCalibration.load(CAL_DIR / "phase_LO.npz")
        self.rig = Rig(spec, slm, pm, cal)
        return self.rig

    def __exit__(self, *exc) -> None:
        r = self.rig
        try:
            if not self.leave_on:
                r.init_slm()
        finally:
            r.slm.close()
            r.spec.close()
