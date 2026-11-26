"""Dual-mask SLM math (Jenoptik SLM-S640d): target (amplitude, phase) <-> per-mask drive levels.

Geometry (datasheet): two nematic LC masks, extraordinary axes at +45 deg (mask A)
and -45 deg (mask B), 640 strips each, 97 um pitch, 12-bit drive (0..4095).

With a polarizer along x before the SLM and an analyzer along x after it, the
transmitted field of each strip is (common ordinary-ray phase dropped)::

    E_out / E_in = exp(i (phiA + phiB) / 2) * cos((phiA - phiB) / 2)

so the *sum* of the mask retardances sets the spectral phase and the *difference*
sets the amplitude. (Crossed analyzer: i exp(i(phiA+phiB)/2) sin((phiA-phiB)/2).)

This module is hardware-independent. Phase-vs-drive calibration is measured with
the spectrometer (see ``calibrate_*`` scripts, to come) and stored in
:class:`PhaseCalibration`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

N_PIXELS = 640
PIXEL_PITCH_MM = 0.097
MAX_LEVEL = 4095  # 12-bit


def masks_to_field(phi_a: np.ndarray, phi_b: np.ndarray, crossed: bool = False) -> np.ndarray:
    """Complex transmission per strip for given mask retardances (rad)."""
    s = np.exp(0.5j * (np.asarray(phi_a) + np.asarray(phi_b)))
    d = 0.5 * (np.asarray(phi_a) - np.asarray(phi_b))
    return 1j * s * np.sin(d) if crossed else s * np.cos(d)


def field_to_masks(amplitude: np.ndarray, phase: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mask retardances (rad) giving ``amplitude`` (-1..1) and ``phase`` (rad), parallel polarizers.

    phiA = phase + arccos(amplitude), phiB = phase - arccos(amplitude). A negative
    amplitude is the same field with an extra pi phase (mask difference past pi);
    the closed loop uses it to null dark stripes from either side.
    Results are wrapped to [0, 2pi); the caller adds 2pi multiples if the
    calibrated range needs it (see :meth:`StripeCalibration.levels_for`).
    """
    amplitude = np.clip(np.asarray(amplitude, dtype=float), -1.0, 1.0)
    delta = np.arccos(amplitude)
    phase = np.asarray(phase, dtype=float)
    return np.mod(phase + delta, 2 * np.pi), np.mod(phase - delta, 2 * np.pi)


@dataclass
class PixelMap:
    """Strip index -> wavelength (nm), from a linear-dispersion fit ``wl = c0 + c1*px + c2*px^2``."""

    coeffs: tuple[float, ...] = (0.0, 1.0)  # placeholder until measured

    def wavelength(self, pixel: np.ndarray | None = None) -> np.ndarray:
        px = np.arange(N_PIXELS) if pixel is None else np.asarray(pixel, dtype=float)
        return np.polynomial.polynomial.polyval(px, self.coeffs)

    @classmethod
    def fit(cls, pixels, wavelengths, deg: int = 2) -> PixelMap:
        return cls(tuple(float(c) for c in np.polynomial.polynomial.polyfit(pixels, wavelengths, deg)))

    def save(self, path: str | Path, **meta) -> None:
        Path(path).write_text(json.dumps({"coeffs": list(self.coeffs), **meta}, indent=2))

    @classmethod
    def load(cls, path: str | Path) -> PixelMap:
        return cls(tuple(json.loads(Path(path).read_text())["coeffs"]))


@dataclass
class StripeCalibration:
    """Measured retardance vs drive level for every stripe of both masks.

    ``phi_a[j]`` is the retardance (rad) of mask A, stripe ``j``, at drive levels
    ``levels_a`` (same for B). Curves decrease with level. Stripes that were not
    illuminated during calibration are filled from a scaled factory model
    (``meta["measured"]`` marks which were measured). Made by ``scripts/calibrate_phase.py``.
    """

    levels_a: np.ndarray  # (Ma,) increasing
    phi_a: np.ndarray  # (640, Ma)
    levels_b: np.ndarray  # (Mb,)
    phi_b: np.ndarray  # (640, Mb)
    meta: dict = field(default_factory=dict)

    # cost weights for the smooth branch choice (see _level_smooth)
    STEEP_COST = 0.05  # per stripe, x (local |dphi/dlevel| / typical mid-range slope)
    JUMP_COST = 1.0  # per neighbour pair, x (level jump / 1000)^2

    @staticmethod
    def _candidates(target: np.ndarray, levels: np.ndarray, curves: np.ndarray):
        """All 2pi branches of each stripe's target within its calibrated range.

        Returns (levels, steepness) arrays of shape (640, K), padded with NaN.
        """
        two_pi = 2 * np.pi
        cand_l, cand_s = [], []
        for j in range(N_PIXELS):
            c = curves[j]
            lo, hi = c.min(), c.max()
            if hi - lo < two_pi:
                raise ValueError(f"stripe {j}: calibrated range {hi - lo:.2f} rad < 2pi")
            t0 = target[j] + two_pi * np.ceil((lo - target[j]) / two_pi)
            vals = t0 + two_pi * np.arange(int((hi - t0) // two_pi) + 1)
            lv = np.interp(vals, c[::-1], levels[::-1])
            slope = np.abs(np.gradient(c, levels))
            mid = (levels >= 1000) & (levels <= 3000)
            ref = np.median(slope[mid]) if mid.any() else np.median(slope)
            cand_l.append(lv)
            cand_s.append(np.interp(lv, levels, slope) / max(ref, 1e-12))
        k = max(len(x) for x in cand_l)
        pad = lambda rows: np.array([np.pad(r, (0, k - len(r)), constant_values=np.nan) for r in rows])
        return pad(cand_l), pad(cand_s)

    @classmethod
    def _level_highest(cls, target, levels, curves) -> np.ndarray:
        """Smallest retardance >= the curve minimum, i.e. the highest usable level, per stripe."""
        lv, _ = cls._candidates(target, levels, curves)
        return np.clip(np.rint(lv[:, 0]), 0, MAX_LEVEL).astype(np.uint16)

    @classmethod
    def _level_smooth(cls, target, levels, curves, weights) -> np.ndarray:
        """Pick each stripe's 2pi branch to minimise (steepness + level jumps), weighted per stripe.

        Steep parts of the curve (low levels) amplify calibration and LC errors; big level
        jumps between neighbours (2pi wraps) create fringing-field leaks. Exact minimum by
        dynamic programming over the stripes (Viterbi, <= ~4 branches per stripe).
        """
        lv, steep = cls._candidates(target, levels, curves)
        w = np.ones(N_PIXELS) if weights is None else np.asarray(weights, float)
        unary = np.where(np.isnan(lv), np.inf, cls.STEEP_COST * w[:, None] * np.nan_to_num(steep))
        cost = unary[0].copy()
        back = np.zeros(lv.shape, dtype=int)
        for j in range(1, N_PIXELS):
            wp = max(w[j], w[j - 1])
            jump = (lv[j][:, None] - lv[j - 1][None, :]) / 1000.0  # [cur, prev]
            pair = cls.JUMP_COST * wp * np.nan_to_num(jump, nan=1e6) ** 2
            tot = cost[None, :] + pair
            back[j] = np.argmin(tot, axis=1)
            cost = unary[j] + tot[np.arange(lv.shape[1]), back[j]]
        path = np.empty(N_PIXELS, dtype=int)
        path[-1] = int(np.argmin(cost))
        for j in range(N_PIXELS - 1, 0, -1):
            path[j - 1] = back[j][path[j]]
        return np.clip(np.rint(lv[np.arange(N_PIXELS), path]), 0, MAX_LEVEL).astype(np.uint16)

    FREE_GRID = 64  # phase samples for the free-phase choice
    FREE_MARGIN = 0.5  # rad: the chosen phase must stay flat this far either side (room for the null search)
    FREE_RAMP = 6  # stripes over which a free region blends from its lit neighbour's phase

    def _steep_table(self, mask: str) -> np.ndarray:
        """(640, FREE_GRID): lowest steepness reachable (any 2pi branch) for each phase mod 2pi."""
        cache = self.__dict__.setdefault("_steep_cache", {})
        if mask not in cache:
            levels, curves = (self.levels_a, self.phi_a) if mask == "A" else (self.levels_b, self.phi_b)
            grid = np.linspace(0, 2 * np.pi, self.FREE_GRID, endpoint=False)
            table = np.empty((N_PIXELS, grid.size))
            for g, ph in enumerate(grid):
                _, steep = self._candidates(np.full(N_PIXELS, ph), levels, curves)
                table[:, g] = np.nanmin(steep, axis=1)
            cache[mask] = table
        return cache[mask]

    def free_phase(self, amplitude: np.ndarray, phase: np.ndarray, free: np.ndarray) -> np.ndarray:
        """Replace the phase on ``free`` stripes (no transmitted light, phase irrelevant) by one
        common value per contiguous free region, chosen so both masks sit on the flattest
        (best calibrated, most stable) part of their curves. Constant within a region: no wraps."""
        out = np.asarray(phase, float).copy()
        free = np.asarray(free, bool)
        if not free.any():
            return out
        delta = np.arccos(np.clip(np.asarray(amplitude, float), -1, 1))
        g = self.FREE_GRID
        step = 2 * np.pi / g
        # worst steepness within +-FREE_MARGIN: never park a mask at the end of its range, where a
        # small amplitude change would flip it to another 2pi branch on the steep part of the curve
        k = int(np.ceil(self.FREE_MARGIN / step))
        ta, tb = (np.max([np.roll(t, s, axis=1) for s in range(-k, k + 1)], axis=0)
                  for t in (self._steep_table("A"), self._steep_table("B")))
        edges = np.flatnonzero(np.diff(np.concatenate([[0], free.astype(int), [0]])))
        for start, stop in zip(edges[::2], edges[1::2]):
            j = np.arange(start, stop)
            d = np.rint(delta[j] / step).astype(int)[:, None]
            ia = (d + np.arange(g)[None, :]) % g  # phi_A = p + delta
            ib = (np.arange(g)[None, :] - d) % g  # phi_B = p - delta
            cost = ta[j[:, None], ia].sum(axis=0) + tb[j[:, None], ib].sum(axis=0)
            best = np.argmin(cost) * step
            out[j] = best
            # ramp from the neighbouring lit stripes' phase into the chosen value, so the boundary
            # has no abrupt level step right next to transmitted light
            r = min(self.FREE_RAMP, (stop - start) // 2)
            for edge, idx in ((start - 1, np.arange(start, start + r)), (stop, np.arange(stop - 1, stop - 1 - r, -1))):
                if 0 <= edge < N_PIXELS and r > 0:
                    pe = phase[edge]
                    pe = pe - 2 * np.pi * np.round((pe - best) / (2 * np.pi))  # within pi of best
                    frac = (np.arange(1, r + 1) / (r + 1))
                    out[idx] = pe + (best - pe) * frac
        return out

    def levels_for(self, phi_a: np.ndarray, phi_b: np.ndarray, wavelengths_nm=None, weights=None,
                   strategy: str = "smooth"):
        """Drive levels (uint16) for target retardances per stripe.

        ``strategy``: "smooth" (default) picks 2pi branches that avoid steep curve regions and
        level jumps where ``weights`` (per-stripe importance, e.g. light x darkness) is high;
        "highest" always takes the highest usable level (the original behaviour).
        """
        pa, pb = np.asarray(phi_a, float), np.asarray(phi_b, float)
        if strategy == "highest":
            return (self._level_highest(pa, self.levels_a, self.phi_a),
                    self._level_highest(pb, self.levels_b, self.phi_b))
        return (self._level_smooth(pa, self.levels_a, self.phi_a, weights),
                self._level_smooth(pb, self.levels_b, self.phi_b, weights))

    def phase_of(self, levels_a: np.ndarray, levels_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Inverse: retardances (rad) produced by given per-stripe levels."""
        pa = np.array([np.interp(levels_a[j], self.levels_a, self.phi_a[j]) for j in range(N_PIXELS)])
        pb = np.array([np.interp(levels_b[j], self.levels_b, self.phi_b[j]) for j in range(N_PIXELS)])
        return pa, pb

    def save(self, path: str | Path) -> None:
        np.savez(path, levels_a=self.levels_a, phi_a=self.phi_a, levels_b=self.levels_b,
                 phi_b=self.phi_b, meta=np.array(self.meta, dtype=object))

    @classmethod
    def load(cls, path: str | Path) -> StripeCalibration:
        d = np.load(path, allow_pickle=True)
        return cls(d["levels_a"], d["phi_a"], d["levels_b"], d["phi_b"], d["meta"].item())


@dataclass
class PhaseCalibration:
    """Retardance vs drive level, per mask, measured at ``ref_wavelength_nm``.

    Retardance at other wavelengths is scaled as ``phi(lambda) = phi_ref * lambda_ref / lambda``
    (ignores LC birefringence dispersion -- good to ~10 % over a few tens of nm;
    a per-wavelength table can replace this later).
    """

    ref_wavelength_nm: float
    levels: np.ndarray  # shape (M,), increasing drive levels
    phi_a: np.ndarray  # shape (M,), unwrapped retardance of mask A at those levels (rad)
    phi_b: np.ndarray  # shape (M,), same for mask B
    meta: dict = field(default_factory=dict)

    def _level(self, phi_target: np.ndarray, phi_curve: np.ndarray, wl: np.ndarray) -> np.ndarray:
        # Retardance curve rescaled to each strip's wavelength.
        scale = self.ref_wavelength_nm / wl  # (640,)
        lo = phi_curve.min() * scale
        hi = phi_curve.max() * scale
        two_pi = 2 * np.pi
        # Lift target into the available window [lo, hi) by adding 2pi multiples.
        t = phi_target + two_pi * np.ceil((lo - phi_target) / two_pi)
        if np.any(t > hi + 1e-9):
            raise ValueError("Calibrated retardance range < 2pi at some wavelengths")
        # phi_curve is monotonic in level (LC retardance decreases with voltage; handle either sign).
        order = np.argsort(phi_curve)
        out = np.empty_like(t)
        for i, (ti, si) in enumerate(zip(t, scale)):
            out[i] = np.interp(ti / si, phi_curve[order], self.levels[order])
        return np.clip(np.rint(out), 0, MAX_LEVEL).astype(np.uint16)

    def levels_for(self, phi_a: np.ndarray, phi_b: np.ndarray, wavelengths_nm: np.ndarray):
        """Drive levels (uint16, 0..4095) for target retardances on each strip."""
        wl = np.asarray(wavelengths_nm, dtype=float)
        return self._level(phi_a, self.phi_a, wl), self._level(phi_b, self.phi_b, wl)

    def save(self, path: str | Path) -> None:
        np.savez(path, ref_wavelength_nm=self.ref_wavelength_nm, levels=self.levels,
                 phi_a=self.phi_a, phi_b=self.phi_b, meta=np.array(self.meta, dtype=object))

    @classmethod
    def from_factory(cls, voltage: str = "HI", guid: str = "19980008664C20B1") -> PhaseCalibration:
        """Jenoptik's factory curves (633 nm) shipped on the CD, for ``voltage`` 'HI' or 'LO' mode.

        File format: line 1 = wavelength (nm), then 4096 retardances (rad) for counts 0..4095.
        """
        folder = Path(__file__).with_name("factory_cal")
        curves = {}
        for mask in "AB":
            vals = np.loadtxt(folder / f"voltdep_{guid}_{mask}_{voltage.upper()}_.dat")
            wl, curves[mask] = float(vals[0]), vals[1:]
        return cls(wl, np.arange(len(curves["A"]), dtype=float), curves["A"], curves["B"],
                   {"source": "factory", "voltage": voltage.upper(), "guid": guid})

    @classmethod
    def load(cls, path: str | Path) -> PhaseCalibration:
        d = np.load(path, allow_pickle=True)
        return cls(float(d["ref_wavelength_nm"]), d["levels"], d["phi_a"], d["phi_b"], d["meta"].item())


def shape_to_levels(
    amplitude: np.ndarray, phase: np.ndarray, pixel_map: PixelMap, cal: PhaseCalibration | StripeCalibration,
    weights: np.ndarray | None = None, strategy: str = "smooth", free: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Target (amplitude -1..1, phase) per strip -> (levels_A, levels_B), each 640 x uint16.

    ``weights``/``strategy`` select the 2pi branches; ``free`` marks stripes whose phase is
    irrelevant (StripeCalibration only, see levels_for / free_phase).
    """
    if free is not None and isinstance(cal, StripeCalibration) and strategy != "highest":
        phase = cal.free_phase(amplitude, phase, free)
    phi_a, phi_b = field_to_masks(amplitude, phase)
    if isinstance(cal, StripeCalibration):
        return cal.levels_for(phi_a, phi_b, weights=weights, strategy=strategy)
    return cal.levels_for(phi_a, phi_b, pixel_map.wavelength())
