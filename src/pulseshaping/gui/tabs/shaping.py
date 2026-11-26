"""Shaping tab: define amplitude + phase targets, preview, apply (open loop) or optimize (closed loop)."""

from __future__ import annotations

import json
import logging
from datetime import datetime

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit,
                               QPushButton, QScrollArea, QTabWidget, QVBoxLayout, QWidget)

from ...analysis import temporal_intensity
from ...rig import bin_per_stripe, stripe_bins
from ...routines.shaping import run_shape
from ...shapes import PRESETS, SLOPE_WARN, PhaseSpec, ShapeSpec, design, time_window_fs
from ...slm.dualmask import N_PIXELS, shape_to_levels
from ..system import DATA_DIR, System, session_dir
from .. import theme
from ..widgets import (PEN, add_legend, combo, dspin, ispin, make_plot, muted, plots_and_controls, primary,
                       side_panel, stripe_plot, warn_label)

log = logging.getLogger("pulseshaping")
SHAPES_DIR = DATA_DIR / "shapes"


class ShapingTab(QWidget):
    def __init__(self, system: System):
        super().__init__()
        self.sys = system
        self._bins_key = None
        self._bins = None
        self.design = None
        self.last_run = None
        self._param_widgets: dict = {}
        self._conv: list = []

        # -- plots
        self.plots = QTabWidget()
        self.spec_plot, self.spec_top = stripe_plot()
        add_legend(self.spec_plot)
        self.c_ref = self.spec_plot.plot(pen=PEN["ref"], name="input (reference)")
        self.c_pred = self.spec_plot.plot(pen=PEN["pred"], name="predicted")
        self.c_target = self.spec_plot.plot(pen=PEN["target"], name="target")
        self.c_meas = self.spec_plot.plot(pen=PEN["meas"], name="measured")
        self.band_region = pg.LinearRegionItem(brush=pg.mkBrush(*theme.COLOR["band"]),
                                               pen=pg.mkPen(theme.COLOR["pred"], width=1))
        self.spec_plot.addItem(self.band_region)
        self.plots.addTab(self.spec_plot, "Spectrum")

        self.phase_plot, self.phase_top = stripe_plot(ylabel="Phase (rad)")
        self.c_phase = self.phase_plot.plot(pen=PEN["phase"])
        self.c_slope = self.phase_plot.plot(pen=None, symbol="o", symbolSize=5, symbolBrush=theme.ERROR,
                                            symbolPen=None)
        self.plots.addTab(self.phase_plot, "Phase")

        self.time_plot = make_plot("Assumes the input pulse has flat spectral phase", "Time (fs)",
                                   "Intensity (norm. to input peak)")
        self.t_in = self.time_plot.plot(pen=PEN["ref"], name="input, flat phase")
        self.t_pred = self.time_plot.plot(pen=PEN["pred"], name="shaped (predicted)")
        self.t_meas = self.time_plot.plot(pen=PEN["meas"], name="shaped (measured |E|, target phase)")
        self.plots.addTab(self.time_plot, "Time")

        self.lv_plot = make_plot("", "Stripe", "Level")
        self.l_a = self.lv_plot.plot(pen=PEN["a"], name="A (to send)", stepMode="center")
        self.l_b = self.lv_plot.plot(pen=PEN["b"], name="B (to send)", stepMode="center")
        self.plots.addTab(self.lv_plot, "SLM levels")

        self.conv_plot = make_plot("", "Iteration", "rms error (fraction of target peak)", legend=False)
        self.c_conv = self.conv_plot.plot(pen=PEN["meas"], symbol="o", symbolBrush=theme.COLOR["meas"])
        self.plots.addTab(self.conv_plot, "Convergence")

        # -- band
        self.band_lo = dspin(300, 1200, 742, 1, 1, "nm")
        self.band_hi = dspin(300, 1200, 885, 1, 1, "nm")
        self.band_auto = QPushButton("Auto")
        self.band_thresh = dspin(0.5, 90, 10, 1, 1, "%")
        self.outside = combo(["pass (T = 1)", "block (T = 0)"])
        band = QGroupBox("Band")
        f = QFormLayout(band)
        f.addRow("From", self.band_lo)
        f.addRow("To", self.band_hi)
        row = QHBoxLayout()
        row.addWidget(self.band_auto)
        row.addWidget(QLabel("above"))
        row.addWidget(self.band_thresh)
        f.addRow(row)
        f.addRow("Outside band", self.outside)

        # -- amplitude
        self.mode = combo(["Transmission mask T(λ)", "Output spectrum ∝ shape"])
        self.preset = combo(list(PRESETS))
        self.params_box = QWidget()
        self.params_form = QFormLayout(self.params_box)
        self.params_form.setContentsMargins(0, 0, 0, 0)
        self.preset_help = muted("")
        amp = QGroupBox("Amplitude")
        f2 = QFormLayout(amp)
        f2.addRow("Mode", self.mode)
        f2.addRow("Shape", self.preset)
        f2.addRow(self.params_box)
        f2.addRow(self.preset_help)

        # -- phase
        self.lam0 = dspin(300, 1200, 800, 1, 1, "nm")
        self.gdd = dspin(-1e5, 1e5, 0, 50, 0, "fs²")
        self.tod = dspin(-1e7, 1e7, 0, 500, 0, "fs³")
        self.fod = dspin(-1e9, 1e9, 0, 5000, 0, "fs⁴")
        self.sine_amp = dspin(-20, 20, 0, 0.1, 2, "rad")
        self.sine_tau = dspin(0, 5000, 100, 10, 0, "fs")
        self.sine_ph = dspin(-6.3, 6.3, 0, 0.1, 2, "rad")
        self.phase_formula = QLineEdit()
        self.phase_formula.setPlaceholderText("extra phase(w, wl, x), e.g. pi*(wl>800)")
        self.phase_info = muted("")
        ph = QGroupBox("Phase")
        f3 = QFormLayout(ph)
        for lbl, w in (("λ₀", self.lam0), ("GDD", self.gdd), ("TOD", self.tod), ("FOD", self.fod),
                       ("Sine amplitude", self.sine_amp), ("Sine delay τ", self.sine_tau),
                       ("Sine phase", self.sine_ph), ("Formula", self.phase_formula)):
            f3.addRow(lbl, w)
        f3.addRow(self.phase_info)

        # -- actions
        self.input_btn = QPushButton("Measure input (unshaped)")
        self.input_btn.setToolTip("Sets the reference: amplitude 1, flat phase through the calibration.")
        self.apply_btn = primary(QPushButton("Apply (open loop)"))
        self.opt_btn = QPushButton("Optimize (closed loop)")
        self.iters = ispin(1, 20, 3, suffix="iter")
        self.avg = ispin(1, 50, 3, suffix="avg")
        self.flat_btn = QPushButton("Flat (amp 1, phase 0)")
        self.save_btn = QPushButton("Save shape…")
        self.load_btn = QPushButton("Load shape…")
        act = QGroupBox("Run")
        v = QVBoxLayout(act)
        v.addWidget(self.input_btn)
        v.addWidget(self.apply_btn)
        r2 = QHBoxLayout()
        r2.addWidget(self.opt_btn, 1)
        r2.addWidget(self.iters)
        r2.addWidget(self.avg)
        v.addLayout(r2)
        v.addWidget(self.flat_btn)
        r3 = QHBoxLayout()
        r3.addWidget(self.save_btn)
        r3.addWidget(self.load_btn)
        v.addLayout(r3)
        self.result = QLabel("")
        self.result.setWordWrap(True)
        self.warn = warn_label()
        v.addWidget(self.warn)
        v.addWidget(self.result)
        self.hw_controls = [self.input_btn, self.apply_btn, self.opt_btn, self.flat_btn]

        lay = QHBoxLayout(self)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.addWidget(plots_and_controls(self.plots, side_panel(act, band, amp, ph, min_chars=38), 400))

        # -- wiring
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(150)
        self._timer.timeout.connect(self.update_preview)
        for w in (self.band_lo, self.band_hi, self.lam0, self.gdd, self.tod, self.fod, self.sine_amp,
                  self.sine_tau, self.sine_ph):
            w.valueChanged.connect(self._schedule)
        for w in (self.outside, self.mode):
            w.currentIndexChanged.connect(self._schedule)
        self.mode.currentIndexChanged.connect(self._mode_changed)
        self.phase_formula.editingFinished.connect(self._schedule)
        self.preset.currentTextChanged.connect(self._build_params)
        self.band_region.sigRegionChangeFinished.connect(self._region_moved)
        self.band_auto.clicked.connect(self._auto_band)
        self.input_btn.clicked.connect(self._measure_input)
        self.apply_btn.clicked.connect(lambda: self._run(0))
        self.opt_btn.clicked.connect(lambda: self._run(self.iters.value()))
        self.flat_btn.clicked.connect(self._flat)
        self.save_btn.clicked.connect(self._save)
        self.load_btn.clicked.connect(self._load)
        self.sys.reference_changed.connect(self._schedule)
        self.sys.calibration_changed.connect(self._on_cal)
        self.sys.state_changed.connect(self._on_state)
        self.sys.job_data.connect(self._on_job_data)

        self._build_params(self.preset.currentText())
        self._on_cal()
        self._on_state(self.sys.state)

    # -- spec <-> widgets ----------------------------------------------------------------

    def spec(self) -> ShapeSpec:
        params = {}
        for key, w in self._param_widgets.items():
            params[key] = w.text() if isinstance(w, QLineEdit) else w.value()
        return ShapeSpec(
            band=(self.band_lo.value(), self.band_hi.value()),
            outside="pass" if self.outside.currentIndex() == 0 else "block",
            mode="mask" if self.mode.currentIndex() == 0 else "output",
            preset=self.preset.currentText(), params=params,
            phase=PhaseSpec(self.lam0.value(), self.gdd.value(), self.tod.value(), self.fod.value(),
                            self.sine_amp.value(), self.sine_tau.value(), self.sine_ph.value(),
                            self.phase_formula.text()))

    def set_spec(self, s: ShapeSpec) -> None:
        widgets = (self.band_lo, self.band_hi, self.outside, self.mode, self.preset, self.lam0, self.gdd,
                   self.tod, self.fod, self.sine_amp, self.sine_tau, self.sine_ph)
        for w in widgets:
            w.blockSignals(True)
        self.band_lo.setValue(min(s.band))
        self.band_hi.setValue(max(s.band))
        self.outside.setCurrentIndex(0 if s.outside == "pass" else 1)
        self.mode.setCurrentIndex(0 if s.mode == "mask" else 1)
        self.preset.setCurrentText(s.preset)
        p = s.phase
        for w, val in ((self.lam0, p.lam0), (self.gdd, p.gdd), (self.tod, p.tod), (self.fod, p.fod),
                       (self.sine_amp, p.sine_amp), (self.sine_tau, p.sine_tau), (self.sine_ph, p.sine_phase)):
            w.setValue(val)
        self.phase_formula.setText(p.formula)
        for w in widgets:
            w.blockSignals(False)
        self._build_params(s.preset, s.params)

    def _build_params(self, name: str, values: dict | None = None) -> None:
        while self.params_form.rowCount():
            self.params_form.removeRow(0)
        self._param_widgets = {}
        preset = PRESETS[name]
        for q in preset.params:
            val = (values or {}).get(q.key, q.default)
            if isinstance(q.default, str):
                w = QLineEdit(str(val))
                w.editingFinished.connect(self._schedule)
            else:
                w = dspin(q.lo, q.hi, float(val), q.step, q.decimals, q.suffix)
                w.valueChanged.connect(self._schedule)
            self._param_widgets[q.key] = w
            self.params_form.addRow(q.label, w)
        self.preset_help.setText(preset.help)
        self.preset_help.setVisible(bool(preset.help))
        self._schedule()

    def _mode_changed(self) -> None:
        if self.mode.currentIndex() == 1 and self.outside.currentIndex() == 0:
            self.outside.setCurrentIndex(1)  # shaping the output spectrum: block light outside the band

    # -- preview ---------------------------------------------------------------------------

    def _schedule(self, *_):
        self._timer.start()

    def _input_per_stripe(self):
        s = self.sys.reference if self.sys.reference is not None else self.sys.last
        if s is None or self.sys.pixelmap is None or self.sys.wl is None:
            return None, None
        key = (id(self.sys.wl), tuple(self.sys.pixelmap.coeffs))
        if key != self._bins_key:
            self._bins = stripe_bins(self.sys.wl, self.sys.pixelmap)
            self._bins_key = key
        return bin_per_stripe(s, self._bins), s

    def _usable(self):
        cal = self.sys.cal
        if cal is None:
            return None
        return np.asarray(cal.meta.get("measured_a", np.ones(N_PIXELS, bool))) & \
            np.asarray(cal.meta.get("measured_b", np.ones(N_PIXELS, bool)))

    def update_preview(self) -> None:
        pm = self.sys.pixelmap
        if pm is None:
            self.warn.setText("No pixel map loaded (Calibration tab).")
            return
        swl = pm.wavelength()
        inp, s_full = self._input_per_stripe()
        spec = self.spec()
        try:
            d = design(spec, swl, inp, self._usable())
        except Exception as e:
            self.warn.setText(f"Shape error: {e}")
            return
        self.design = d
        self.band_region.blockSignals(True)
        self.band_region.setRegion(spec.band)
        self.band_region.blockSignals(False)

        # spectrum
        if s_full is not None:
            self.c_ref.setData(self.sys.wl, s_full)
        b = d.band
        if d.predicted is not None:
            self.c_pred.setData(swl[::-1], d.predicted[::-1])
        else:
            self.c_pred.setData(swl[b][::-1], d.T[b][::-1])
        if d.target_out is not None:
            self.c_target.setData(swl[b][::-1], d.target_out[b][::-1])
        else:
            self.c_target.setData(swl[b][::-1], d.profile[b][::-1])

        # phase
        lit = d.lit
        self.c_phase.setData(swl[lit][::-1], d.phase[lit][::-1])
        bad = lit & (d.slope > SLOPE_WARN)
        self.c_slope.setData(swl[bad], d.phase[bad])

        # time
        if inp is not None and lit.sum() > 4:
            order = np.argsort(swl[lit])
            wl_l, i_l = swl[lit][order], np.clip(inp[lit][order], 0, None)
            t, p_in = temporal_intensity(wl_l, i_l)
            norm = p_in.max()
            pred = d.predicted[lit][order]
            _, p_out = temporal_intensity(wl_l, np.clip(pred, 0, None), d.phase[lit][order])
            self.t_in.setData(t, p_in / norm)
            self.t_pred.setData(t, p_out / norm)
            span = max(300, 4 * abs(spec.phase.gdd) / 100, 2.5 * spec.phase.sine_tau)
            self.time_plot.setXRange(-span, span)

        # levels
        if self.sys.cal is not None:
            try:
                la, lb = shape_to_levels(d.amplitude, d.phase, pm, self.sys.cal, d.weights, free=d.free)
                edges = np.arange(N_PIXELS + 1) - 0.5
                self.l_a.setData(edges, la)
                self.l_b.setData(edges, lb)
            except ValueError as e:
                d.warnings.append(str(e))

        tw = time_window_fs(swl, b)
        notes = list(d.warnings)
        if inp is None:
            notes.append("No reference/live spectrum: preview shows the transmission only.")
        if self.sys.cal is None:
            notes.append("No phase calibration loaded.")
        self.warn.setText("<br>".join(notes))
        k_txt = f" · output scale {d.k / max(inp.max(), 1):.2f} of input peak" if d.k and inp is not None else ""
        self.phase_info.setText(f"Band: {b.sum()} stripes · max |Δφ| {d.slope[lit].max() if lit.any() else 0:.2f} "
                                f"rad/stripe · time window ±{tw:.0f} fs{k_txt}")

    def _region_moved(self) -> None:
        lo, hi = self.band_region.getRegion()
        self.band_lo.setValue(lo)
        self.band_hi.setValue(hi)

    def _auto_band(self) -> None:
        inp, _ = self._input_per_stripe()
        if inp is None or self.sys.pixelmap is None:
            return
        swl = self.sys.pixelmap.wavelength()
        sel = inp > self.band_thresh.value() / 100 * inp.max()
        usable = self._usable()
        if usable is not None:
            sel &= usable
        if sel.any():
            self.band_lo.setValue(swl[sel].min())
            self.band_hi.setValue(swl[sel].max())

    # -- state ---------------------------------------------------------------------------------

    def _on_cal(self) -> None:
        for top in (self.spec_top, self.phase_top):
            top.set_pixelmap(self.sys.pixelmap)
        self._schedule()

    def _on_state(self, st: dict) -> None:
        ready = st.get("spec", False) and st.get("slm", False) and self.sys.cal is not None
        for w in self.hw_controls:
            w.setEnabled(ready)

    # -- running ---------------------------------------------------------------------------------

    def _measure_input(self) -> None:
        def fn(hw, ctx):
            hw.rig.apply_shape(np.ones(N_PIXELS), np.zeros(N_PIXELS))
            return hw.rig.spectrum(10, settle=True)

        def done(s):
            self.sys.reference = s
            self.sys.reference_changed.emit()
            log.info("Input (unshaped) measured and set as reference")
        self.sys.run("Measure input", fn, on_done=done)

    def _flat(self) -> None:
        self.sys.run("Flat shape", lambda hw, ctx: hw.rig.apply_shape(np.ones(N_PIXELS), np.zeros(N_PIXELS)),
                     on_done=lambda _: log.info("SLM: flat (amplitude 1, phase 0)"))

    def _run(self, iterations: int) -> None:
        self.update_preview()
        d, spec = self.design, self.spec()
        if d is None:
            return
        if iterations and d.target_out is None:
            log.warning("Closed loop needs a reference spectrum (Measure input first)")
            return
        avg = self.avg.value()
        self.c_conv.setData([], [])
        self._conv = []
        name = "Optimize shape" if iterations else "Apply shape"
        self.sys.run(name, lambda hw, ctx: run_shape(hw.rig, ctx, d, iterations, avg),
                     on_done=lambda res: self._done(res, spec, iterations))

    def _on_job_data(self, name: str, payload) -> None:
        if name != "shape_iteration":
            return
        self.c_meas.setData(self.sys.wl, payload["spectrum"])
        self._conv.append(payload["rms"])
        self.c_conv.setData(np.arange(len(self._conv)), self._conv)
        self.result.setText(f"Iteration {payload['iteration']}: rms {payload['rms']:.3f}")

    def _done(self, res, spec: ShapeSpec, iterations: int) -> None:
        self.last_run = res
        pm = self.sys.pixelmap
        swl = pm.wavelength()
        d = self.design
        lit = d.band
        if lit.sum() > 4:
            order = np.argsort(swl[lit])
            inp, _ = self._input_per_stripe()
            norm_in = None
            if inp is not None:
                _, p_in = temporal_intensity(swl[lit][order], np.clip(inp[lit][order], 0, None))
                norm_in = p_in.max()
            t, p = temporal_intensity(swl[lit][order], np.clip(res.per_stripe[lit][order], 0, None),
                                      d.phase[lit][order])
            self.t_meas.setData(t, p / (norm_in or p.max()))
        stamp = datetime.now().strftime("%H%M%S")
        base = session_dir() / f"shape_{stamp}"
        np.savez(base.with_suffix(".npz"), wl=self.sys.wl, spectrum=res.spectrum, open_loop=res.open_loop_spectrum,
                 per_stripe=res.per_stripe, amplitude=res.amplitude, phase=res.phase, levels_a=res.levels_a,
                 levels_b=res.levels_b, rms=np.array(res.rms), stripe_wl=swl)
        base.with_suffix(".json").write_text(json.dumps(
            {"shape": spec.to_dict(), "iterations": iterations, "rms": res.rms,
             "calibration": str(self.sys.cal_path), "pixelmap": list(pm.coeffs)}, indent=2))
        txt = f"rms {res.rms[0]:.3f}" + (f" → {res.rms[-1]:.3f} after {iterations} iterations" if iterations else "")
        leak = [x for x in res.dark_leak if np.isfinite(x)]
        if leak:
            txt += f"; dark leak {leak[0]:.3f}" + (f" → {leak[-1]:.3f}" if iterations else "")
        self.result.setText(f"{'Optimized' if iterations else 'Applied'}: {txt}. Saved {base.name}")
        log.info("%s shape '%s' (%s): %s", "Optimized" if iterations else "Applied", spec.preset, spec.mode, txt)

    # -- save / load -----------------------------------------------------------------------------

    def _save(self) -> None:
        SHAPES_DIR.mkdir(parents=True, exist_ok=True)
        path, _ = QFileDialog.getSaveFileName(self, "Save shape", str(SHAPES_DIR / "shape.json"), "Shape (*.json)")
        if path:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(self.spec().to_dict(), f, indent=2)
            log.info("Shape saved: %s", path)

    def _load(self) -> None:
        SHAPES_DIR.mkdir(parents=True, exist_ok=True)
        path, _ = QFileDialog.getOpenFileName(self, "Load shape", str(SHAPES_DIR), "Shape (*.json)")
        if path:
            with open(path, encoding="utf-8") as f:
                self.set_spec(ShapeSpec.from_dict(json.load(f)))
            log.info("Shape loaded: %s", path)
