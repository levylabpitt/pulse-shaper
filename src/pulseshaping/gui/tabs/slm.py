"""SLM tab: manual control and alignment (whole mask, single stripe, moving block, modes)."""

from __future__ import annotations

import logging

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QFormLayout, QGridLayout, QGroupBox, QHBoxLayout, QLabel, QPushButton,
                               QSlider, QSplitter, QVBoxLayout, QWidget)

from ...slm.dualmask import MAX_LEVEL, N_PIXELS, masks_to_field
from ..system import System
from .. import theme
from ..widgets import PEN, combo, ispin, make_plot, muted, note_item, plots_and_controls, side_panel, stripe_plot

log = logging.getLogger("pulseshaping")


class SLMTab(QWidget):
    def __init__(self, system: System):
        super().__init__()
        self.sys = system
        stripes = np.arange(N_PIXELS)
        self._x = stripes

        # -- plots
        self.levels_plot = make_plot("Drive levels", "Stripe", "Level")
        self.levels_plot.setYRange(0, MAX_LEVEL * 1.05)
        self.curve_a = self.levels_plot.plot(pen=PEN["a"], name="mask A", stepMode="center")
        self.curve_b = self.levels_plot.plot(pen=PEN["b"], name="mask B", stepMode="center")
        self.lit_region = pg.LinearRegionItem(movable=False, brush=pg.mkBrush(*theme.COLOR["region"]), pen=pg.mkPen(None))
        self.levels_plot.addItem(self.lit_region)

        self.pred_plot = make_plot("Predicted from calibration", "Stripe")
        self.pred_plot.setXLink(self.levels_plot)
        self.curve_T = self.pred_plot.plot(pen=PEN["pred"], name="|E|² (transmission)")
        self.curve_ph = self.pred_plot.plot(pen=PEN["phase"], name="phase / 2π (wrapped)")
        self.pred_note = note_item()
        self.pred_plot.addItem(self.pred_note, ignoreBounds=True)

        self.live_plot, self.live_top = stripe_plot("Live spectrum")
        self.live_curve = self.live_plot.plot(pen=PEN["live"])
        self.live_curve.setClipToView(True)
        self.live_curve.setDownsampling(auto=True, method="peak")
        self.ref_curve = self.live_plot.plot(pen=PEN["ref"])

        split = QSplitter(Qt.Vertical)
        for w in (self.levels_plot, self.pred_plot, self.live_plot):
            split.addWidget(w)
        split.setSizes([300, 220, 300])

        # -- controls
        self.mode_a = combo(["LO (0–4.5 V)", "HI (0–8 V)"])
        self.mode_b = combo(["LO (0–4.5 V)", "HI (0–8 V)"])
        self.mode_btn = QPushButton("Apply modes")
        modes = QGroupBox("Voltage mode")
        f = QFormLayout(modes)
        f.addRow("Mask A", self.mode_a)
        f.addRow("Mask B", self.mode_b)
        f.addRow(self.mode_btn)

        self.whole_mask = combo(["A", "B", "A and B"])
        self.whole_level = ispin(0, MAX_LEVEL, 4095, 50)
        self.whole_slider = QSlider(Qt.Horizontal)
        self.whole_slider.setRange(0, MAX_LEVEL)
        self.whole_slider.setValue(4095)
        self.whole_btn = QPushButton("Set")
        whole = QGroupBox("Whole mask")
        g = QGridLayout(whole)
        g.addWidget(QLabel("Mask"), 0, 0)
        g.addWidget(self.whole_mask, 0, 1)
        g.addWidget(QLabel("Level"), 1, 0)
        g.addWidget(self.whole_level, 1, 1)
        g.addWidget(self.whole_slider, 2, 0, 1, 2)
        g.addWidget(self.whole_btn, 3, 0, 1, 2)

        self.stripe_mask = combo(["A", "B"])
        self.stripe_idx = ispin(0, N_PIXELS - 1, 320)
        self.stripe_level = ispin(0, MAX_LEVEL, 0, 50)
        self.stripe_btn = QPushButton("Set stripe")
        stripe = QGroupBox("Single stripe")
        f2 = QFormLayout(stripe)
        f2.addRow("Mask", self.stripe_mask)
        f2.addRow("Stripe", self.stripe_idx)
        f2.addRow("Level", self.stripe_level)
        f2.addRow(self.stripe_btn)

        self.block_mask = combo(["B", "A"])
        self.block_start = ispin(0, N_PIXELS - 1, 250)
        self.block_width = ispin(1, N_PIXELS, 8)
        self.block_level = ispin(0, MAX_LEVEL, 960, 10)
        self.block_bg = ispin(0, MAX_LEVEL, 4095, 50)
        self.block_btn = QPushButton("Apply block")
        self.block_prev = QPushButton("◀")
        self.block_next = QPushButton("▶")
        block = QGroupBox("Moving block (alignment)")
        block.setToolTip("Both masks at the background level, the block stripes of one mask at the block level.\n"
                         "With parallel polarizers a block at ~π retardance shows up as a dip in the spectrum.")
        f3 = QFormLayout(block)
        f3.addRow("Mask", self.block_mask)
        f3.addRow("Start stripe", self.block_start)
        f3.addRow("Width", self.block_width)
        f3.addRow("Block level", self.block_level)
        f3.addRow("Background level", self.block_bg)
        row = QHBoxLayout()
        row.addWidget(self.block_prev)
        row.addWidget(self.block_btn, 1)
        row.addWidget(self.block_next)
        f3.addRow(row)

        self.transparent_btn = QPushButton("Transparent (both 4095)")
        self.zero_btn = QPushButton("All 0")
        self.init_btn = QPushButton("Init SLM")
        self.init_btn.setToolTip("Clears stored patterns, all stripes 0, both masks LO.")
        quick = QGroupBox("Quick")
        v = QVBoxLayout(quick)
        for w in (self.transparent_btn, self.zero_btn, self.init_btn):
            v.addWidget(w)

        self.readout = muted("")

        self.controls = [modes, whole, stripe, block, quick]
        lay = QHBoxLayout(self)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.addWidget(plots_and_controls(split, side_panel(modes, whole, stripe, block, quick, self.readout), 360))

        # -- wiring
        self.whole_slider.valueChanged.connect(self.whole_level.setValue)
        self.whole_level.valueChanged.connect(self.whole_slider.setValue)
        self.whole_slider.sliderReleased.connect(self._set_whole)
        self.whole_btn.clicked.connect(self._set_whole)
        self.stripe_btn.clicked.connect(self._set_stripe)
        self.block_btn.clicked.connect(self._apply_block)
        self.block_prev.clicked.connect(lambda: self._move_block(-1))
        self.block_next.clicked.connect(lambda: self._move_block(+1))
        self.mode_btn.clicked.connect(self._apply_modes)
        self.transparent_btn.clicked.connect(lambda: self._set_both(4095, 4095, "transparent"))
        self.zero_btn.clicked.connect(lambda: self._set_both(0, 0, "all 0"))
        self.init_btn.clicked.connect(self._init)
        self.sys.state_changed.connect(self._on_state)
        self.sys.spectrum.connect(self._on_spectrum)
        self.sys.calibration_changed.connect(self._on_cal)
        self.sys.reference_changed.connect(self._on_ref)
        self._on_cal()
        self._on_state(self.sys.state)

    # -- state -------------------------------------------------------------------------

    def _levels(self):
        st = self.sys.state
        return (np.asarray(st.get("levels_a", np.zeros(N_PIXELS)), float),
                np.asarray(st.get("levels_b", np.zeros(N_PIXELS)), float))

    def _on_state(self, st: dict) -> None:
        on = st.get("slm", False)
        for w in self.controls:
            w.setEnabled(on)
        la, lb = self._levels()
        edges = np.arange(N_PIXELS + 1) - 0.5
        self.curve_a.setData(edges, la)
        self.curve_b.setData(edges, lb)
        high = st.get("high", {"A": False, "B": False})
        for m, c in (("A", self.mode_a), ("B", self.mode_b)):
            c.blockSignals(True)
            c.setCurrentIndex(1 if high.get(m) else 0)
            c.blockSignals(False)
        self.readout.setText(
            f"A: {la.min():.0f}–{la.max():.0f} (mean {la.mean():.0f}) · {'HI' if high.get('A') else 'LO'}<br>"
            f"B: {lb.min():.0f}–{lb.max():.0f} (mean {lb.mean():.0f}) · {'HI' if high.get('B') else 'LO'}")
        self._predict(la, lb, high)

    def _predict(self, la, lb, high) -> None:
        cal = self.sys.cal
        if cal is None:
            self.curve_T.setData([], [])
            self.curve_ph.setData([], [])
            self.pred_note.setText("No calibration loaded")
            return
        cal_high = cal.meta.get("mode", "LO") == "HI"
        pa, pb = cal.phase_of(la, lb)
        e = masks_to_field(pa, pb)
        self.curve_T.setData(self._x, np.abs(e) ** 2)
        self.curve_ph.setData(self._x, np.mod(np.angle(e), 2 * np.pi) / (2 * np.pi))
        mismatch = [m for m in "AB" if high.get(m) != cal_high]
        self.pred_note.setText(f"Mask {'/'.join(mismatch)} not in the calibrated "
                               f"{'HI' if cal_high else 'LO'} mode: prediction invalid" if mismatch else "")
        self.pred_note.setPos(0, 1.1)

    def _on_cal(self) -> None:
        self.live_top.set_pixelmap(self.sys.pixelmap)
        cal = self.sys.cal
        if cal is not None and "measured_a" in cal.meta:
            idx = np.where(cal.meta["measured_a"])[0]
            if idx.size:
                self.lit_region.setRegion((idx.min() - 0.5, idx.max() + 0.5))
        self._on_state(self.sys.state)

    def _on_ref(self) -> None:
        ref = self.sys.reference
        self.ref_curve.setData(self.sys.wl, ref) if ref is not None else self.ref_curve.setData([], [])

    def _on_spectrum(self, wl, s) -> None:
        if self.isVisible():
            self.live_curve.setData(wl, s)

    # -- actions -------------------------------------------------------------------------

    def _send(self, name: str, a, b) -> None:
        a = np.clip(np.rint(a), 0, MAX_LEVEL)
        b = np.clip(np.rint(b), 0, MAX_LEVEL)
        self.sys.run(f"SLM: {name}", lambda hw, ctx: hw.rig.set_levels(a, b), quiet=True)

    def _set_whole(self) -> None:
        la, lb = self._levels()
        v = self.whole_level.value()
        m = self.whole_mask.currentText()
        if "A" in m:
            la = np.full(N_PIXELS, v)
        if "B" in m:
            lb = np.full(N_PIXELS, v)
        self._send(f"mask {m} = {v}", la, lb)

    def _set_both(self, a: int, b: int, name: str) -> None:
        self._send(name, np.full(N_PIXELS, a), np.full(N_PIXELS, b))

    def _set_stripe(self) -> None:
        la, lb = self._levels()
        j, v = self.stripe_idx.value(), self.stripe_level.value()
        (la if self.stripe_mask.currentText() == "A" else lb)[j] = v
        self._send(f"stripe {self.stripe_mask.currentText()}{j} = {v}", la, lb)

    def _apply_block(self) -> None:
        bg = self.block_bg.value()
        la, lb = np.full(N_PIXELS, bg), np.full(N_PIXELS, bg)
        s, w = self.block_start.value(), self.block_width.value()
        (la if self.block_mask.currentText() == "A" else lb)[s:s + w] = self.block_level.value()
        self._send(f"block {self.block_mask.currentText()} {s}-{s + w - 1}", la, lb)

    def _move_block(self, direction: int) -> None:
        s = self.block_start.value() + direction * self.block_width.value()
        self.block_start.setValue(int(np.clip(s, 0, N_PIXELS - self.block_width.value())))
        self._apply_block()

    def _apply_modes(self) -> None:
        ha, hb = self.mode_a.currentIndex() == 1, self.mode_b.currentIndex() == 1

        def fn(hw, ctx):
            hw.rig.set_mode("A", ha)
            hw.rig.set_mode("B", hb)
        self.sys.run("SLM: voltage modes", fn, on_done=lambda _: log.info("SLM modes A=%s B=%s",
                                                                          "HI" if ha else "LO", "HI" if hb else "LO"))

    def _init(self) -> None:
        self.sys.run("SLM: init", lambda hw, ctx: hw.rig.init_slm(), on_done=lambda _: log.info("SLM initialised"))
