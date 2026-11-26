"""Spectrum tab: live view, background/reference, statistics, frozen traces, saving."""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QFormLayout, QGridLayout, QGroupBox, QHBoxLayout, QLabel,
                               QListWidget, QListWidgetItem, QPushButton, QVBoxLayout, QWidget)

from ...analysis import C_NM_FS, spectrum_stats
from ..system import System, session_dir
from .. import theme
from ..widgets import (PEN, TRACE_COLORS, add_legend, combo, dspin, ispin, muted, plots_and_controls,
                       primary, side_panel, stripe_plot)

log = logging.getLogger("pulseshaping")

SAT_COUNTS = 60000  # dark-subtracted counts close to the 16-bit ceiling


class SpectrumTab(QWidget):
    def __init__(self, system: System):
        super().__init__()
        self.sys = system
        self.traces: list[dict] = []
        self._t_last = time.monotonic()
        self._rate = 0.0
        self._stats_due = 0.0

        # -- plot
        self.plot, self.top = stripe_plot()
        add_legend(self.plot)
        self.curve = self.plot.plot(pen=PEN["live"], name="live")
        self.curve.setClipToView(True)
        self.curve.setDownsampling(auto=True, method="peak")
        self.ref_curve = self.plot.plot(pen=PEN["ref"], name="reference")
        self.sat_text = pg.TextItem("", color=theme.ERROR, anchor=(0, 0))
        self.plot.addItem(self.sat_text, ignoreBounds=True)
        self.fwhm_region = pg.LinearRegionItem(movable=False, brush=pg.mkBrush(*theme.COLOR["region"]),
                                               pen=pg.mkPen(None))
        self.plot.addItem(self.fwhm_region)

        # -- acquisition
        self.live_btn = QPushButton("Pause live")
        self.live_btn.setCheckable(True)
        self.exposure = dspin(0.01, 2000, 1.5, 0.1, 2, "ms")
        self.avg = ispin(1, 100, 1)
        self.auto_btn = QPushButton("Auto exposure")
        acq = QGroupBox("Acquisition")
        f = QFormLayout(acq)
        f.addRow(self.live_btn)
        f.addRow("Exposure", self.exposure)
        f.addRow("Averages", self.avg)
        f.addRow(self.auto_btn)

        # -- background / reference
        self.dark_btn = QPushButton("Capture background")
        self.dark_btn.setToolTip("Block the beam first. Subtracted from all spectra (on top of the CCD dark level).")
        self.dark_clear = QPushButton("Clear")
        self.ref_btn = primary(QPushButton("Capture reference"))
        self.ref_btn.setToolTip("The unshaped spectrum; used for transmission view and shaping previews.")
        self.show_ref = QCheckBox("Show reference")
        self.show_ref.setChecked(True)
        bg = QGroupBox("Background / reference")
        g = QGridLayout(bg)
        g.addWidget(self.dark_btn, 0, 0)
        g.addWidget(self.dark_clear, 0, 1)
        g.addWidget(self.ref_btn, 1, 0)
        g.addWidget(self.show_ref, 1, 1)
        self.bg_label = muted("No background · no reference")
        g.addWidget(self.bg_label, 2, 0, 1, 2)

        # -- display
        self.view = combo(["Counts", "Transmission (÷ reference)", "Log counts"])
        self.xaxis = combo(["Wavelength (nm)", "Frequency (THz)"])
        self.show_fwhm = QCheckBox("Shade FWHM")
        self.show_fwhm.setChecked(True)
        disp = QGroupBox("Display")
        f2 = QFormLayout(disp)
        f2.addRow("View", self.view)
        f2.addRow("X axis", self.xaxis)
        f2.addRow(self.show_fwhm)

        # -- stats
        self.stats = QLabel("–")
        self.stats.setTextFormat(Qt.RichText)
        self.stats.setTextInteractionFlags(Qt.TextSelectableByMouse)
        st = QGroupBox("Spectrum")
        QVBoxLayout(st).addWidget(self.stats)

        # -- traces / save
        self.freeze_btn = QPushButton("Freeze trace")
        self.clear_btn = QPushButton("Clear traces")
        self.trace_list = QListWidget()
        self.trace_list.setMaximumHeight(110)
        self.save_btn = QPushButton("Save spectrum")
        tr = QGroupBox("Traces")
        g2 = QGridLayout(tr)
        g2.addWidget(self.freeze_btn, 0, 0)
        g2.addWidget(self.clear_btn, 0, 1)
        g2.addWidget(self.trace_list, 1, 0, 1, 2)
        g2.addWidget(self.save_btn, 2, 0, 1, 2)

        lay = QHBoxLayout(self)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.addWidget(plots_and_controls(self.plot, side_panel(acq, bg, disp, st, tr), 360))

        # -- wiring
        self.live_btn.toggled.connect(self._toggle_live)
        self.exposure.valueChanged.connect(self.sys.set_exposure)
        self.avg.valueChanged.connect(self.sys.set_live_avg)
        self.auto_btn.clicked.connect(self._auto_exposure)
        self.dark_btn.clicked.connect(lambda: self.sys.capture("background"))
        self.dark_clear.clicked.connect(self._clear_dark)
        self.ref_btn.clicked.connect(lambda: self.sys.capture("reference"))
        for w in (self.show_ref, self.show_fwhm):
            w.toggled.connect(self._redraw_static)
        self.view.currentIndexChanged.connect(self._view_changed)
        self.xaxis.currentIndexChanged.connect(self._view_changed)
        self.freeze_btn.clicked.connect(self._freeze)
        self.clear_btn.clicked.connect(self._clear_traces)
        self.trace_list.itemChanged.connect(lambda _: self._redraw_static())
        self.save_btn.clicked.connect(self._save)
        self.sys.spectrum.connect(self._on_spectrum)
        self.sys.reference_changed.connect(self._ref_changed)
        self.sys.calibration_changed.connect(lambda: self.top.set_pixelmap(self.sys.pixelmap))
        self.sys.state_changed.connect(self._on_state)
        self.top.set_pixelmap(self.sys.pixelmap)
        self._view_changed()

    # -- helpers -------------------------------------------------------------------------

    def _x(self, wl):
        return C_NM_FS / wl * 1e3 if self.xaxis.currentIndex() == 1 else wl  # THz

    def _y(self, s):
        mode = self.view.currentIndex()
        if mode == 1:
            ref = self.sys.reference
            if ref is None:
                return np.zeros_like(s)
            mask = ref > 0.02 * ref.max()
            return np.where(mask, s / np.where(mask, ref, 1), np.nan)
        return s

    def _view_changed(self) -> None:
        mode = self.view.currentIndex()
        self.plot.setLogMode(y=(mode == 2))
        self.plot.setLabel("left", "Transmission" if mode == 1 else "Counts")
        thz = self.xaxis.currentIndex() == 1
        self.plot.setLabel("bottom", "Frequency" if thz else "Wavelength", units="THz" if thz else "nm")
        self.plot.showAxis("top", not thz)
        if mode == 1:
            self.plot.setYRange(0, 1.2)
            self.plot.enableAutoRange(y=False)
        else:
            self.plot.enableAutoRange(y=True)
        self._redraw_static()
        if self.sys.last is not None:
            self._on_spectrum(self.sys.wl, self.sys.last)
        self.plot.enableAutoRange(x=True)

    def _redraw_static(self) -> None:
        ref = self.sys.reference
        if ref is not None and self.show_ref.isChecked() and self.view.currentIndex() != 1:
            self.ref_curve.setData(self._x(self.sys.wl), np.clip(ref, 1, None) if self.view.currentIndex() == 2 else ref)
        else:
            self.ref_curve.setData([], [])
        for i, tr in enumerate(self.traces):
            item = self.trace_list.item(i)
            visible = item.checkState() == Qt.Checked
            y = self._y(tr["counts"])
            if self.view.currentIndex() == 2:
                y = np.clip(y, 1, None)
            tr["curve"].setData(self._x(tr["wl"]), y) if visible else tr["curve"].setData([], [])
        self.fwhm_region.setVisible(self.show_fwhm.isChecked() and self.xaxis.currentIndex() == 0)

    # -- live --------------------------------------------------------------------------------

    def _on_spectrum(self, wl, s) -> None:
        now = time.monotonic()
        dt = now - self._t_last
        self._t_last = now
        if 0 < dt < 5:
            self._rate = 0.8 * self._rate + 0.2 / dt if self._rate else 1 / dt
        y = self._y(s)
        if self.view.currentIndex() == 2:
            y = np.clip(y, 1, None)
        self.curve.setData(self._x(wl), y)
        sat = s.max() > SAT_COUNTS
        self.sat_text.setText("SATURATED – reduce exposure" if sat else "")
        if sat:
            vr = self.plot.getViewBox().viewRange()
            self.sat_text.setPos(vr[0][0], vr[1][1] if self.view.currentIndex() != 2 else 10 ** vr[1][1])
        if now >= self._stats_due:  # stats at ~2 Hz
            self._stats_due = now + 0.5
            self._update_stats(wl, s)

    def _update_stats(self, wl, s) -> None:
        if s.max() <= 0:
            self.stats.setText("No signal")
            return
        st = spectrum_stats(wl, s)
        a, b, w = st["fwhm"]
        self.fwhm_region.setRegion((a, b))
        rows = [
            ("Peak", f"{st['peak']:.0f} counts @ {st['peak_wl']:.1f} nm"),
            ("Centroid", f"{st['centroid']:.1f} nm"),
            ("FWHM", f"{w:.1f} nm  ({a:.0f}–{b:.0f})"),
            ("1/e²", f"{st['e2'][2]:.1f} nm  ({st['e2'][0]:.0f}–{st['e2'][1]:.0f})"),
            ("FWTM", f"{st['fwtm'][2]:.1f} nm  ({st['fwtm'][0]:.0f}–{st['fwtm'][1]:.0f})"),
            ("TL duration", f"{st['tl_fs']:.1f} fs FWHM"),
            ("Rate", f"{self._rate:.1f} Hz"),
        ]
        self.stats.setText("<table>" + "".join(
            f"<tr><td style='padding-right:8px'>{k}</td><td>{v}</td></tr>" for k, v in rows) + "</table>")

    def _on_state(self, st: dict) -> None:
        self.live_btn.blockSignals(True)
        self.live_btn.setChecked(not st.get("live", True))
        self.live_btn.setText("Resume live" if not st.get("live", True) else "Pause live")
        self.live_btn.blockSignals(False)
        info = st.get("spec_info")
        if info and abs(info["exposure_ms"] - self.exposure.value()) > 1e-6:
            self.exposure.blockSignals(True)
            self.exposure.setValue(info["exposure_ms"])
            self.exposure.blockSignals(False)
        for w in (self.auto_btn, self.dark_btn, self.ref_btn, self.save_btn, self.freeze_btn):
            w.setEnabled(st.get("spec", False))

    def _toggle_live(self, paused: bool) -> None:
        self.sys.set_live(not paused)

    def _auto_exposure(self) -> None:
        target = 0.6 * SAT_COUNTS

        def fn(hw, ctx):
            spec = hw.rig.spec
            for i in range(8):
                s = hw.rig.spectrum(1)
                peak = max(s.max(), 1.0)
                ctx.progress(i / 8, f"{spec.exposure_ms:.2f} ms -> peak {peak:.0f}")
                if 0.45 * SAT_COUNTS < peak < 0.75 * SAT_COUNTS:
                    break
                factor = 0.3 if peak > SAT_COUNTS else min(target / peak, 20)
                spec.exposure_ms = float(np.clip(spec.exposure_ms * factor, 0.01, 2000))
            return spec.exposure_ms

        self.sys.run("Auto exposure", fn, on_done=lambda ms: log.info("Auto exposure: %.2f ms", ms))

    def _clear_dark(self) -> None:
        self.sys.clear_dark()
        self._ref_changed()

    def _ref_changed(self) -> None:
        parts = ["Background subtracted" if self.sys.dark is not None else "No background",
                 "reference set" if self.sys.reference is not None else "no reference"]
        self.bg_label.setText(" · ".join(parts))
        self._redraw_static()

    # -- traces / save ---------------------------------------------------------------------

    def _freeze(self) -> None:
        if self.sys.last is None:
            return
        color = TRACE_COLORS[len(self.traces) % len(TRACE_COLORS)]
        name = datetime.now().strftime("%H:%M:%S")
        curve = self.plot.plot(pen=pg.mkPen(color, width=1), name=f"trace {name}")
        self.traces.append({"wl": self.sys.wl.copy(), "counts": self.sys.last.copy(), "curve": curve, "name": name})
        item = QListWidgetItem(f"■ {name}")
        item.setForeground(pg.mkColor(color))
        item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
        item.setCheckState(Qt.Checked)
        self.trace_list.addItem(item)
        self._redraw_static()

    def _clear_traces(self) -> None:
        for tr in self.traces:
            self.plot.removeItem(tr["curve"])
        self.traces.clear()
        self.trace_list.clear()

    def _save(self) -> None:
        if self.sys.last is None:
            return
        stamp = datetime.now().strftime("%H%M%S")
        base = session_dir() / f"spectrum_{stamp}"
        meta = {"time": datetime.now().isoformat(timespec="seconds"),
                "exposure_ms": self.exposure.value(), "averages": self.avg.value(),
                "background_subtracted": self.sys.dark is not None, "sim": self.sys.sim}
        np.savez(base.with_suffix(".npz"), wl=self.sys.wl, counts=self.sys.last,
                 reference=self.sys.reference if self.sys.reference is not None else np.array([]),
                 meta=json.dumps(meta))
        cols = [self.sys.wl, self.sys.last]
        header = "wavelength_nm,counts"
        if self.sys.reference is not None:
            cols.append(self.sys.reference)
            header += ",reference"
        np.savetxt(base.with_suffix(".csv"), np.column_stack(cols), delimiter=",", header=header,
                   comments="# " + json.dumps(meta) + "\n", fmt="%.4f")
        log.info("Saved %s (.npz, .csv)", base)
