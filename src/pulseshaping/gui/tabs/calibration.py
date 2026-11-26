"""Calibration tab: 1 checks · 2 stripe map · 3 phase calibration · 4 verify · library."""

from __future__ import annotations

import json
import logging
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QFormLayout, QGroupBox, QHBoxLayout, QLabel, QListWidget, QListWidgetItem,
                               QPushButton, QScrollArea, QTabWidget, QVBoxLayout, QWidget)

from ...routines.calibration import phase_calibration, polarizer_check, stripe_map, verify
from ...slm import CAL_DIR
from ...slm.dualmask import N_PIXELS, PixelMap, StripeCalibration
from ..system import DATA_DIR, System, session_dir
from .. import theme
from ..widgets import (PEN, TRACE_COLORS, add_legend, combo, dspin, ispin, make_plot, muted, plots_and_controls,
                       primary, side_panel, stripe_plot, warn_label)

log = logging.getLogger("pulseshaping")
HISTORY = CAL_DIR / "history"


def _plot(title, xlabel, ylabel):
    return make_plot(title, xlabel, ylabel)


class CalibrationTab(QWidget):
    def __init__(self, system: System):
        super().__init__()
        self.sys = system
        self.pending_map = None
        self.pending_phase = None
        self._map_rows: list = []
        # simulator calibrations never go into the (committed) calibration/ folder
        self.history = DATA_DIR / "sim_calibration" if system.sim else HISTORY

        # -- plots
        self.plots = QTabWidget()
        chk = QWidget()
        v = QVBoxLayout(chk)
        self.eq_plot = _plot("Equal levels A = B (expect T ≈ 1)", "Wavelength (nm)", "T")
        self.eq_plot.setYRange(0.5, 1.3)
        self.ext_plot = _plot("Extinction: A = 4095, B swept", "B level", "mean T")
        self.ext_curve = self.ext_plot.plot(pen=PEN["meas"], symbol="o", symbolSize=5, symbolBrush=theme.COLOR["meas"])
        v.addWidget(self.eq_plot)
        v.addWidget(self.ext_plot)
        self.plots.addTab(chk, "1 · Checks")

        mp = QWidget()
        v2 = QVBoxLayout(mp)
        self.map_plot = _plot("Stripe → wavelength", "Stripe", "Wavelength (nm)")
        self.map_pts = self.map_plot.plot(pen=None, symbol="o", symbolBrush=theme.COLOR["live"], name="dips")
        self.map_fit = self.map_plot.plot(pen=PEN["meas"], name="fit")
        self.map_old = self.map_plot.plot(pen=pg.mkPen(theme.COLOR["ref"], style=Qt.DashLine), name="active map")
        self.dip_plot, self.dip_top = stripe_plot("Latest block (transmission)", "T")
        self.dip_curve = self.dip_plot.plot(pen=PEN["live"])
        v2.addWidget(self.map_plot)
        v2.addWidget(self.dip_plot)
        self.plots.addTab(mp, "2 · Stripe map")

        ph = QWidget()
        v3 = QVBoxLayout(ph)
        self.img_plots, self.imgs, self.img_data = {}, {}, {}
        row = QHBoxLayout()
        cmap = pg.colormap.get("viridis")
        for m in "AB":
            p = make_plot(f"Mask {m}: T(level, λ)", "Wavelength (nm)", "Sweep index (level ↑)", legend=False)
            p.invertY(True)
            img = pg.ImageItem()
            img.setColorMap(cmap)
            p.addItem(img)
            self.img_plots[m], self.imgs[m] = p, img
            row.addWidget(p)
        v3.addLayout(row, 2)
        self.fit_plot = _plot("Fit quality and coverage", "Stripe", "fit rms (T)")
        self.fit_a = self.fit_plot.plot(pen=None, symbol="o", symbolSize=4, symbolBrush=theme.COLOR["a"], name="mask A")
        self.fit_b = self.fit_plot.plot(pen=None, symbol="o", symbolSize=4, symbolBrush=theme.COLOR["b"], name="mask B")
        v3.addWidget(self.fit_plot, 1)
        self.plots.addTab(ph, "3 · Phase")

        self.ver_plot = _plot("Verification: measured T vs target |a|²", "Stripe", "T")
        self.ver_plot.setYRange(0, 1.2)
        self._ver_n = 0
        self.plots.addTab(self.ver_plot, "4 · Verify")

        self.cov_plot, self.cov_top = stripe_plot("Calibration coverage vs current spectrum")
        self.cov_spec = self.cov_plot.plot(pen=PEN["ref"], name="spectrum")
        self.cov_region = pg.LinearRegionItem(movable=False, brush=pg.mkBrush(44, 160, 44, 40))
        self.cov_plot.addItem(self.cov_region)
        self.plots.addTab(self.cov_plot, "Coverage")

        # -- controls
        self.chk_avg = ispin(1, 50, 3, suffix="avg")
        self.chk_btn = QPushButton("Run checks")
        self.chk_res = muted("Polarizer check (equal levels) and extinction ratio.")
        self.chk_res.setWordWrap(True)
        g1 = QGroupBox("1 · Checks")
        f1 = QFormLayout(g1)
        f1.addRow("Averages", self.chk_avg)
        f1.addRow(self.chk_btn)
        f1.addRow(self.chk_res)

        self.map_block = ispin(2, 64, 8, suffix="stripes")
        self.map_avg = ispin(1, 50, 3, suffix="avg")
        self.map_btn = QPushButton("Run stripe map")
        self.map_accept = QPushButton("Accept && activate")
        self.map_accept.setEnabled(False)
        self.map_res = muted("")
        self.map_res.setWordWrap(True)
        g2 = QGroupBox("2 · Stripe map")
        f2 = QFormLayout(g2)
        f2.addRow("Block", self.map_block)
        f2.addRow("Averages", self.map_avg)
        f2.addRow(self.map_btn)
        f2.addRow(self.map_accept)
        f2.addRow(self.map_res)

        self.ph_mode = combo(["LO", "HI"])
        self.ph_thresh = dspin(0.5, 50, 5, 0.5, 1, "%")
        self.ph_thresh.setToolTip("Calibrate stripes whose light exceeds this fraction of the peak.\n"
                                  "Lower = wider coverage (wings), noisier fits there.")
        self.ph_step = dspin(0.03, 0.5, 0.12, 0.01, 2, "rad")
        self.ph_step.setToolTip("Phase step (at 633 nm) between sweep levels; smaller = more levels, slower.")
        self.ph_avg = ispin(1, 50, 3, suffix="avg")
        self.ph_btn = primary(QPushButton("Run phase calibration"))
        self.ph_accept = QPushButton("Accept && activate")
        self.ph_accept.setEnabled(False)
        self.ph_res = muted("")
        self.ph_res.setWordWrap(True)
        self.warm_note = warn_label()
        g3 = QGroupBox("3 · Phase calibration")
        f3 = QFormLayout(g3)
        f3.addRow("Voltage mode", self.ph_mode)
        f3.addRow("Threshold", self.ph_thresh)
        f3.addRow("Sweep step", self.ph_step)
        f3.addRow("Averages", self.ph_avg)
        f3.addRow(self.warm_note)
        f3.addRow(self.ph_btn)
        f3.addRow(self.ph_accept)
        f3.addRow(self.ph_res)

        self.ver_btn = QPushButton("Verify active calibration")
        self.ver_res = muted("")
        self.ver_res.setWordWrap(True)
        self.ver_res.setTextFormat(Qt.RichText)
        g4 = QGroupBox("4 · Verify")
        v4 = QVBoxLayout(g4)
        v4.addWidget(self.ver_btn)
        v4.addWidget(self.ver_res)

        self.lib = QListWidget()
        self.lib.setMinimumHeight(140)
        self.lib_activate = QPushButton("Activate")
        self.lib_default = QPushButton("Make default")
        self.lib_default.setToolTip("Copy to calibration/ so it loads at start-up.")
        self.lib_refresh = QPushButton("Refresh")
        g5 = QGroupBox("Library")
        v5 = QVBoxLayout(g5)
        v5.addWidget(self.lib)
        r5 = QHBoxLayout()
        for w in (self.lib_activate, self.lib_default, self.lib_refresh):
            r5.addWidget(w)
        v5.addLayout(r5)

        lay = QHBoxLayout(self)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.addWidget(plots_and_controls(self.plots, side_panel(g1, g2, g3, g4, g5, min_chars=38), 400))
        self.hw_buttons = [self.chk_btn, self.map_btn, self.ph_btn, self.ver_btn]

        # -- wiring
        self.chk_btn.clicked.connect(self._run_checks)
        self.map_btn.clicked.connect(self._run_map)
        self.map_accept.clicked.connect(self._accept_map)
        self.ph_btn.clicked.connect(self._run_phase)
        self.ph_accept.clicked.connect(self._accept_phase)
        self.ver_btn.clicked.connect(self._run_verify)
        self.lib_activate.clicked.connect(self._activate)
        self.lib_default.clicked.connect(self._make_default)
        self.lib_refresh.clicked.connect(self.refresh_library)
        self.lib.itemDoubleClicked.connect(lambda _: self._activate())
        self.sys.job_data.connect(self._on_data)
        self.sys.state_changed.connect(self._on_state)
        self.sys.calibration_changed.connect(self._on_cal)
        self.sys.spectrum.connect(self._on_spectrum)
        self._on_cal()
        self._on_state(self.sys.state)
        self.refresh_library()

    # -- state ------------------------------------------------------------------------------

    def _on_state(self, st: dict) -> None:
        ready = st.get("spec", False) and st.get("slm", False)
        for b in self.hw_buttons:
            b.setEnabled(ready)
        self.ph_btn.setEnabled(ready and self.sys.pixelmap is not None)
        self.ver_btn.setEnabled(ready and self.sys.cal is not None and self.sys.pixelmap is not None)
        mins = self.sys.slm_minutes()
        self.warm_note.setText(f"SLM connected {mins:.0f} min ago: calibrate only once it has been powered on "
                               f"for 30 min (stable temperature)." if mins is not None and mins < 30 else "")

    def _on_cal(self) -> None:
        pm = self.sys.pixelmap
        for top in (self.dip_top, self.cov_top):
            top.set_pixelmap(pm)
        if pm is not None:
            self.map_old.setData(np.arange(N_PIXELS), pm.wavelength())
        cal = self.sys.cal
        if cal is not None and pm is not None and "measured_a" in cal.meta:
            idx = np.where(np.asarray(cal.meta["measured_a"]) & np.asarray(cal.meta["measured_b"]))[0]
            if idx.size:
                swl = pm.wavelength()
                self.cov_region.setRegion((swl[idx.max()], swl[idx.min()]))
        self._on_state(self.sys.state)
        self.refresh_library()

    def _on_spectrum(self, wl, s) -> None:
        if self.isVisible() and self.plots.currentWidget() is self.cov_plot:
            self.cov_spec.setData(wl, s)

    # -- live data --------------------------------------------------------------------------------

    def _on_data(self, name: str, payload) -> None:
        if name == "check_equal":
            lv, wl, T = payload
            color = TRACE_COLORS[[0, 1000, 2000, 3000].index(lv) % len(TRACE_COLORS)] if lv in (0, 1000, 2000, 3000) else "k"
            ref_ok = np.isfinite(T)
            self.eq_plot.plot(wl[ref_ok], T[ref_ok], pen=pg.mkPen(color, width=1), name=f"A=B={lv}")
        elif name == "check_extinction":
            lv, t = payload
            self.ext_curve.setData(lv, t)
        elif name == "map_dip":
            c, dip, depth, wl, r = payload
            self._map_rows.append((c, dip, depth))
            pts = np.array(self._map_rows)
            self.map_pts.setData(pts[:, 0], pts[:, 1], symbolBrush=[pg.mkBrush(theme.COLOR["live"] if d > 0.2 else theme.OFF)
                                                                     for d in pts[:, 2]])
            self.dip_curve.setData(wl, r)
        elif name == "phasecal_row":
            mask, i, n, lv, wl, T = payload
            if mask not in self.img_data or self.img_data[mask].shape[0] != n:
                ref = self.sys.last if self.sys.last is not None else np.ones_like(wl)
                sel = np.where(ref > 0.03 * ref.max())[0]
                self._img_sel = slice(sel.min(), sel.max() + 1) if sel.size else slice(None)
                self._img_wl = wl[self._img_sel]
                self.img_data[mask] = np.full((n, self._img_wl.size), np.nan)
            self.img_data[mask][i] = T[self._img_sel]
            img = self.img_data[mask]  # NaN rows (not measured yet) render transparent
            self.imgs[mask].setImage(img.T, levels=(0, 1.1), autoLevels=False)
            w0, w1 = self._img_wl[0], self._img_wl[-1]
            self.imgs[mask].setRect(pg.QtCore.QRectF(w0, 0, w1 - w0, n))
        elif name == "verify":
            label, x, target, T = payload
            color = TRACE_COLORS[self._ver_n % len(TRACE_COLORS)]
            self.ver_plot.plot(x, target, pen=pg.mkPen(color, width=1.5, style=Qt.DashLine))
            self.ver_plot.plot(x, T, pen=None, symbol="o", symbolSize=3, symbolBrush=color, symbolPen=None,
                               name=label)
            self._ver_n += 1

    # -- 1 checks ---------------------------------------------------------------------------------

    def _run_checks(self) -> None:
        self.plots.setCurrentIndex(0)
        self.eq_plot.clear()
        add_legend(self.eq_plot)
        self.ext_curve.setData([], [])
        avg = self.chk_avg.value()

        def done(r):
            eq = ", ".join(f"{k}: {v:.3f}" for k, v in r["equal"].items())
            self.chk_res.setText(
                f"<b>{'✔' if r['equal_ok'] else '✘'} Equal levels</b> (mean T) {eq}<br>"
                f"<b>{'✔' if r['extinction_ok'] else '✘'} Extinction</b> T_min {r['T_min']:.3f} at B={r['level_min']} "
                f"→ {r['extinction_ratio']:.0f}:1")
            log.info("Checks: equal-level T %s; extinction %.0f:1", eq, r["extinction_ratio"])
        self.sys.run("Calibration checks", lambda hw, ctx: polarizer_check(hw.rig, ctx, avg), on_done=done)

    # -- 2 stripe map ----------------------------------------------------------------------------------

    def _run_map(self) -> None:
        self.plots.setCurrentIndex(1)
        self._map_rows = []
        self.map_pts.setData([], [])
        self.map_fit.setData([], [])
        block, avg = self.map_block.value(), self.map_avg.value()
        self.sys.run("Stripe map", lambda hw, ctx: stripe_map(hw.rig, ctx, block, avg), on_done=self._map_done)

    def _map_done(self, r) -> None:
        self.pending_map = r
        pm = r["pixelmap"]
        self.map_fit.setData(np.arange(N_PIXELS), pm.wavelength())
        self.map_pts.setData(r["centres"], r["dips"], symbolBrush=theme.COLOR["live"])
        swl = pm.wavelength()
        diff = ""
        if self.sys.pixelmap is not None:
            dd = swl - self.sys.pixelmap.wavelength()
            sel = slice(int(r["centres"].min()), int(r["centres"].max()) + 1)
            diff = f"<br>Shift vs active map: {dd[sel].mean():+.2f} nm (max {np.abs(dd[sel]).max():.2f})"
        self.map_res.setText(f"{len(r['dips'])} dips · {r['nm_per_stripe']:.3f} nm/stripe · fit rms {r['rms_nm']:.2f} nm"
                             f"<br>Stripe 0 → {swl[0]:.0f} nm, 639 → {swl[-1]:.0f} nm{diff}")
        self.map_accept.setEnabled(True)
        log.info("Stripe map: %d dips, %.3f nm/stripe, rms %.2f nm", len(r["dips"]), r["nm_per_stripe"], r["rms_nm"])

    def _accept_map(self) -> None:
        r = self.pending_map
        if r is None:
            return
        self.history.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        meta = dict(date=stamp, stripes_measured=[float(r["centres"].min()), float(r["centres"].max())],
                    rms_nm=r["rms_nm"], sim=self.sys.sim)
        path = self.history / f"pixelmap_{stamp}.json"
        r["pixelmap"].save(path, **meta)
        if not self.sys.sim:
            shutil.copy(path, CAL_DIR / "pixelmap.json")
        self.sys.set_pixelmap(r["pixelmap"], path)
        self.map_accept.setEnabled(False)
        log.info("Stripe map accepted: %s%s", path.name, "" if self.sys.sim else " (now default)")

    # -- 3 phase ---------------------------------------------------------------------------------------

    def _run_phase(self) -> None:
        self.plots.setCurrentIndex(2)
        self.img_data = {}
        for img in self.imgs.values():
            img.clear()
        mode, thr, step, avg = self.ph_mode.currentText(), self.ph_thresh.value() / 100, self.ph_step.value(), \
            self.ph_avg.value()
        self.sys.run("Phase calibration",
                     lambda hw, ctx: phase_calibration(hw.rig, ctx, mode, step, avg, thr), on_done=self._phase_done)

    def _phase_done(self, res) -> None:
        self.pending_phase = res
        stripes = np.arange(N_PIXELS)
        self.fit_a.setData(stripes[np.isfinite(res.info["A"]["rms"])], res.info["A"]["rms"][np.isfinite(res.info["A"]["rms"])])
        self.fit_b.setData(stripes[np.isfinite(res.info["B"]["rms"])], res.info["B"]["rms"][np.isfinite(res.info["B"]["rms"])])
        swl = self.sys.pixelmap.wavelength()
        lines = []
        for m in "AB":
            lit = res.info[m]["lit"]
            idx = np.where(lit)[0]
            lines.append(f"Mask {m}: {lit.sum()} stripes ({swl[idx.max()]:.0f}–{swl[idx.min()]:.0f} nm), "
                         f"fit rms median {np.nanmedian(res.info[m]['rms'][lit]):.3f}")
        t = res.temps
        lines.append(f"SLM {t[0]:.1f}/{t[1]:.1f} → {t[2]:.1f}/{t[3]:.1f} °C")
        self.ph_res.setText("<br>".join(lines))
        self.ph_accept.setEnabled(True)
        stamp = datetime.now().strftime("%H%M%S")
        np.savez(session_dir() / f"phasecal_raw_{stamp}.npz", wl=res.wl,
                 **{f"{m}_{k}": v for m in "AB" for k, v in zip(("levels", "S", "R", "Rmean"), res.raw[m])})
        log.info("Phase calibration finished: %s", "; ".join(lines[:2]))

    def _accept_phase(self) -> None:
        res = self.pending_phase
        if res is None:
            return
        self.history.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        res.cal.meta["date"] = stamp
        res.cal.meta["sim"] = self.sys.sim
        mode = res.cal.meta["mode"]
        path = self.history / f"phase_{mode}_{stamp}.npz"
        res.cal.save(path)
        if not self.sys.sim:
            shutil.copy(path, CAL_DIR / f"phase_{mode}.npz")
        self.sys.set_calibration(res.cal, path)
        self.ph_accept.setEnabled(False)
        log.info("Phase calibration accepted: %s%s", path.name, "" if self.sys.sim else " (now default)")

    # -- 4 verify ----------------------------------------------------------------------------------------

    def _run_verify(self) -> None:
        self.plots.setCurrentIndex(3)
        self.ver_plot.clear()
        add_legend(self.ver_plot)
        self._ver_n = 0

        def done(r):
            rows = "".join(f"<tr><td>{k}</td><td>{v['target']:.3f}</td><td>{v['measured']:.3f}</td>"
                           f"<td>{v['rms']:.3f}</td></tr>" for k, v in r.items())
            self.ver_res.setText("<table><tr><th align=left>test</th><th>target</th><th>meas.</th><th>rms</th></tr>"
                                 + rows + "</table>")
            log.info("Verification: %s", "; ".join(f"{k} rms {v['rms']:.3f}" for k, v in r.items()))
        self.sys.run("Verify calibration", lambda hw, ctx: verify(hw.rig, ctx), on_done=done)

    # -- library ----------------------------------------------------------------------------------------

    def refresh_library(self) -> None:
        self.lib.clear()
        files = []
        for folder in (CAL_DIR, self.history):
            if folder.exists():
                files += sorted(folder.glob("phase_*.npz"), reverse=True) + sorted(folder.glob("pixelmap*.json"),
                                                                                   reverse=True)
        active = {self.sys.cal_path, self.sys.pixelmap_path}
        for p in files:
            label = self._describe(p)
            if p in active:
                label = "● " + label
            item = QListWidgetItem(label)
            item.setData(Qt.UserRole, str(p))
            item.setToolTip(str(p))
            self.lib.addItem(item)

    def _describe(self, p: Path) -> str:
        where = "default" if p.parent == CAL_DIR else "history"
        try:
            if p.suffix == ".npz":
                meta = np.load(p, allow_pickle=True)["meta"].item()
                n = int(np.sum(meta.get("measured_a", [])))
                sim = " SIM" if meta.get("sim") else ""
                return f"phase {meta.get('mode', '?')} · {meta.get('date', '?')} · {n} stripes · {where}{sim}"
            meta = json.loads(p.read_text())
            sim = " SIM" if meta.get("sim") else ""
            return f"stripe map · {meta.get('date', p.stem)} · {where}{sim}"
        except Exception as e:  # unreadable file: still list it
            return f"{p.name} ({e})"

    def _selected(self) -> Path | None:
        item = self.lib.currentItem()
        return Path(item.data(Qt.UserRole)) if item else None

    def _activate(self) -> None:
        p = self._selected()
        if p is None:
            return
        if p.suffix == ".npz":
            self.sys.set_calibration(StripeCalibration.load(p), p)
        else:
            self.sys.set_pixelmap(PixelMap.load(p), p)
        log.info("Activated %s", p.name)

    def _make_default(self) -> None:
        p = self._selected()
        if p is None or p.parent == CAL_DIR:
            return
        if self.sys.sim or p.parent != HISTORY:
            log.warning("Only real (non-simulated) calibrations can become the default")
            return
        if p.suffix == ".npz":
            meta = np.load(p, allow_pickle=True)["meta"].item()
            dest = CAL_DIR / f"phase_{meta.get('mode', 'LO')}.npz"
        else:
            dest = CAL_DIR / "pixelmap.json"
        shutil.copy(p, dest)
        log.info("%s copied to %s (loads at start-up)", p.name, dest.name)
        self.refresh_library()
