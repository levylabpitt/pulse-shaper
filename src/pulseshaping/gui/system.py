"""Shared state + the hardware thread.

All instrument access happens on one worker thread (:class:`HardwareThread`): jobs are
queued and run one at a time; while idle it acquires live spectra and polls the SLM.
The GUI talks only to :class:`System` (main thread), which mirrors the instrument state
and re-emits everything as Qt signals.
"""

from __future__ import annotations

import itertools
import logging
import queue
import time
import traceback
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, QThread, QTimer, Signal

from ..rig import Cancelled, Context, Rig
from ..slm import CAL_DIR, PixelMap, StripeCalibration

log = logging.getLogger("pulseshaping")

PROJECT_DIR = Path(__file__).resolve().parents[3]
DISPLAY_HZ = 20  # max rate at which live spectra are pushed to the plots
DATA_DIR = PROJECT_DIR / "data"


SIM_SESSION = False  # set by System(sim=True): simulated sessions save to data/<date>_sim


def session_dir() -> Path:
    d = DATA_DIR / (datetime.now().strftime("%Y%m%d") + ("_sim" if SIM_SESSION else ""))
    d.mkdir(parents=True, exist_ok=True)
    return d


class Job:
    _ids = itertools.count(1)

    def __init__(self, name: str, fn: Callable, on_done=None, on_error=None, quiet=False):
        self.id = next(self._ids)
        self.name, self.fn = name, fn
        self.on_done, self.on_error = on_done, on_error
        self.quiet = quiet  # internal/fast jobs: no busy indicator


class HardwareThread(QThread):
    spectrum = Signal(object, object, float)  # wl, counts, timestamp
    job_started = Signal(int, str, bool)  # id, name, quiet
    job_progress = Signal(str, float, str)  # name, fraction, message
    job_data = Signal(str, object)  # name, payload
    job_finished = Signal(int, object, str)  # id, result, error ("" if ok)
    state = Signal(dict)

    def __init__(self, sim: bool):
        super().__init__()
        self.sim = sim
        self.world = None
        self.rig = Rig()
        self._q: queue.Queue[Job] = queue.Queue()
        self._stop = False
        self._cancel = False
        self.live = True
        self.live_avg = 1
        self._last_poll = 0.0
        self._temps = (float("nan"), float("nan"))
        self._error = {"spec": "", "slm": ""}

    # called from the GUI thread
    def submit(self, job: Job) -> None:
        self._q.put(job)

    def cancel(self) -> None:
        self._cancel = True

    def stop(self) -> None:
        self._stop = True

    # -- thread body ---------------------------------------------------------------

    def run(self) -> None:
        while not self._stop:
            live = self.live and self.rig.spec is not None
            try:
                job = self._q.get(timeout=0.0 if live else 0.05)
            except queue.Empty:
                job = None
            if job is not None:
                self._run_job(job)
                continue
            if live:
                try:
                    s = self.rig.spectrum(self.live_avg)
                    self.spectrum.emit(self.rig.wavelength, s, time.time())
                except Exception as e:  # keep the loop alive; report once
                    self._fail("spec", e)
                    time.sleep(0.5)
            self._poll()

    def _run_job(self, job: Job) -> None:
        self._cancel = False
        self.job_started.emit(job.id, job.name, job.quiet)
        ctx = Context(on_progress=lambda f, m: self.job_progress.emit(job.name, f, m),
                      on_data=lambda n, p: self.job_data.emit(n, p),
                      is_cancelled=lambda: self._cancel or self._stop)
        try:
            result = job.fn(self, ctx)
            err = ""
        except Cancelled:
            result, err = None, "cancelled"
        except Exception as e:
            result, err = None, f"{type(e).__name__}: {e}"
            log.debug(traceback.format_exc())
        self.job_finished.emit(job.id, result, err)
        self.emit_state()

    def _poll(self) -> None:
        if self.rig.slm is None or time.monotonic() - self._last_poll < 5:
            return
        self._last_poll = time.monotonic()
        try:
            self._temps = (self.rig.slm.temperature("A"), self.rig.slm.temperature("B"))
            self.emit_state()
        except Exception as e:
            self._fail("slm", e)

    def _fail(self, which: str, e: Exception) -> None:
        msg = f"{type(e).__name__}: {e}"
        if self._error[which] != msg:
            self._error[which] = msg
            log.error("%s: %s", "Spectrometer" if which == "spec" else "SLM", msg)
            self.emit_state()

    def emit_state(self) -> None:
        r = self.rig
        st = {
            "sim": self.sim,
            "spec": r.spec is not None,
            "slm": r.slm is not None,
            "spec_error": self._error["spec"],
            "slm_error": self._error["slm"],
            "levels_a": r.levels_a.copy(),
            "levels_b": r.levels_b.copy(),
            "high": dict(r.high),
            "temps": self._temps,
            "live": self.live,
        }
        if r.spec is not None:
            wl = r.wavelength
            st.update(spec_info=dict(serial=getattr(r.spec, "serial", None), wl_min=float(wl.min()),
                                     wl_max=float(wl.max()), exposure_ms=r.spec.exposure_ms))
        if r.slm is not None:
            st.update(slm_info=dict(guid=r.slm.guid))
        self.state.emit(st)

    # -- connection jobs (run on this thread) ---------------------------------------

    def _world(self):
        if self.world is None:
            from ..sim import SimWorld
            self.world = SimWorld()
        return self.world

    def connect_spec(self, exposure_ms: float) -> dict:
        try:
            return self._connect_spec(exposure_ms)
        except Exception as e:
            self._error["spec"] = f"{type(e).__name__}: {e}"
            raise

    def _connect_spec(self, exposure_ms: float) -> dict:
        if self.sim:
            from ..sim import SimSpectrometer
            spec = SimSpectrometer(self._world(), exposure_ms=exposure_ms)
        else:
            from ..spectrometer import ASEQSpectrometer
            spec = ASEQSpectrometer(exposure_ms=exposure_ms)
            raw = spec._read_calibration_from_flash().decode("utf-8", "ignore").splitlines()
            spec.serial = raw[0].strip() if raw else None
        self.rig.spec = spec
        self.rig._bins_key = None
        self._error["spec"] = ""
        return {"serial": getattr(spec, "serial", None)}

    def disconnect_spec(self) -> None:
        if self.rig.spec is not None:
            try:
                self.rig.spec.close()
            finally:
                self.rig.spec = None

    def connect_slm(self, initialize: bool) -> dict:
        try:
            return self._connect_slm(initialize)
        except Exception as e:
            self._error["slm"] = f"{type(e).__name__}: {e}"
            raise

    def _connect_slm(self, initialize: bool) -> dict:
        if self.sim:
            from ..sim import SimSLM
            slm = SimSLM(self._world(), initialize=initialize)
        else:
            from ..slm import JenoptikSLM
            slm = JenoptikSLM(initialize=initialize)
        self.rig.slm = slm
        if initialize:
            self.rig.levels_a[:] = 0
            self.rig.levels_b[:] = 0
            self.rig.high = {"A": False, "B": False}
        else:  # unknown pattern on the device; mirror what we can read
            self.rig.high = {m: slm.is_high_voltage(m) for m in "AB"}
        self._error["slm"] = ""
        self._last_poll = 0
        info = dict(slm.version())
        info["guid"] = slm.guid
        return info

    def disconnect_slm(self) -> None:
        if self.rig.slm is not None:
            try:
                self.rig.slm.close()
            finally:
                self.rig.slm = None


class System(QObject):
    """Main-thread facade: state mirror, calibration, reference/dark, job submission."""

    spectrum = Signal(object, object)  # wl, counts
    state_changed = Signal(dict)
    calibration_changed = Signal()
    reference_changed = Signal()
    busy = Signal(str, bool)  # job name, running
    progress = Signal(str, float, str)
    job_data = Signal(str, object)

    def __init__(self, sim: bool = False):
        super().__init__()
        global SIM_SESSION
        SIM_SESSION = sim
        self.sim = sim
        self.hw = HardwareThread(sim)
        self.state: dict = {"spec": False, "slm": False, "sim": sim}
        self.wl: np.ndarray | None = None
        self.last: np.ndarray | None = None
        self.last_time = 0.0
        self.reference: np.ndarray | None = None
        self.dark: np.ndarray | None = None
        self.pixelmap: PixelMap | None = None
        self.cal: StripeCalibration | None = None
        self.cal_path: Path | None = None
        self.pixelmap_path: Path | None = None
        self._callbacks: dict[int, Job] = {}
        self._running: set[int] = set()
        self.slm_since: datetime | None = None

        self.hw.spectrum.connect(self._on_spectrum)
        self._fresh = False
        self._display = QTimer(self)
        self._display.timeout.connect(self._emit_latest)
        self._display.start(int(1000 / DISPLAY_HZ))
        self.hw.state.connect(self._on_state)
        self.hw.job_started.connect(self._on_started)
        self.hw.job_finished.connect(self._on_finished)
        self.hw.job_progress.connect(self.progress)
        self.hw.job_data.connect(self.job_data)
        self.hw.start()
        self.load_default_calibration()

    # -- jobs --------------------------------------------------------------------------

    def run(self, name: str, fn: Callable, on_done=None, on_error=None, quiet=False) -> int:
        """Queue ``fn(hw, ctx)`` on the hardware thread; callbacks run on the GUI thread."""
        job = Job(name, fn, on_done, on_error, quiet)
        self._callbacks[job.id] = job
        self.hw.submit(job)
        return job.id

    def cancel(self) -> None:
        self.hw.cancel()

    def _on_started(self, jid: int, name: str, quiet: bool) -> None:
        if not quiet:
            self._running.add(jid)
            self.busy.emit(name, True)

    def _on_finished(self, jid: int, result, err: str) -> None:
        job = self._callbacks.pop(jid, None)
        if jid in self._running:
            self._running.discard(jid)
            self.busy.emit(job.name if job else "", False)
        if job is None:
            return
        if err:
            if err == "cancelled":
                log.warning("%s cancelled", job.name)
            else:
                log.error("%s failed: %s", job.name, err)
            if job.on_error:
                job.on_error(err)
        elif job.on_done:
            job.on_done(result)

    # -- instrument control --------------------------------------------------------------

    def connect_spectrometer(self, exposure_ms: float = 1.5) -> None:
        self.run("Connect spectrometer", lambda hw, ctx: hw.connect_spec(exposure_ms),
                 on_done=lambda info: log.info("Spectrometer connected%s",
                                               f" ({info['serial']})" if info.get("serial") else ""))

    def disconnect_spectrometer(self) -> None:
        self.run("Disconnect spectrometer", lambda hw, ctx: hw.disconnect_spec(),
                 on_done=lambda _: log.info("Spectrometer disconnected"))

    def connect_slm(self, initialize: bool = True) -> None:
        self.run("Connect SLM", lambda hw, ctx: hw.connect_slm(initialize),
                 on_done=lambda info: log.info("SLM connected: %s, firmware %s.%s%s", info.get("guid"),
                                               info.get("major"), info.get("minor"),
                                               "" if initialize else " (not initialised)"))

    def disconnect_slm(self) -> None:
        self.run("Disconnect SLM", lambda hw, ctx: hw.disconnect_slm(),
                 on_done=lambda _: log.info("SLM disconnected"))

    def set_live(self, on: bool) -> None:
        self.hw.live = on
        self.hw.emit_state()

    def set_live_avg(self, n: int) -> None:
        self.hw.live_avg = max(1, int(n))

    def set_exposure(self, ms: float) -> None:
        def fn(hw, ctx):
            hw.rig.spec.exposure_ms = ms
        self.run("Set exposure", fn, quiet=True)

    # -- calibration ----------------------------------------------------------------------

    def load_default_calibration(self) -> None:
        pm, cal = CAL_DIR / "pixelmap.json", CAL_DIR / "phase_LO.npz"
        if pm.exists():
            self.set_pixelmap(PixelMap.load(pm), pm)
        if cal.exists():
            self.set_calibration(StripeCalibration.load(cal), cal)

    def set_pixelmap(self, pm: PixelMap, path: Path | None = None) -> None:
        self.pixelmap, self.pixelmap_path = pm, path
        self.run("Set pixel map", lambda hw, ctx: setattr(hw.rig, "pixelmap", pm), quiet=True)
        self.calibration_changed.emit()

    def set_calibration(self, cal: StripeCalibration, path: Path | None = None) -> None:
        self.cal, self.cal_path = cal, path
        self.run("Set calibration", lambda hw, ctx: setattr(hw.rig, "cal", cal), quiet=True)
        self.calibration_changed.emit()

    # -- reference / dark ------------------------------------------------------------------

    def capture(self, kind: str, avg: int = 10) -> None:
        def done(s):
            if kind == "reference":
                self.reference = s
                self.reference_changed.emit()
            else:
                self.dark = s
                self.run("Set background", lambda hw, ctx: setattr(hw.rig, "dark", s), quiet=True)
            log.info("Captured %s (%d averages)", kind, avg)
        self.run(f"Capture {kind}", lambda hw, ctx: hw.rig.spectrum(avg, settle=True), on_done=done)

    def clear_dark(self) -> None:
        self.dark = None
        self.run("Clear background", lambda hw, ctx: setattr(hw.rig, "dark", None), quiet=True)

    # -- signal handlers ------------------------------------------------------------------

    def _on_spectrum(self, wl, s, t) -> None:
        # only store: the display timer emits the newest spectrum at <= DISPLAY_HZ, so a slow
        # redraw drops stale frames instead of building up a growing backlog
        self.wl, self.last, self.last_time = wl, s, t
        self._fresh = True

    def _emit_latest(self) -> None:
        if self._fresh:
            self._fresh = False
            self.spectrum.emit(self.wl, self.last)

    def _on_state(self, st: dict) -> None:
        if st.get("slm") and self.slm_since is None:
            self.slm_since = datetime.now()
        elif not st.get("slm"):
            self.slm_since = None
        self.state = st
        self.state_changed.emit(st)

    def slm_minutes(self) -> float | None:
        """Minutes since the SLM was connected in this session (warm-up indicator)."""
        return None if self.slm_since is None else (datetime.now() - self.slm_since).total_seconds() / 60

    def shutdown(self, reset_slm: bool) -> None:
        def fn(hw, ctx):
            if hw.rig.slm is not None and reset_slm:
                hw.rig.init_slm()
            hw.disconnect_slm()
            hw.disconnect_spec()
        self.hw.live = False
        self.run("Shutdown", fn)
        deadline = time.monotonic() + 10
        while self._callbacks and time.monotonic() < deadline:
            from PySide6.QtWidgets import QApplication
            QApplication.processEvents()
            time.sleep(0.02)
        self.hw.stop()
        self.hw.wait(3000)
