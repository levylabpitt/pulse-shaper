"""Dark theme for the whole application (Qt palette + stylesheet + plot colours).

Applied explicitly so the look does not depend on the Windows light/dark setting.
All colours used by the tabs come from here.
"""

from __future__ import annotations

from pathlib import Path

import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont, QPalette

# -- base colours ------------------------------------------------------------------------------
BG = "#1b1d21"  # window
PANEL = "#23262b"  # group boxes / cards
FIELD = "#2b2f35"  # inputs
BORDER = "#3a3f47"
TEXT = "#e3e6ea"
MUTED = "#9aa1ab"
ACCENT = "#4f9dff"
PLOT_BG = "#15171a"
PLOT_FG = "#b8bec7"
GRID_ALPHA = 0.15

OK = "#3ecf6a"
BUSY = "#f2b233"
ERROR = "#ff5c5c"
OFF = "#6b7280"
WARN = "#f2b233"
SIM = "#a26bff"

# -- plot pens -----------------------------------------------------------------------------------
COLOR = {
    "live": "#4f9dff",
    "ref": "#8a919c",
    "target": "#f5f5f5",
    "pred": "#5fd07a",
    "meas": "#ff6b6b",
    "a": "#4f9dff",
    "b": "#ffa94d",
    "phase": "#c792ea",
    "region": (79, 157, 255, 30),
    "band": (95, 208, 122, 28),
}
TRACE_COLORS = ["#c792ea", "#ffcb6b", "#89ddff", "#f78c6c", "#c3e88d", "#ff9cac"]


def pen(name: str, width: float = 1.3, dash: bool = False):
    return pg.mkPen(COLOR[name], width=width, style=Qt.DashLine if dash else Qt.SolidLine)


STYLESHEET = f"""
QWidget {{ color: {TEXT}; font-size: 10pt; }}
QMainWindow, QDialog {{ background: {BG}; }}
QToolTip {{ background: {PANEL}; color: {TEXT}; border: 1px solid {BORDER}; padding: 4px; }}

QTabWidget::pane {{ border: 1px solid {BORDER}; border-radius: 4px; top: -1px; background: {BG}; }}
QTabBar::tab {{ background: transparent; color: {MUTED}; padding: 7px 16px; border: none;
               border-bottom: 2px solid transparent; }}
QTabBar::tab:selected {{ color: {TEXT}; border-bottom: 2px solid {ACCENT}; }}
QTabBar::tab:hover:!selected {{ color: {TEXT}; }}

QGroupBox {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: 6px;
            margin-top: 14px; padding: 12px 10px 10px 10px; font-weight: 600; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 10px; padding: 0 4px; color: {MUTED}; }}
QGroupBox QLabel, QGroupBox QCheckBox {{ font-weight: normal; }}

QPushButton {{ background: {FIELD}; border: 1px solid {BORDER}; border-radius: 4px;
              padding: 5px 12px; min-height: 20px; }}
QPushButton:hover {{ border-color: {ACCENT}; }}
QPushButton:pressed {{ background: #343941; }}
QPushButton:disabled {{ color: #5d636c; border-color: #2e3238; }}
QPushButton:checked {{ background: #2d4a70; border-color: {ACCENT}; }}
QPushButton[primary="true"] {{ background: #2563c9; border-color: #2f72e0; color: white; font-weight: 600; }}
QPushButton[primary="true"]:hover {{ background: #2f72e0; }}
QPushButton[primary="true"]:disabled {{ background: #2a3442; color: #6f7885; border-color: #2e3238; }}

QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {{ background: {FIELD}; border: 1px solid {BORDER};
    border-radius: 4px; padding: 3px 6px; min-height: 20px; selection-background-color: {ACCENT}; }}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{ border-color: {ACCENT}; }}
QComboBox QAbstractItemView {{ background: {PANEL}; border: 1px solid {BORDER}; selection-background-color: #2d4a70; }}

QSpinBox, QDoubleSpinBox {{ padding-right: 22px; }}
QSpinBox::up-button, QDoubleSpinBox::up-button {{ subcontrol-origin: border; subcontrol-position: top right;
    width: 20px; border-left: 1px solid {BORDER}; border-top-right-radius: 4px; background: #31363d; }}
QSpinBox::down-button, QDoubleSpinBox::down-button {{ subcontrol-origin: border; subcontrol-position: bottom right;
    width: 20px; border-left: 1px solid {BORDER}; border-bottom-right-radius: 4px; background: #31363d; }}
QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {{ background: #3b414a; }}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{ image: url(ICONS/up.svg); width: 9px; height: 6px; }}
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{ image: url(ICONS/down.svg); width: 9px; height: 6px; }}
QComboBox {{ padding-right: 24px; }}
QComboBox::drop-down {{ subcontrol-origin: padding; subcontrol-position: top right; width: 22px;
    border-left: 1px solid {BORDER}; }}
QComboBox::down-arrow {{ image: url(ICONS/down.svg); width: 9px; height: 6px; }}
QCheckBox::indicator {{ width: 15px; height: 15px; border: 1px solid {BORDER}; border-radius: 3px; background: {FIELD}; }}
QCheckBox::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT}; image: url(ICONS/check.svg); }}
QCheckBox::indicator:hover {{ border-color: {ACCENT}; }}

QListWidget, QPlainTextEdit, QTextEdit {{ background: #191b1f; border: 1px solid {BORDER}; border-radius: 4px; }}
QScrollArea {{ border: none; background: transparent; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 0; }}
QScrollBar::handle:vertical {{ background: #3a3f47; border-radius: 5px; min-height: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; }}
QSplitter::handle {{ background: {BG}; }}
QSplitter::handle:horizontal {{ width: 6px; }}
QSplitter::handle:vertical {{ height: 6px; }}

QProgressBar {{ background: {FIELD}; border: none; border-radius: 3px; max-height: 6px; }}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 3px; }}
QStatusBar {{ background: #16181b; border-top: 1px solid {BORDER}; color: {MUTED}; }}
QStatusBar::item {{ border: none; }}
QSlider::groove:horizontal {{ height: 4px; background: {BORDER}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {ACCENT}; width: 14px; margin: -6px 0; border-radius: 7px; }}

QLabel[muted="true"] {{ color: {MUTED}; }}
QLabel[warn="true"] {{ color: {WARN}; }}
QLabel[card="true"] {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: 6px; padding: 10px; }}
"""


def apply(app) -> None:
    app.setStyle("Fusion")
    pal = QPalette()
    for role, c in ((QPalette.Window, BG), (QPalette.WindowText, TEXT), (QPalette.Base, FIELD),
                    (QPalette.AlternateBase, PANEL), (QPalette.Text, TEXT), (QPalette.Button, FIELD),
                    (QPalette.ButtonText, TEXT), (QPalette.ToolTipBase, PANEL), (QPalette.ToolTipText, TEXT),
                    (QPalette.Highlight, ACCENT), (QPalette.HighlightedText, "#ffffff"),
                    (QPalette.PlaceholderText, "#6f7680"), (QPalette.Link, ACCENT)):
        pal.setColor(role, QColor(c))
    for role in (QPalette.Text, QPalette.ButtonText, QPalette.WindowText):
        pal.setColor(QPalette.Disabled, role, QColor("#5d636c"))
    app.setPalette(pal)
    f = QFont("Segoe UI")
    f.setPointSizeF(10)
    app.setFont(f)
    icons = (Path(__file__).with_name("icons")).as_posix()
    app.setStyleSheet(STYLESHEET.replace("ICONS", icons))
    # no antialiasing: a noisy trace filling the plot (weak signal) takes ~2 s per redraw with it,
    # ~40 ms without, and thin traces look practically the same
    pg.setConfigOptions(antialias=False, background=PLOT_BG, foreground=PLOT_FG)
