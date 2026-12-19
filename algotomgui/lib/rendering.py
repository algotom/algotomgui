"""
Rendering module for Algotom GUI.
Contains themes, widget and plot helpers, and the layouts of the tabs.
"""

import os
import re
import platform
import functools
import textwrap
import numpy as np
import pyqtgraph as pg
from scipy.ndimage import sobel, prewitt

from PySide6.QtCore import (Qt, QRect, QRectF, Signal, QTimer, QObject, QEvent,
                           QAbstractTableModel, QSortFilterProxyModel,
                           QSignalBlocker, QDir, QFileInfo, QModelIndex)
from PySide6.QtGui import (QFont, QColor, QPalette, QFontDatabase, QIcon,
                           QFontMetrics, QSyntaxHighlighter,
                           QTextCharFormat, QTextCursor, QTextDocument,
                           QKeySequence, QShortcut)
from PySide6.QtWidgets import (QTableWidget, QTableWidgetItem, QMenu,
                               QApplication, QMainWindow, QWidget,
                               QVBoxLayout, QHBoxLayout, QGridLayout, QLabel,
                               QPushButton, QLineEdit, QComboBox, QCheckBox,
                               QSpinBox, QDoubleSpinBox, QAbstractSpinBox,
                               QGroupBox,
                               QTabWidget, QTabBar, QScrollArea, QFrame,
                               QListWidget,
                               QPlainTextEdit, QStatusBar, QMessageBox,
                               QAbstractItemView,
                               QDialog, QSizePolicy, QStackedWidget, QLayout,
                               QTreeWidget, QTreeWidgetItem, QSplitter,
                               QSlider, QHeaderView, QGraphicsRectItem,
                               QTreeView, QFileSystemModel, QStyledItemDelegate,
                               QFileIconProvider, QStyle, QFileDialog,
                               QTableWidget, QTableWidgetItem, QTableView,
                               QTextEdit,
                               QAbstractScrollArea)

import algotomgui.lib.utilities as util

pg.setConfigOptions(antialias=True, imageAxisOrder="row-major")
ICON_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                         "assets", "algotom_icon.png")

# ---------------------------------------------------------------------------
# Colour palettes
# ---------------------------------------------------------------------------
DARK = {
    "BG": "#1a1d23", "SURFACE": "#504d4d", "SURFACE2": "#2a2f3a",
    "BORDER": "#3a3f4e", "BORDER_HI": "#4d9fff", "ACCENT": "#4d9fff",
    "ACCENT_HOV": "#6ab0ff", "ACCENT_PRE": "#3a7fd4", "TEXT": "#d0d5e0",
    "TEXT_DIM": "#7a8099", "TEXT_HEAD": "#ffffff", "SEL_BG": "#2d4d7a",
    "SEL_FG": "#ffffff", "BTN_BG": "#363d4d", "BTN_HOV": "#424b60",
    "BTN_PRE": "#2a3448", "SCROLL": "#3a3f4e", "SCROLL_HOV": "#4d9fff",
    "STATUS_BG": "#181b20", "ALT_ROW": "#1e2230", "PG_BG": "#1e2128",
    "PG_FG": "#c8cdd6",
}
LIGHT = {
    "BG": "#f4f6f9", "SURFACE": "#c2c2c2", "SURFACE2": "#eef1f6",
    "BORDER": "#cdd2dc", "BORDER_HI": "#2563eb", "ACCENT": "#2563eb",
    "ACCENT_HOV": "#3b82f6", "ACCENT_PRE": "#1d4ed8", "TEXT": "#1e2333",
    "TEXT_DIM": "#6b7280", "TEXT_HEAD": "#0f172a", "SEL_BG": "#dbeafe",
    "SEL_FG": "#1e3a5f", "BTN_BG": "#dde5f2", "BTN_HOV": "#cbd8ee",
    "BTN_PRE": "#b9cbea", "SCROLL": "#c5cbd8", "SCROLL_HOV": "#2563eb",
    "STATUS_BG": "#e8eaf0", "ALT_ROW": "#f8fafc", "PG_BG": "w",
    "PG_FG": "k",
}
# Light theme with darker text, borders and selection for better contrast
LIGHT_HC = {
    "BG": "#dfe5ee", "SURFACE": "#c3cbd8", "SURFACE2": "#f4f7fb",
    "BORDER": "#4f5b6e", "BORDER_HI": "#0039a6", "ACCENT": "#0039a6",
    "ACCENT_HOV": "#1d4ed8", "ACCENT_PRE": "#002a7a", "TEXT": "#000000",
    "TEXT_DIM": "#2f3a4c", "TEXT_HEAD": "#000000", "SEL_BG": "#0039a6",
    "SEL_FG": "#ffffff", "BTN_BG": "#c9d4e5", "BTN_HOV": "#b5c6e2",
    "BTN_PRE": "#9fb5dc", "SCROLL": "#5f6b7e", "SCROLL_HOV": "#0039a6",
    "STATUS_BG": "#ccd4e0", "ALT_ROW": "#e8edf5", "PG_BG": "w",
    "PG_FG": "k",
}
# Neutral light tones similar to the Windows 11 default theme
CLASSIC = {
    "BG": "#f3f3f3", "SURFACE": "#e0e0e0", "SURFACE2": "#ffffff",
    "BORDER": "#d1d1d1", "BORDER_HI": "#005fb8", "ACCENT": "#005fb8",
    "ACCENT_HOV": "#1975c5", "ACCENT_PRE": "#004c93", "TEXT": "#1a1a1a",
    "TEXT_DIM": "#5d5d5d", "TEXT_HEAD": "#000000", "SEL_BG": "#cce4f7",
    "SEL_FG": "#000000", "BTN_BG": "#e1e4e8", "BTN_HOV": "#d3d8df",
    "BTN_PRE": "#c4cad3", "SCROLL": "#8a8a8a", "SCROLL_HOV": "#5d5d5d",
    "STATUS_BG": "#eeeeee", "ALT_ROW": "#f9f9f9", "PG_BG": "w",
    "PG_FG": "k",
}
THEMES = {"Light": LIGHT, "Light-HC": LIGHT_HC, "Classic": CLASSIC,
          "Dark": DARK}
DEFAULT_THEME = "Classic"
sel_theme = dict(THEMES[DEFAULT_THEME])
# Image display settings shared by all tabs (set from the top frame)
display = {"cmap": util.IMAGE_CMAPS[0], "scale": util.IMAGE_SCALES[0],
           "aspect": util.IMAGE_ASPECTS[0],
           "pmin": float(util.IMAGE_PERCENTILES[0]),
           "pmax": float(util.IMAGE_PERCENTILES[1])}


def header_shade(c):
    """Background of the step headers: slightly darker than the window
    (lighter in a dark theme)."""
    bg = QColor(c["BG"])
    return (bg.lighter(130) if bg.lightness() < 128 else
            bg.darker(106)).name()


def build_qss(c: dict) -> str:
    """Generate the application QSS from a colour-palette dict."""
    fs = util.FONT_SIZE
    shade = header_shade(c)
    return f"""
    QWidget {{
        font-size: {fs}px;
        color: {c['TEXT']};
        background-color: {c['BG']};
    }}
    QGroupBox {{
        border: 1px solid {c['BORDER']};
        border-radius: 3px;
        margin-top: 8px;
        padding: 0px;
        background-color: {c['BG']};
    }}
    QGroupBox::title {{
        subcontrol-origin: margin;
        subcontrol-position: top left;
        left: 8px;
        padding: 0 5px;
        color: {c['TEXT_DIM']};
        background-color: {c['BG']};
        font-size: {fs - 1}px;
        font-weight: 500;
    }}
    QFrame {{
        border-radius: 2px;
        background-color: transparent;
    }}
    QScrollArea {{
        border: none;
    }}
    /* Steps of the processing pipeline (left panels): a shaded header and
       a thin separator instead of a frame */
    QFrame#StepGroup {{
        border: none;
        border-bottom: 1px solid {c['BORDER']};
        background-color: {c['BG']};
    }}
    QWidget#StepHeader {{
        background-color: {shade};
        border-radius: 3px;
    }}
    QWidget#StepCheckSlot, QWidget#StepHeader QCheckBox {{
        background-color: transparent;
    }}
    QLabel#StepTitle {{
        background-color: transparent;
        color: {c['TEXT']};
    }}
    QLabel#StepSummary {{
        background-color: transparent;
        color: {c['TEXT_DIM']};
    }}
    QToolButton#StepArrow {{
        background-color: transparent;
        border: none;
    }}
    /* Separator line of the job dialog */
    QFrame#PanelSeparator {{
        background-color: {c['SCROLL']};
        border: none;
    }}
    QPushButton {{
        background-color: {c['BTN_BG']};
        color: {c['TEXT']};
        border: 1px solid {c['BORDER']};
        border-radius: 2px;
        padding: 4px 6px;
        font-weight: 500;
    }}
    QPushButton:hover {{
        background-color: {c['BTN_HOV']};
        border: 1px solid {c['BORDER_HI']};
        color: {c['TEXT_HEAD']};
    }}
    QPushButton:pressed {{
        background-color: {c['BTN_PRE']};
        border: 1px solid {c['ACCENT_PRE']};
    }}
    QPushButton:disabled {{
        background-color: {c['SURFACE']};
        color: {c['TEXT_DIM']};
    }}
    QPushButton#AccentOutlineBtn {{
        color: {c['ACCENT']};
        border: 1px solid {c['ACCENT']};
        font-weight: 600;
    }}
    QPushButton#AccentOutlineBtn:hover {{
        border: 1px solid {c['ACCENT_HOV']};
        color: {c['ACCENT_HOV']};
    }}
    QLineEdit, QSpinBox {{
        background-color: {c['SURFACE2']};
        color: {c['TEXT']};
        border: 1px solid {c['BORDER']};
        border-radius: 2px;
        padding: 3px 6px;
        selection-background-color: {c['SEL_BG']};
        selection-color: {c['SEL_FG']};
    }}
    QLineEdit:focus, QSpinBox:focus {{
        border: 1px solid {c['ACCENT']};
    }}
    QLineEdit:disabled, QSpinBox:disabled {{
        background-color: {c['SURFACE']};
        color: {c['TEXT_DIM']};
    }}
    QComboBox {{
        background-color: {c['SURFACE2']};
        color: {c['TEXT']};
        border: 1px solid {c['BORDER']};
        border-radius: 2px;
        padding: 3px 5px;
    }}
    QComboBox::drop-down {{
        border: none;
        width: 20px;
    }}
    QComboBox QAbstractItemView {{
        background-color: {c['SURFACE2']};
        color: {c['TEXT']};
        border: 1px solid {c['BORDER']};
        selection-background-color: {c['SEL_BG']};
        selection-color: {c['SEL_FG']};
    }}
    QListWidget, QTreeWidget, QTreeView, QTableWidget, QTableView {{
        background-color: {c['SURFACE2']};
        color: {c['TEXT']};
        border: 1px solid {c['BORDER']};
        border-radius: 2px;
        outline: none;
        gridline-color: {c['BORDER']};
        alternate-background-color: {c['ALT_ROW']};
    }}
    QTreeWidget::item, QTreeView::item {{
        padding: 3px 4px;
        border-radius: 2px;
    }}
    QTableView::item, QTableWidget::item {{
        padding: 2px 6px;
    }}
    QTextEdit {{
        background-color: {c['SURFACE2']};
        color: {c['TEXT']};
        border: 1px solid {c['BORDER']};
        border-radius: 2px;
        padding: 4px;
        selection-background-color: {c['SEL_BG']};
        selection-color: {c['SEL_FG']};
    }}
    QTableWidget QTableCornerButton::section {{
        background-color: {c['SURFACE']};
        border: none;
    }}
    QListWidget::item:selected, QTreeWidget::item:selected,
    QTreeView::item:selected,
    QTableWidget::item:selected, QTableView::item:selected {{
        background-color: {c['SEL_BG']};
        color: {c['SEL_FG']};
    }}
    QListWidget::item:hover, QTreeWidget::item:hover,
    QTreeView::item:hover {{
        background-color: {c['BTN_HOV']};
    }}
    QHeaderView::section {{
        background-color: {c['SURFACE']};
        color: {c['TEXT_HEAD']};
        border: none;
        border-bottom: 1px solid {c['BORDER']};
        padding: 4px 8px;
        font-weight: 500;
    }}
    QPlainTextEdit {{
        background-color: {c['SURFACE2']};
        color: {c['TEXT']};
        border: 1px solid {c['BORDER']};
        border-radius: 2px;
        padding: 4px;
        selection-background-color: {c['SEL_BG']};
        selection-color: {c['SEL_FG']};
    }}
    QCheckBox {{
        color: {c['TEXT']};
        spacing: 6px;
        background-color: transparent;
    }}
    QCheckBox::indicator {{
        width: 14px;
        height: 14px;
        border: 1px solid {c['BORDER']};
        border-radius: 2px;
        background-color: {c['SURFACE2']};
    }}
    QCheckBox::indicator:checked {{
        background-color: {c['ACCENT']};
        border: 1px solid {c['ACCENT']};
    }}
    QLabel {{
        background-color: transparent;
        color: {c['TEXT']};
    }}
    QLabel#HeaderPathLabel {{
        color: {c['ACCENT']};
        font-weight: 600;
    }}
    QTabWidget::pane {{
        border: 1px solid {c['BORDER']};
        top: -1px;
    }}
    QTabWidget#MainTabs::tab-bar {{
        alignment: center;
    }}
    QTabBar::tab {{
        background: {c['SURFACE2']};
        color: {c['TEXT_DIM']};
        border: 1px solid {c['BORDER']};
        padding: 5px 10px;
        margin-right: 2px;
    }}
    QTabBar::tab:selected {{
        background: {c['BG']};
        color: {c['ACCENT']};
        font-weight: 600;
        border-bottom-color: {c['BG']};
    }}
    QTabBar::tab:hover {{
        background: {c['BTN_HOV']};
    }}
    QScrollBar:vertical {{
        background: {c['SURFACE']};
        width: 8px;
        border-radius: 2px;
    }}
    QScrollBar::handle:vertical {{
        background: {c['SCROLL']};
        border-radius: 2px;
        min-height: 28px;
    }}
    QScrollBar::handle:vertical:hover {{
        background: {c['SCROLL_HOV']};
    }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
        height: 0;
    }}
    QScrollBar:horizontal {{
        background: {c['SURFACE']};
        height: 8px;
        border-radius: 2px;
    }}
    QScrollBar::handle:horizontal {{
        background: {c['SCROLL']};
        border-radius: 2px;
        min-width: 28px;
    }}
    QScrollBar::handle:horizontal:hover {{
        background: {c['SCROLL_HOV']};
    }}
    QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
        width: 0;
    }}
    QWidget#HdfContentWindow, QWidget#TableViewerWindow {{
        background-color: {c['BG']};
    }}
    QSplitter::handle {{
        background-color: {c['BORDER']};
    }}
    QSplitter::handle:horizontal {{
        width: 2px;
    }}
    QSplitter::handle:hover {{
        background-color: {c['ACCENT']};
    }}
    QSlider {{
        background: transparent;
        min-height: 22px;
    }}
    QSlider::groove:horizontal {{
        height: 4px;
        background: {c['BORDER']};
        border-radius: 2px;
    }}
    QSlider::sub-page:horizontal {{
        background: {c['ACCENT']};
        border-radius: 2px;
    }}
    QSlider::handle:horizontal {{
        background: {c['ACCENT']};
        border: 2px solid {c['SURFACE2']};
        width: 12px;
        height: 12px;
        margin: -6px 0;
        border-radius: 8px;
    }}
    QSlider::handle:horizontal:hover {{
        background: {c['ACCENT_HOV']};
    }}
    QSlider::handle:horizontal:pressed {{
        background: {c['ACCENT_PRE']};
    }}
    QSlider::sub-page:horizontal:disabled,
    QSlider::handle:horizontal:disabled {{
        background: {c['TEXT_DIM']};
    }}
    QFrame#DisplayBar {{
        background-color: {c['SURFACE2']};
        border: 1px solid {c['BORDER']};
        border-radius: 3px;
    }}
    QLabel#BarTitle {{
        color: {c['ACCENT']};
        font-weight: 600;
    }}
    QFrame#BarSeparator {{
        background-color: {c['BORDER']};
    }}
    QLineEdit:hover, QComboBox:hover, QSpinBox:hover {{
        border: 1px solid {c['BORDER_HI']};
    }}
    QStatusBar {{
        background-color: {c['STATUS_BG']};
        border-top: 1px solid {c['BORDER']};
        color: {c['TEXT']};
    }}
    QStatusBar::item {{
        border: none;
    }}
    QToolTip {{
        background-color: {c['SURFACE2']};
        color: {c['TEXT']};
        border: 1px solid {c['BORDER_HI']};
        padding: 1px 4px;
        font-size: {fs - 2}px;
    }}
"""


def select_ui_font(point_size=13, weight=QFont.Normal):
    """Choose a UI font based on OS, using a priority list."""
    sysname = platform.system()
    families = set(QFontDatabase.families())
    if sysname == "Linux":
        priority = ["Liberation Sans", "Cantarell", "Ubuntu", "Noto Sans",
                    "DejaVu Sans"]
    elif sysname == "Windows":
        priority = ["Segoe UI", "Calibri", "Arial", "Tahoma"]
    elif sysname == "Darwin":
        priority = [".SF NS Text", "Helvetica Neue", "Helvetica", "Arial"]
    else:
        priority = ["Noto Sans", "DejaVu Sans", "Arial"]
    chosen = next((name for name in priority if name in families), None)
    font = QFont(chosen) if chosen else QFont()
    font.setPointSize(point_size)
    font.setWeight(weight)
    return font


def calculate_geometry(ratio=0.8):
    """Window size and position centered on the primary screen."""
    screen = QApplication.primaryScreen().availableGeometry()
    width = min(int(screen.width() * ratio), util.MAX_WIN_W)
    height = min(int(screen.height() * ratio), util.MAX_WIN_H)
    return QRect(screen.center().x() - width // 2,
                 screen.center().y() - height // 2, width, height)


def apply_theme(app, theme_name="Classic"):
    """Apply a named theme to the application."""
    global sel_theme
    sel_theme = dict(THEMES.get(theme_name, CLASSIC))
    pg.setConfigOptions(background=sel_theme["PG_BG"],
                        foreground=sel_theme["PG_FG"])
    if app.style().name().lower() != "fusion":
        app.setStyle("Fusion")
    pal = QPalette()
    for role, key in ((QPalette.Window, "BG"), (QPalette.WindowText, "TEXT"),
                      (QPalette.Base, "SURFACE2"),
                      (QPalette.AlternateBase, "ALT_ROW"),
                      (QPalette.Text, "TEXT"), (QPalette.Button, "BTN_BG"),
                      (QPalette.ButtonText, "TEXT"),
                      (QPalette.Highlight, "SEL_BG"),
                      (QPalette.HighlightedText, "SEL_FG"),
                      (QPalette.ToolTipBase, "SURFACE2"),
                      (QPalette.ToolTipText, "TEXT")):
        pal.setColor(role, QColor(sel_theme[key]))
    for role in (QPalette.Text, QPalette.ButtonText):
        pal.setColor(QPalette.Disabled, role, QColor(sel_theme["TEXT_DIM"]))
    # Setting them restyles every existing widget, even if unchanged
    if app.palette() != pal:
        app.setPalette(pal)
    qss = build_qss(sel_theme)
    if app.styleSheet() != qss:
        app.setStyleSheet(qss)


def get_colormap(name):
    if name == "gray":
        return pg.ColorMap([0.0, 1.0], [(0, 0, 0), (255, 255, 255)])
    return pg.colormap.get(name)


def wrap_tooltip(text, width=util.TOOLTIP_WIDTH):
    """Wrap each line of a plain-text tooltip to at most width chars."""
    return "\n".join(textwrap.fill(line, width) if line else line
                     for line in text.split("\n"))


def make_button_row(*buttons):
    """Widget with buttons of equal width in one row."""
    widget = QWidget()
    layout = QHBoxLayout(widget)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(util.UI_SPACING_ML)
    for button in buttons:
        layout.addWidget(button, 1)
    return widget


class WheelGuard(QObject):
    """Application event filter: a spin box changes with the mouse wheel
    only after it has been clicked (focused); a drop list never changes
    with the wheel (click it to choose); otherwise the wheel scrolls the
    panel."""

    def eventFilter(self, obj, event):
        kind = event.type()
        combo = isinstance(obj, QComboBox)
        if not (combo or isinstance(obj, QAbstractSpinBox)):
            return False
        if kind in (QEvent.Polish, QEvent.Enter):
            # Qt focuses a WheelFocus widget at the first wheel event, before
            # any event filter: focus by click or Tab only
            if obj.focusPolicy() == Qt.WheelFocus:
                obj.setFocusPolicy(Qt.StrongFocus)
            return False
        if kind == QEvent.Wheel and (combo or not obj.hasFocus()):
            parent = obj.parentWidget()
            while parent is not None and \
                    not isinstance(parent, QAbstractScrollArea):
                parent = parent.parentWidget()
            if parent is not None:
                QApplication.sendEvent(parent.viewport(), event)
            return True
        return False


class DialogCursorGuard(QObject):
    """Application event filter: the normal cursor over a modal dialog
    opened while the busy cursor is shown (e.g. by an action wrapped in
    safe_call), and after it closes until that action ends."""

    # Dynamic property of a dialog that pushed a cursor: on the C++ object,
    # as its Python wrapper may differ between events (e.g. the
    # QMessageBox of QMessageBox.critical)
    PROPERTY = "dialogCursorPushed"

    def __init__(self):
        super().__init__()
        self.pushed = 0

    def eventFilter(self, obj, event):
        if not isinstance(obj, QDialog):
            return False
        kind = event.type()
        if kind == QEvent.Show and not obj.property(self.PROPERTY) and \
                obj.isModal() and QApplication.overrideCursor() is not None:
            obj.setProperty(self.PROPERTY, True)
            self.pushed += 1
            QApplication.setOverrideCursor(Qt.ArrowCursor)
        elif kind == QEvent.Hide and obj.property(self.PROPERTY):
            obj.setProperty(self.PROPERTY, False)
            self.pushed -= 1
            QApplication.restoreOverrideCursor()
            # The action that opened the dialog is still running: no busy
            # cursor for its end either (its own restore still applies)
            cursor = QApplication.overrideCursor()
            if cursor is not None and cursor.shape() == Qt.WaitCursor:
                QApplication.changeOverrideCursor(Qt.ArrowCursor)
        return False


class ToolTipWrapper(QObject):
    """Application event filter wrapping long tooltips before they show,
    including tooltips set after the widgets are built."""

    def eventFilter(self, obj, event):
        if event.type() == QEvent.ToolTip and isinstance(obj, QWidget):
            text = obj.toolTip()
            if text and not text.lstrip().startswith("<") and any(
                    len(line) > util.TOOLTIP_WIDTH
                    for line in text.split("\n")):
                obj.setToolTip(wrap_tooltip(text))
        return False


def safe_call(func):
    """Show errors in a message box and display a busy cursor."""
    @functools.wraps(func)
    def wrapper(self, *args, **kwargs):
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            return func(self, *args, **kwargs)
        except Exception as error:
            self.set_status(f"Error: {error}")
            QApplication.changeOverrideCursor(Qt.ArrowCursor)
            QMessageBox.critical(self, "Error", str(error))
        finally:
            QApplication.restoreOverrideCursor()
    return wrapper


class WorkerDialog(QDialog):
    """Modal dialog shown while a calculation runs in a thread."""

    def __init__(self, parent, title, message, on_cancel):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setModal(True)
        self.on_cancel = on_cancel
        layout = QVBoxLayout(self)
        layout.setContentsMargins(util.UI_MARGIN_L, util.UI_MARGIN_L,
                                  util.UI_MARGIN_L, util.UI_MARGIN_L)
        head = QLabel(f"{title}. Please wait...")
        font = QFont(head.font())
        font.setBold(True)
        head.setFont(font)
        self.lbl_message = QLabel(message)
        self.lbl_message.setWordWrap(True)
        self.lbl_message.setMinimumWidth(380)
        self.lbl_message.setSizePolicy(QSizePolicy.Preferred,
                                       QSizePolicy.MinimumExpanding)
        # The dialog grows (and shrinks back) with the message
        layout.setSizeConstraint(QLayout.SetMinimumSize)
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.setFixedHeight(util.BTN_H)
        self.btn_cancel.clicked.connect(lambda: self.on_cancel())
        layout.addWidget(head)
        layout.addWidget(self.lbl_message)
        layout.addWidget(self.btn_cancel, 0, Qt.AlignHCenter)
        self.finished_task = False

    def set_message(self, text):
        if text != self.lbl_message.text():
            self.lbl_message.setText(text)
            self.adjustSize()

    def reject(self):
        self.on_cancel()

    def closeEvent(self, event):
        if self.finished_task:
            event.accept()
            return
        event.ignore()
        self.on_cancel()


class LineProfileTool(QObject):
    """Line profile window of an image plot: click a row or double-click a
    column of the image."""

    PENS = (util.COLORS["blue"], util.COLORS["red"])

    def __init__(self, tab, glw, plot, curves, bounds):
        super().__init__()
        self.tab = tab
        self.plot = plot
        self.curves = curves
        self.bounds = bounds
        self.profile = None
        self.dialog = QDialog(tab)
        self.dialog.setWindowTitle("Line profile")
        self.dialog.setSizeGripEnabled(False)
        layout = QVBoxLayout(self.dialog)
        self.label = QLabel("")
        layout.addWidget(self.label)
        profile_glw = tab.make_plot_widget()
        self.p_profile = tab.add_plot(profile_glw, 0, 0, xlabel="X (pixel)",
                                      ylabel="Intensity")
        self.p_profile.getViewBox().setDefaultPadding(0)
        self.items = [self.p_profile.plot(pen=pg.mkPen(color, width=1.0))
                      for color in self.PENS]
        layout.addWidget(profile_glw, 1)
        self.line = pg.PlotDataItem(pen=pg.mkPen(util.COLORS["lime"],
                                                 width=1.0))
        self.line.setZValue(10)
        plot.addItem(self.line, ignoreBounds=True)
        self.line.hide()
        tab.connect_click(glw, [plot], self.on_click)
        plot.vb.sigRangeChanged.connect(lambda *_args: self.sync_range())
        self.dialog.finished.connect(lambda _result: self.line.hide())

    def show(self):
        if not self.dialog.isVisible():
            # Width:height = 3:1, sized from the main window height
            geometry = self.tab.window().geometry()
            height = round(geometry.height() * 0.5)
            self.dialog.resize(round(height * 1.5), height // 2)
            self.dialog.move(geometry.center() -
                             self.dialog.rect().center())
        self.dialog.show()
        self.dialog.raise_()
        self.dialog.activateWindow()
        self.update()

    def close(self):
        self.dialog.close()

    def on_click(self, _plot, point, double=False):
        if not self.dialog.isVisible():
            return
        value = point.x() if double else point.y()
        self.profile = (int(np.floor(value + 0.5)), double)
        self.update()

    def update(self):
        """Redraw the marker and the profiles (after a new image too)."""
        bounds = self.bounds()
        curves = []
        if bounds is not None and self.profile is not None:
            curves = self.curves(*self.profile)
        for item in self.items:
            item.setData([], [])
        if not curves:
            self.line.hide()
            self.label.setText("Click the image for a row; double-click "
                               "for a column.")
            return
        index, vertical = self.profile
        x0, x1, y0, y1 = bounds
        if vertical:
            self.line.setData([index, index], [y0 - 0.5, y1 + 0.5])
        else:
            self.line.setData([x0 - 0.5, x1 + 0.5], [index, index])
        self.line.setVisible(self.dialog.isVisible())
        names = []
        for item, (x, values, name) in zip(self.items, curves):
            item.setData(np.asarray(x, dtype=np.float64),
                         np.asarray(values, dtype=np.float64))
            if name:
                names.append(name)
        self.tab.set_label(self.p_profile, "bottom",
                           "Y (pixel)" if vertical else "X (pixel)")
        text = f"{'Column' if vertical else 'Row'} {index}"
        if names:
            colors = ("blue", "red")
            text += " | " + ", ".join(f"{name} ({color})" for name, color
                                      in zip(names, colors))
        self.label.setText(text)
        self.sync_range()

    def sync_range(self):
        """Profile range = the range of the image shown along it,
        following zoom and pan, within the image (no margin)."""
        bounds = self.bounds()
        if bounds is None or self.profile is None:
            return
        vertical = self.profile[1]
        x0, x1, y0, y1 = bounds
        size_low, size_high = (y0, y1) if vertical else (x0, x1)
        low, high = self.plot.vb.viewRange()[int(vertical)]
        low, high = max(low, size_low), min(high, size_high)
        if high <= low:
            low, high = size_low, size_high
        self.p_profile.setXRange(low, high, padding=0)


def image_profile_curves(get_image):
    """curves and bounds functions of LineProfileTool for a single image
    (get_image() -> 2D array or None)."""
    def curves(index, vertical):
        mat = get_image()
        if mat is None or not 0 <= index < mat.shape[1 if vertical else 0]:
            return []
        line = mat[:, index] if vertical else mat[index]
        return [(np.arange(len(line)), line, "")]

    def bounds():
        mat = get_image()
        if mat is None:
            return None
        return 0, mat.shape[1] - 1, 0, mat.shape[0] - 1

    return curves, bounds


class ImageHistogram(QObject):
    """Vertical histogram beside a viewer: dragging its limits sets the
    contrast of the shown image (emits levelsChanged). Limits set by the
    user are kept for the next images of the same view (key) until reset or
    a change of the display settings; otherwise each image gets the
    percentile-based limits."""

    levelsChanged = Signal(object)

    def __init__(self, tab):
        super().__init__()
        self.widget = tab.make_histogram("vertical")
        self.widget.setFixedWidth(110)
        self.widget.setToolTip("Histogram of the shown image: drag its "
                               "limits to set the contrast (Reset in Image "
                               "display restores automatic limits).")
        self.image = pg.ImageItem()
        self.widget.item.setImageItem(self.image)
        self.widget.item.plot.setPen(pg.mkPen(util.COLORS["blue"]))
        self.widget.setEnabled(False)
        self.levels = {}
        self.key = None
        self.limits = None
        self.settings = None
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.setInterval(60)
        self.timer.timeout.connect(self.apply_levels)
        self.widget.item.sigLevelsChanged.connect(self.on_levels_changed)

    @staticmethod
    def scaled(mat):
        """Image data in the domain of the contrast limits."""
        return util.log_scale(mat) if display["scale"] == "log" else \
            np.asarray(mat, np.float32)

    def user_levels(self, key):
        """Limits set by the user for a view (None: automatic); cleared
        when the display settings change."""
        settings = (display["scale"], display["pmin"], display["pmax"])
        if settings != self.settings:
            self.levels.clear()
            self.settings = settings
        return self.levels.get(key)

    def show(self, key, data):
        """Histogram of data (already scaled) shown in view 'key'."""
        self.key = key
        limits = self.user_levels(key)
        if limits is None:
            limits = util.get_levels(data, display["pmin"], display["pmax"])
        self.limits = limits
        with QSignalBlocker(self.widget.item):
            self.image.setImage(data, levels=limits, autoLevels=False)
            self.widget.item.setLevels(*limits)
            self.widget.item.setHistogramRange(
                *util.get_levels(data, 0, 100), padding=0.02)
        self.widget.setEnabled(True)

    def clear(self):
        self.key = None
        self.widget.setEnabled(False)

    def on_levels_changed(self, _item=None):
        if self.key is not None and not self.timer.isActive():
            self.timer.start()

    def apply_levels(self):
        if self.key is None:
            return
        low, high = self.widget.item.getLevels()
        if not np.isfinite((low, high)).all() or high <= low:
            with QSignalBlocker(self.widget.item):
                self.widget.item.setLevels(*self.limits)
            return
        self.levels[self.key] = self.limits = (float(low), float(high))
        self.levelsChanged.emit(self.limits)

    def reset(self):
        """Automatic limits for all views."""
        self.levels.clear()
        self.levelsChanged.emit(None)


class SliderRow(QWidget):
    """Label, slider and spin box kept in sync; emits valueChanged."""

    valueChanged = Signal(int)
    released = Signal()

    def __init__(self, label, tip=None):
        super().__init__()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(util.UI_MARGIN_S, 0, util.UI_MARGIN_S, 0)
        layout.setSpacing(util.UI_SPACING_L + 2)
        self.label = QLabel(label)
        self.label.setMinimumWidth(util.FORM_LABEL_W + 40)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setPageStep(10)
        self.slider.setCursor(Qt.PointingHandCursor)
        self.spin = QSpinBox()
        self.spin.setFixedWidth(util.SMALL_ENTRY_W + 20)
        self.spin.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.spin.setKeyboardTracking(False)
        self.lbl_max = QLabel("/ 0")
        self.lbl_max.setMinimumWidth(util.SMALL_ENTRY_W - 10)
        for widget in (self.label, self.slider, self.spin):
            if tip:
                widget.setToolTip(tip)
        layout.addWidget(self.label)
        layout.addWidget(self.slider, 1)
        layout.addWidget(self.spin)
        layout.addWidget(self.lbl_max)
        self.slider.valueChanged.connect(self._on_slider)
        self.slider.sliderReleased.connect(self.released)
        self.spin.valueChanged.connect(self._on_spin)
        self.set_range(0)

    def is_dragging(self):
        return self.slider.isSliderDown()

    def set_range(self, maximum):
        for widget in (self.slider, self.spin):
            widget.blockSignals(True)
            widget.setRange(0, max(0, maximum))
            widget.blockSignals(False)
        self.lbl_max.setText(f"/ {max(0, maximum)}")
        self.setEnabled(maximum > 0)

    def value(self):
        return self.spin.value()

    def set_value(self, value, notify=True):
        value = int(np.clip(value, 0, self.spin.maximum()))
        for widget in (self.slider, self.spin):
            widget.blockSignals(True)
            widget.setValue(value)
            widget.blockSignals(False)
        if notify:
            self.valueChanged.emit(value)

    def _on_slider(self, value):
        self.spin.blockSignals(True)
        self.spin.setValue(value)
        self.spin.blockSignals(False)
        self.valueChanged.emit(value)

    def _on_spin(self, value):
        self.slider.blockSignals(True)
        self.slider.setValue(value)
        self.slider.blockSignals(False)
        self.valueChanged.emit(value)


# ---------------------------------------------------------------------------
# Syntax highlighting of text previews
# ---------------------------------------------------------------------------

HIGHLIGHT_MODES = {".py": "python", ".json": "json", ".yaml": "yaml",
                   ".yml": "yaml", ".log": "log", ".out": "log",
                   ".err": "log"}


def highlight_mode(file_path):
    """Highlighting mode of a text file from its extension, or None."""
    return HIGHLIGHT_MODES.get(os.path.splitext(file_path)[1].lower())


def theme_is_dark():
    return QColor(sel_theme["SURFACE2"]).lightness() < 128


def _fmt(color, bold=False, italic=False):
    f = QTextCharFormat()
    f.setForeground(QColor(color))
    if bold:
        f.setFontWeight(QFont.Bold)
    if italic:
        f.setFontItalic(True)
    return f


class MiniHighlighter(QSyntaxHighlighter):
    """
    Modes: 'python', 'json', 'yaml', 'log'
    - Python supports triple-quote multiline strings
    - YAML highlights keys, strings, numbers, booleans, comments
    - Log highlights ERROR/WARNING/INFO tokens (and common variants)
    """

    PY_TRIPLE_SINGLE = 1
    PY_TRIPLE_DOUBLE = 2

    # Colors for light backgrounds, and lighter ones for dark
    # backgrounds
    COLORS = {
        "light": {"comment": "#888888", "string": "#008000",
                  "number": "#AA00AA", "keyword": "#0033CC",
                  "bool": "#AA5500", "error": "#CC0000", "warning": "#CC7A00",
                  "info": "#0066CC"},
        "dark": {"comment": "#8b93a7", "string": "#98c379",
                 "number": "#d19aff", "keyword": "#6cb6ff",
                 "bool": "#e5a35c", "error": "#ff6b6b", "warning": "#f0b44c",
                 "info": "#6cb6ff"},
    }

    def __init__(self, document, mode: str, dark=False):
        super().__init__(document)
        self.mode = mode.lower()
        c = self.COLORS["dark" if dark else "light"]
        self.f_comment = _fmt(c["comment"], italic=True)
        self.f_string = _fmt(c["string"])
        self.f_number = _fmt(c["number"])
        self.f_kw = _fmt(c["keyword"], bold=True)
        self.f_key = _fmt(c["keyword"], bold=True)  # yaml/json keys
        self.f_bool = _fmt(c["bool"], bold=True)

        self.f_err = _fmt(c["error"], bold=True)
        self.f_warn = _fmt(c["warning"], bold=True)
        self.f_info = _fmt(c["info"], bold=True)

        self._re_num = re.compile(r"\b\d+(\.\d+)?([eE][+-]?\d+)?\b")

        if self.mode == "python":
            kws = (
                "and as assert break class continue def del elif else except "
                "False finally for from global if import in is lambda None "
                "nonlocal not or pass raise return True try while with yield"
            ).split()
            self._py_kw = [re.compile(rf"\b{k}\b") for k in kws]
            self._py_comment = re.compile(r"#.*")
            self._py_sq = re.compile(r"'([^'\\]|\\.)*'")
            self._py_dq = re.compile(r'"([^"\\]|\\.)*"')
        elif self.mode in ("json", "yaml"):
            # YAML: key before ":" ; JSON: "key":
            self._re_yaml_key = re.compile(r"^\s*([A-Za-z0-9_\-\.]+)\s*:", re.M)
            self._re_json_key = re.compile(r'"([^"\\]|\\.)*"\s*:')
            self._re_str = re.compile(r'"([^"\\]|\\.)*"|\'([^\'\\]|\\.)*\'')
            self._re_bool = re.compile(
                r"\b(true|false|null|True|False|None|yes|no|on|off)\b")
            self._re_comment = re.compile(r"#.*")
        elif self.mode == "log":
            self._re_err = re.compile(r"\b(ERROR|ERR|FATAL|CRITICAL)\b")
            self._re_warn = re.compile(r"\b(WARNING|WARN)\b")
            self._re_info = re.compile(r"\b(INFO)\b")

    def highlightBlock(self, text: str):
        if self.mode == "python":
            self._highlight_python(text)
        elif self.mode == "json":
            self._highlight_json(text)
        elif self.mode == "yaml":
            self._highlight_yaml(text)
        elif self.mode == "log":
            self._highlight_log(text)

    # ---- Python----
    def _highlight_python(self, text: str):
        m = self._py_comment.search(text)
        comment_start = m.start() if m else None
        if m:
            self.setFormat(m.start(), len(text) - m.start(), self.f_comment)
        strings = []
        for pat in (self._py_sq, self._py_dq):
            for mm in pat.finditer(text):
                if comment_start is not None and mm.start() >= comment_start:
                    continue
                strings.append((mm.start(), mm.end()))
                self.setFormat(mm.start(), mm.end() - mm.start(), self.f_string)
        limit = comment_start if comment_start is not None else len(text)

        def in_string(pos):
            return any(a <= pos < b for a, b in strings)

        # Numbers and keywords outside strings
        for mm in self._re_num.finditer(text[:limit]):
            if not in_string(mm.start()):
                self.setFormat(mm.start(), mm.end() - mm.start(),
                               self.f_number)
        for kw in self._py_kw:
            for mm in kw.finditer(text[:limit]):
                if not in_string(mm.start()):
                    self.setFormat(mm.start(), mm.end() - mm.start(),
                                   self.f_kw)
        self.setCurrentBlockState(0)
        self._apply_triple_quotes(text, "'''", self.PY_TRIPLE_SINGLE)
        self._apply_triple_quotes(text, '"""', self.PY_TRIPLE_DOUBLE)

    def _apply_triple_quotes(self, text: str, token: str, state_id: int):
        in_state = (self.previousBlockState() == state_id)
        start = 0

        if in_state:
            end = text.find(token, 0)
            if end == -1:
                self.setFormat(0, len(text), self.f_string)
                self.setCurrentBlockState(state_id)
                return
            else:
                end += len(token)
                self.setFormat(0, end, self.f_string)
                start = end
        while True:
            i = text.find(token, start)
            if i == -1:
                break
            j = text.find(token, i + len(token))
            if j == -1:
                self.setFormat(i, len(text) - i, self.f_string)
                self.setCurrentBlockState(state_id)
                return
            else:
                j += len(token)
                self.setFormat(i, j - i, self.f_string)
                start = j

    # ---- JSON / YAML ----
    def _highlight_json(self, text: str):
        # JSON has no comments ('#' can be in paths)
        # strings, then keys ("key":) over them
        strings = list(self._re_str.finditer(text))
        for mm in strings:
            self.setFormat(mm.start(), mm.end() - mm.start(), self.f_string)
        for mm in self._re_json_key.finditer(text):
            q1 = text.rfind('"', 0, mm.end())
            q0 = text.rfind('"', 0, q1)
            if q0 != -1 and q1 != -1 and q1 > q0:
                self.setFormat(q0, q1 - q0 + 1, self.f_key)

        def in_string(pos):
            return any(mm.start() <= pos < mm.end() for mm in strings)

        # numbers (outside strings)
        for mm in self._re_num.finditer(text):
            if not in_string(mm.start()):
                self.setFormat(mm.start(), mm.end() - mm.start(),
                               self.f_number)
        # booleans / null
        for mm in self._re_bool.finditer(text):
            if not in_string(mm.start()):
                self.setFormat(mm.start(), mm.end() - mm.start(),
                               self.f_bool)

    def _highlight_yaml(self, text: str):
        # comments
        for mm in self._re_comment.finditer(text):
            self.setFormat(mm.start(), mm.end() - mm.start(), self.f_comment)
        # keys (simple): key:
        for mm in self._re_yaml_key.finditer(text):
            self.setFormat(mm.start(1), mm.end(1) - mm.start(1), self.f_key)
        # strings
        for mm in self._re_str.finditer(text):
            self.setFormat(mm.start(), mm.end() - mm.start(), self.f_string)
        # numbers
        for mm in self._re_num.finditer(text):
            self.setFormat(mm.start(), mm.end() - mm.start(), self.f_number)
        # booleans
        for mm in self._re_bool.finditer(text):
            self.setFormat(mm.start(), mm.end() - mm.start(), self.f_bool)

    # ---- Logs ----
    def _highlight_log(self, text: str):
        for mm in self._re_err.finditer(text):
            self.setFormat(mm.start(), mm.end() - mm.start(), self.f_err)
        for mm in self._re_warn.finditer(text):
            self.setFormat(mm.start(), mm.end() - mm.start(), self.f_warn)
        for mm in self._re_info.finditer(text):
            self.setFormat(mm.start(), mm.end() - mm.start(), self.f_info)


class TextFindBar(QWidget):
    """Find bar of a read-only text view: hidden until Find... (right-click
    menu) or Ctrl+F. Enter: next match, Shift+Enter: previous, Esc: close.
    All the matches are highlighted; the current one stronger."""

    MAX_MATCHES = 10000
    ALL_COLOR = QColor(255, 220, 0, 90)
    CURRENT_COLOR = QColor(255, 140, 0, 170)

    def __init__(self, editor, parent=None):
        super().__init__(parent)
        self.editor = editor
        self.matches = []
        self.current = -1
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(util.UI_SPACING_M)
        layout.addWidget(QLabel("Find:"))
        self.edit = QLineEdit()
        self.edit.setPlaceholderText("Text to find")
        self.edit.setClearButtonEnabled(True)
        self.edit.textChanged.connect(lambda _t: self.search())
        self.edit.installEventFilter(self)
        layout.addWidget(self.edit, 1)
        self.btn_previous = QPushButton("Previous")
        self.btn_previous.setToolTip("Previous match (Shift+Enter)")
        self.btn_previous.clicked.connect(self.find_previous)
        self.btn_next = QPushButton("Next")
        self.btn_next.setToolTip("Next match (Enter)")
        self.btn_next.clicked.connect(self.find_next)
        self.chk_case = QCheckBox("Match case")
        self.chk_case.toggled.connect(lambda _c: self.search())
        self.lbl_count = QLabel("")
        self.lbl_count.setMinimumWidth(90)
        btn_close = QPushButton("Close")
        btn_close.setToolTip("Close the find bar (Esc)")
        btn_close.clicked.connect(self.close_bar)
        for widget in (self.btn_previous, self.btn_next, self.chk_case,
                       self.lbl_count, btn_close):
            layout.addWidget(widget)
        self.hide()
        editor.setContextMenuPolicy(Qt.CustomContextMenu)
        editor.customContextMenuRequested.connect(self.show_menu)
        editor.textChanged.connect(self.on_text_changed)
        shortcut = QShortcut(QKeySequence.Find, editor)
        shortcut.setContext(Qt.WidgetShortcut)
        shortcut.activated.connect(self.open_bar)

    def build_menu(self):
        menu = self.editor.createStandardContextMenu()
        menu.addSeparator()
        action = menu.addAction("Find...", self.open_bar)
        action.setShortcut(QKeySequence.Find)
        return menu

    def show_menu(self, pos):
        menu = self.build_menu()
        menu.exec(self.editor.viewport().mapToGlobal(pos))
        menu.deleteLater()

    def open_bar(self):
        """Show the bar; the text selected in the view is searched."""
        selected = self.editor.textCursor().selectedText()
        self.show()
        if selected and "\u2029" not in selected:
            self.edit.setText(selected)
        else:
            self.search()
        self.edit.setFocus()
        self.edit.selectAll()

    def close_bar(self):
        self.hide()
        self.matches, self.current = [], -1
        self.editor.setExtraSelections([])
        self.editor.setFocus()

    def eventFilter(self, obj, event):
        if obj is self.edit and event.type() == QEvent.KeyPress:
            if event.key() in (Qt.Key_Return, Qt.Key_Enter):
                if event.modifiers() & Qt.ShiftModifier:
                    self.find_previous()
                else:
                    self.find_next()
                return True
            if event.key() == Qt.Key_Escape:
                self.close_bar()
                return True
        return super().eventFilter(obj, event)

    def on_text_changed(self):
        # A new file in the view: the matches of the new text
        if not self.isHidden():
            self.search(from_start=True)

    def find_matches(self, text):
        flags = QTextDocument.FindFlag(0)
        if self.chk_case.isChecked():
            flags |= QTextDocument.FindCaseSensitively
        document = self.editor.document()
        matches = []
        cursor = document.find(text, 0, flags)
        while not cursor.isNull() and len(matches) < self.MAX_MATCHES:
            matches.append((cursor.selectionStart(), cursor.selectionEnd()))
            cursor = document.find(text, cursor, flags)
        return matches

    def search(self, from_start=False):
        """Find all the matches; go to the first one from the cursor."""
        text = self.edit.text()
        self.matches = self.find_matches(text) if text else []
        if not self.matches:
            self.current = -1
            self.show_matches()
            return
        start = 0 if from_start else \
            self.editor.textCursor().selectionStart()
        self.current = next((i for i, (s, _e) in enumerate(self.matches)
                             if s >= start), 0)
        self.show_matches()

    def find_next(self):
        self.step(1)

    def find_previous(self):
        self.step(-1)

    def step(self, direction):
        if not self.matches:
            self.search()
            if not self.matches:
                return
        self.current = (self.current + direction) % len(self.matches)
        self.show_matches()

    def show_matches(self):
        text = self.edit.text()
        selections = []
        for i, (start, end) in enumerate(self.matches):
            selection = QTextEdit.ExtraSelection()
            cursor = QTextCursor(self.editor.document())
            cursor.setPosition(start)
            cursor.setPosition(end, QTextCursor.KeepAnchor)
            selection.cursor = cursor
            selection.format.setBackground(
                self.CURRENT_COLOR if i == self.current else self.ALL_COLOR)
            selections.append(selection)
        self.editor.setExtraSelections(selections)
        if self.current >= 0:
            start, end = self.matches[self.current]
            cursor = self.editor.textCursor()
            cursor.setPosition(start)
            cursor.setPosition(end, QTextCursor.KeepAnchor)
            self.editor.setTextCursor(cursor)
            self.editor.ensureCursorVisible()
            more = "+" if len(self.matches) >= self.MAX_MATCHES else ""
            self.lbl_count.setText(
                f"{self.current + 1} of {len(self.matches)}{more}")
        else:
            self.lbl_count.setText("Not found" if text else "")
        for button in (self.btn_previous, self.btn_next):
            button.setEnabled(bool(self.matches))


# ---------------------------------------------------------------------------
# Base tab: widget and plot helpers
# ---------------------------------------------------------------------------

class BaseTab(QWidget):
    """Widget and plot helpers shared by the tabs."""

    def __init__(self):
        super().__init__()
        self.status_func = None
        self.cursor_func = None
        self.glws = []
        self.plots = []
        self.image_items = []
        self.worker = None
        self.dialog = None
        self.closing = False

    def set_status(self, text):
        if self.status_func is not None:
            self.status_func(" ".join(str(text).split()))

    @staticmethod
    def make_label(text, tip=None):
        label = QLabel(text)
        if tip:
            label.setToolTip(tip)
        return label

    @staticmethod
    def make_button(text, callback, tip=None):
        button = QPushButton(text)
        button.setFixedHeight(util.BTN_H)
        button.clicked.connect(lambda: callback())
        if tip:
            button.setToolTip(tip)
        return button

    @staticmethod
    def input_button_width():
        """One width for the buttons (and HDF key lists) of the input
        frames of all viewers: the longest label, or a typical HDF key."""
        metrics = QFontMetrics(QApplication.font())
        labels = ("Folder...", "File...", "Files...", "Folders...",
                  "Load data", "Load flat", "Clear", "Create grid")
        return max([metrics.horizontalAdvance(text) + 20 for text in labels]
                   + [metrics.horizontalAdvance("entry/data") + 30])

    @staticmethod
    def make_input_button(text, callback, tip=None):
        """Normal-style input-frame button of the shared width."""
        button = BaseTab.make_button(text, callback, tip)
        button.setFixedWidth(BaseTab.input_button_width())
        return button

    @staticmethod
    def make_line_edit(default="", width=None, tip=None):
        edit = QLineEdit(str(default))
        if width is not None:
            edit.setFixedWidth(width)
        if tip:
            edit.setToolTip(tip)
        return edit

    @staticmethod
    def make_combo(items, current=None, tip=None, editable=False):
        combo = QComboBox()
        combo.addItems([str(v) for v in items])
        combo.setEditable(editable)
        if current is not None:
            combo.setCurrentText(str(current))
        if tip:
            combo.setToolTip(tip)
        return combo

    @staticmethod
    def make_grid(parent=None):
        grid = QGridLayout(parent) if parent is not None else QGridLayout()
        grid.setContentsMargins(util.UI_MARGIN_M, util.UI_MARGIN_L,
                                util.UI_MARGIN_M, util.UI_MARGIN_M)
        grid.setHorizontalSpacing(util.UI_SPACING_L)
        grid.setVerticalSpacing(util.UI_SPACING_ML)
        return grid

    def make_group(self, panel, title):
        group = QGroupBox(title)
        grid = self.make_grid(group)
        grid.setColumnMinimumWidth(0, util.FORM_LABEL_W)
        grid.setColumnStretch(1, 1)
        panel.addWidget(group)
        return grid

    def add_entry(self, grid, row, label, default, tip=None):
        grid.addWidget(self.make_label(label, tip), row, 0)
        edit = self.make_line_edit(default, tip=tip)
        grid.addWidget(edit, row, 1)
        return edit

    def add_combo(self, grid, row, label, items, current=None, tip=None,
                  editable=False):
        grid.addWidget(self.make_label(label, tip), row, 0)
        combo = self.make_combo(items, current, tip, editable)
        grid.addWidget(combo, row, 1)
        return combo

    @staticmethod
    def add_check(grid, row, label, default, tip=None):
        check = QCheckBox(label)
        check.setChecked(bool(default))
        if tip:
            check.setToolTip(tip)
        grid.addWidget(check, row, 0, 1, 2)
        return check

    def add_buttons(self, grid, row, buttons):
        """A row of equally sized buttons spanning the two columns."""
        widget = QWidget()
        hbox = QHBoxLayout(widget)
        hbox.setContentsMargins(0, 0, 0, 0)
        hbox.setSpacing(util.UI_SPACING_ML)
        result = []
        for text, callback in buttons:
            button = self.make_button(text, callback)
            hbox.addWidget(button, 1)
            result.append(button)
        grid.addWidget(widget, row, 0, 1, 2)
        return result

    @staticmethod
    def make_sub_grid():
        """Widget with a two-column grid (rows at the top), aligned with the
        parent group grid."""
        widget = QWidget()
        grid = QGridLayout(widget)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(util.UI_SPACING_L)
        grid.setVerticalSpacing(util.UI_SPACING_ML)
        grid.setColumnMinimumWidth(0, util.FORM_LABEL_W)
        grid.setColumnStretch(1, 1)
        grid.setAlignment(Qt.AlignTop)
        return widget, grid

    def make_page(self, stack):
        """Page of a stacked widget with a two-column grid."""
        page, grid = self.make_sub_grid()
        stack.addWidget(page)
        return grid

    def make_left_panel(self, layout, width=util.LEFT_PANEL_W):
        """Scrollable panel of parameter groups on the left side."""
        scroll = QScrollArea()
        scroll.setObjectName("ParamPanel")
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(width + 24)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        content = QWidget()
        panel = QVBoxLayout(content)
        panel.setContentsMargins(0, 0, util.UI_MARGIN_M, 0)
        panel.setSpacing(util.UI_SPACING_L)
        scroll.setWidget(content)
        layout.addWidget(scroll, 0)
        # Once built (the frames below the panel too): one label column
        self.left_column = layout
        QTimer.singleShot(0, self.align_left_panel)
        return panel

    def align_left_panel(self):
        """The labels of the first column of all the frames of the left
        panel (and of the frames below it) as wide as the longest one, so
        that the fields of all the frames start at the same x."""
        layout = getattr(self, "left_column", None)
        if layout is None:
            return
        roots = []
        try:
            count = layout.count()
        except RuntimeError:  # the tab was deleted before the timer
            return
        for index in range(count):
            widget = layout.itemAt(index).widget()
            if isinstance(widget, QScrollArea):
                widget = widget.widget()
            if widget is not None:
                roots.append(widget)
        grids, labels = [], []
        for root in roots:
            for grid in root.findChildren(QGridLayout):
                found = []
                for row in range(grid.rowCount()):
                    item = grid.itemAtPosition(row, 0)
                    widget = item.widget() if item is not None else None
                    if not isinstance(widget, QLabel) or \
                            type(widget).__name__ == "SampleLabel":
                        continue
                    _r, _c, _rs, span = grid.getItemPosition(
                        grid.indexOf(widget))
                    if span == 1:
                        found.append(widget)
                if found:
                    grids.append(grid)
                    labels += found
        if not labels:
            return
        width = max(label.sizeHint().width() for label in labels)
        for label in labels:
            label.setFixedWidth(width)
        for grid in grids:
            grid.setColumnMinimumWidth(0, width)

    @staticmethod
    def get_value(widget, name, dtype=float, allow_none=False):
        text = widget.currentText() if isinstance(widget, QComboBox) \
            else widget.text()
        return util.to_number(text, name, dtype, allow_none)

    def unify_widget_heights(self):
        for cls in (QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QCheckBox):
            for widget in self.findChildren(cls):
                if isinstance(widget.parent(), (QComboBox,
                                                QAbstractSpinBox)):
                    continue
                widget.setFixedHeight(util.BTN_H)

    # Plot helpers
    def make_plot_widget(self):
        glw = pg.GraphicsLayoutWidget()
        glw.setBackground(sel_theme["PG_BG"])
        glw.ci.setContentsMargins(util.UI_SPACING_S, util.UI_SPACING_S,
                                  util.UI_SPACING_S, util.UI_SPACING_S)
        glw.ci.setSpacing(util.UI_SPACING_M)
        glw.scene().sigMouseMoved.connect(
            lambda pos, scene=glw.scene(): self.on_plot_hover(scene, pos))
        self.glws.append(glw)
        return glw

    def add_plot(self, glw, row, col, title="", xlabel="", ylabel="",
                 image=False, colspan=1):
        plot = glw.addPlot(row=row, col=col, colspan=colspan)
        for column in range(col, col + colspan):
            glw.ci.layout.setColumnStretchFactor(column, 1)
        plot.setPreferredWidth(1)
        self.set_plot_tick_font(plot)
        if image:
            plot.invertY(True)
            plot.getViewBox().setDefaultPadding(0)
            item = pg.ImageItem()
            plot.addItem(item)
            self.image_items.append(item)
            plot.image_item = item
        else:
            plot.showGrid(x=True, y=True, alpha=0.3)
        self.set_title(plot, title)
        if xlabel:
            self.set_label(plot, "bottom", xlabel)
        if ylabel:
            self.set_label(plot, "left", ylabel)
        self.plots.append(plot)
        return plot

    @staticmethod
    def set_plot_tick_font(plot):
        font = QFont(QApplication.font())
        font.setPointSize(util.PLOT_FONT_SIZE)
        for name in ("left", "bottom"):
            plot.getAxis(name).setTickFont(font)

    @staticmethod
    def set_title(plot, text):
        # An empty title still reserves a 30-px row; None hides it
        plot.setTitle(text or None, size=f"{util.PLOT_TITLE_SIZE}pt",
                      color=sel_theme["PG_FG"])

    @staticmethod
    def set_label(plot, axis, text):
        plot.setLabel(axis, text, color=sel_theme["PG_FG"],
                      **{"font-size": f"{util.PLOT_FONT_SIZE}pt"})

    def show_image(self, plot, mat, rect=None, auto_range=False):
        """Show a 2D array with the shared display settings;
        rect = (x0, y0, width, height) in data units."""
        item = plot.image_item
        item.raw_data = mat
        item.display_rect = rect
        self.render_image(item)
        if auto_range:
            plot.enableAutoRange()

    @staticmethod
    def render_image(item):
        mat = item.raw_data
        data = util.log_scale(mat) if display["scale"] == "log" \
            else np.asarray(mat, np.float32)
        limits = getattr(item, "contrast_levels", None)
        vmin, vmax = limits if limits is not None else \
            util.get_levels(data, display["pmin"], display["pmax"])
        if display["scale"] in ("sigmoid", "asinh"):
            data = util.contrast_scale(data, vmin, vmax, display["scale"])
            vmin, vmax = 0, 1
        item.setImage(data, levels=(vmin, vmax), autoLevels=False)
        item.setLookupTable(get_colormap(display["cmap"]).getLookupTable(
            nPts=256))
        height, width = data.shape
        rect = item.display_rect or (-0.5, -0.5, width, height)
        item.setRect(QRectF(*rect))
        view_box = item.getViewBox()
        if view_box is not None:
            if display["aspect"] == "equal":
                # Square image pixels, also when the x-axis is scaled
                ratio = (rect[3] / height) / (rect[2] / width)
                view_box.setAspectLocked(True, ratio)
            else:
                view_box.setAspectLocked(False)

    def apply_display_settings(self, auto_range=False):
        """Redraw the shown images with the shared display settings."""
        for plot in self.plots:
            item = getattr(plot, "image_item", None)
            if getattr(item, "raw_data", None) is None:
                continue
            self.render_image(item)
            if auto_range:
                plot.enableAutoRange()

    @staticmethod
    def make_histogram(orientation):
        histogram = pg.HistogramLUTWidget(
            orientation=orientation,
            gradientPosition="bottom" if orientation == "horizontal" else "right")
        histogram.setBackground(sel_theme["PG_BG"])
        histogram.item.gradient.hide()
        font = QFont(QApplication.font())
        font.setPointSize(util.PLOT_FONT_SIZE)
        histogram.item.axis.setTickFont(font)
        histogram.item.axis.setPen(pg.mkPen(sel_theme["PG_FG"]))
        histogram.item.axis.setTextPen(pg.mkPen(sel_theme["PG_FG"]))
        return histogram

    @staticmethod
    def make_line(plot, angle, color, width=1.0):
        line = pg.InfiniteLine(angle=angle, movable=False,
                               pen=pg.mkPen(color, width=width))
        line.setZValue(10)
        plot.addItem(line)
        line.hide()
        return line

    @staticmethod
    def make_span(plot, color=util.COLORS["yellow"]):
        qcolor = QColor(color)
        qcolor.setAlpha(70)
        span = pg.LinearRegionItem(movable=False, brush=qcolor,
                                   pen=pg.mkPen(None))
        span.setZValue(9)
        plot.addItem(span)
        span.hide()
        return span

    def connect_click(self, glw, plots, callback):
        """Call callback(plot, point, double) on a left click (not drag)."""
        def on_click(event):
            if event.button() != Qt.LeftButton:
                return
            pos = event.scenePos()
            for plot in plots:
                if plot.scene() is not glw.scene() or not plot.isVisible():
                    continue
                if plot.vb.sceneBoundingRect().contains(pos):
                    try:
                        callback(plot, plot.vb.mapSceneToView(pos), event.double())
                    except Exception as error:
                        self.set_status(f"Error: {error}")
                    return

        glw.scene().sigMouseClicked.connect(on_click)

    def on_plot_hover(self, scene, pos):
        if self.cursor_func is None:
            return
        for plot in self.plots:
            if plot.scene() is not scene \
                    or not plot.vb.sceneBoundingRect().contains(pos):
                continue
            point = plot.vb.mapSceneToView(pos)
            text = f"x={point.x():.5g}  y={point.y():.5g}"
            item = getattr(plot, "image_item", None)
            mat = getattr(item, "raw_data", None) if item else None
            if mat is not None:
                pixel = item.mapFromScene(pos)
                row, col = int(np.floor(pixel.y())), int(np.floor(pixel.x()))
                if 0 <= row < mat.shape[0] and 0 <= col < mat.shape[1]:
                    text += f"  value={float(mat[row, col]):.5g}"
            self.cursor_func(text)
            return
        self.cursor_func("")

    def refresh_plot_theme(self):
        fg = sel_theme["PG_FG"]
        histogram = getattr(self, "histogram", None)
        if histogram is not None:
            histogram.setBackground(sel_theme["PG_BG"])
            histogram.item.axis.setPen(pg.mkPen(fg))
            histogram.item.axis.setTextPen(pg.mkPen(fg))
            legend = getattr(self, "histogram_legend", None)
            if legend is not None:
                legend.setLabelTextColor(fg)
        for glw in self.glws:
            glw.setBackground(sel_theme["PG_BG"])
        for plot in self.plots:
            if plot.legend is not None:
                plot.legend.setLabelTextColor(fg)
            for name in ("left", "bottom"):
                axis = plot.getAxis(name)
                axis.setPen(fg)
                axis.setTextPen(fg)
                if axis.labelText:
                    self.set_label(plot, name, axis.labelText)
            self.set_title(plot, plot.titleLabel.text)


# ---------------------------------------------------------------------------
# Data browser
# ---------------------------------------------------------------------------

class BrowserTabUI(BaseTab):
    """Folder tree, file list and preview of the selected file."""

    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(util.UI_MARGIN_M, util.UI_MARGIN_M,
                                  util.UI_MARGIN_M, util.UI_MARGIN_M)
        layout.setSpacing(util.UI_SPACING_L)

        # Input base (the folder tree) | output base (of all the runs)
        header = QHBoxLayout()
        self.lbl_base_folder = QLabel("")
        self.lbl_base_folder.setObjectName("HeaderPathLabel")
        self.lbl_base_folder.setTextInteractionFlags(Qt.TextSelectableByMouse)
        btn_select = self.make_button("Select base",
                                      self.select_base_folder,
                                      "Select the base folder of the tree "
                                      "(the input data).")
        btn_refresh = self.make_button("Refresh", self.refresh_tree,
                                       "Reload the folder tree.")
        self.btn_rule = self.make_button(
            "Set rule", self.edit_read_rule,
            "Set rule on how to read tomography, angles, flat-field, "
            "dark-field from hdf file.")
        self.btn_output_base = self.make_button(
            "Output base", self.select_output_base,
            "Select the base output folder of all the runs, of the "
            "processing tabs and of the Workflow manager's jobs "
            "(<base>/<name of the data folder>/<workflow>_###; the job "
            "lists in <base>/job_manager): the only place to set it. For "
            "Slurm jobs, it must be on a file system shared with the "
            "cluster, at the same path.")
        self.lbl_output_base = QLabel("")
        self.lbl_output_base.setObjectName("HeaderPathLabel")
        self.lbl_output_base.setTextInteractionFlags(
            Qt.TextSelectableByMouse)
        # Equal halves: long paths are cut, in full in their tooltips
        for label in (self.lbl_base_folder, self.lbl_output_base):
            label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.header_buttons = (btn_select, btn_refresh, self.btn_rule,
                               self.btn_output_base)
        header.setSpacing(util.UI_SPACING_ML)
        header.addWidget(btn_select)
        header.addWidget(btn_refresh)
        header.addWidget(self.btn_rule)
        header.addWidget(QLabel("Input base:"))
        header.addWidget(self.lbl_base_folder, 1)
        header.addSpacing(util.UI_SPACING_L)
        header.addWidget(self.btn_output_base)
        header.addWidget(QLabel("Output base:"))
        header.addWidget(self.lbl_output_base, 1)
        layout.addLayout(header)

        splitter = QSplitter(Qt.Horizontal)
        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setMinimumWidth(util.TREE_MIN_W)
        # Column as wide as its content: horizontal scroll bar for deep trees
        self.tree.header().setStretchLastSection(False)
        self.tree.header().setSectionResizeMode(
            0, QHeaderView.ResizeToContents)
        self.tree.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.tree.itemExpanded.connect(self.on_tree_expand)
        self.tree.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.tree.setToolTip("Right-click a folder to use it in the "
                             "processing tabs (folder of tif files), or "
                             "to manage it.")
        self.tree.itemSelectionChanged.connect(self.on_folder_select)
        self.tree.setContextMenuPolicy(Qt.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(
            self.on_tree_context_menu)
        splitter.addWidget(self.tree)

        self.list_files = QListWidget()
        self.list_files.setMinimumWidth(util.TREE_MIN_W)
        self.list_files.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.list_files.setToolTip("Double-click an HDF file to show its "
                                   "content. Right-click a file to use it "
                                   "in the processing tabs.")
        self.list_files.itemSelectionChanged.connect(
            self.on_file_select_change)
        self.list_files.itemDoubleClicked.connect(self.on_file_double_click)
        self.list_files.setContextMenuPolicy(Qt.CustomContextMenu)
        self.list_files.customContextMenuRequested.connect(
            self.on_file_context_menu)
        splitter.addWidget(self.list_files)

        # Preview: info, text, image, HDF
        self.preview = QStackedWidget()
        self.lbl_preview_info = QLabel("Select a file to preview it.")
        self.lbl_preview_info.setAlignment(Qt.AlignCenter)
        self.lbl_preview_info.setWordWrap(True)
        self.preview.addWidget(self.lbl_preview_info)
        self.text_preview = QPlainTextEdit()
        self.text_preview.setReadOnly(True)
        self.text_preview.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.text_preview.setToolTip("Right-click (or Ctrl+F) to find a "
                                     "text in the file.")
        text_page = QWidget()
        text_layout = QVBoxLayout(text_page)
        text_layout.setContentsMargins(0, 0, 0, 0)
        text_layout.setSpacing(util.UI_SPACING_M)
        self.text_find = TextFindBar(self.text_preview)
        text_layout.addWidget(self.text_find)
        text_layout.addWidget(self.text_preview, 1)
        self.preview.addWidget(text_page)
        image_page = QWidget()
        image_layout = QVBoxLayout(image_page)
        image_layout.setContentsMargins(0, 0, 0, 0)
        image_layout.setSpacing(util.UI_SPACING_M)
        hdf_row = QHBoxLayout()
        key_tip = "Numeric dataset of the HDF file to preview."
        self.lbl_hdf_key = self.make_label("Dataset", key_tip)
        self.combo_preview_key = self.make_combo([], tip=key_tip)
        self.combo_preview_key.currentIndexChanged.connect(
            lambda _i: self.on_preview_key_changed())
        self.btn_hdf_content = self.make_button(
            "Content...", self.show_hdf_content,
            "Show the full content of the HDF file (or double-click the "
            "file).")
        self.btn_profile = self.make_button(
            "Line profile", lambda: self.show_tool("profile"),
            "Intensity profile of a row (click the image) or a column "
            "(double-click) of the shown image.")
        self.btn_histogram = self.make_button(
            "Histogram", lambda: self.show_tool("histogram"),
            "Histogram of the shown image; drag its limits to adjust the "
            "contrast.")
        self.btn_flat = self.make_button(
            "Flat-field...", lambda: self.show_tool("flat"),
            "Load a flat field (and a dark field) and apply flat-field "
            "correction to the shown images.")
        buttons = (self.btn_hdf_content, self.btn_profile,
                   self.btn_histogram, self.btn_flat)
        # One width and spacing for the buttons of the header and of the
        # preview: their columns line up on the right
        metrics = QFontMetrics(QApplication.font())
        width = max(metrics.horizontalAdvance(b.text())
                    for b in buttons + self.header_buttons) + 28
        # The header's buttons: one (smaller) width of their own
        header_width = max(metrics.horizontalAdvance(b.text())
                           for b in self.header_buttons) + 14
        for button in self.header_buttons:
            button.setFixedWidth(header_width)
        hdf_row.setSpacing(util.UI_SPACING_ML)
        hdf_row.addWidget(self.lbl_hdf_key)
        hdf_row.addWidget(self.combo_preview_key, 1)
        hdf_row.addStretch(0)
        for button in buttons:
            button.setFixedWidth(width)
            hdf_row.addWidget(button)
        image_layout.addLayout(hdf_row)
        # Image plot for 2D data, line plot for 1D data
        self.plot_stack = QStackedWidget()
        glw = self.make_plot_widget()
        self.p_preview = self.add_plot(glw, 0, 0, image=True)
        # Marker of the profile, drawn across the image only
        self.profile_line = pg.PlotDataItem(
            pen=pg.mkPen(util.COLORS["lime"], width=1.0))
        self.profile_line.setZValue(10)
        self.p_preview.addItem(self.profile_line, ignoreBounds=True)
        self.profile_line.hide()
        self.connect_click(glw, [self.p_preview], self.on_preview_click)
        self.plot_stack.addWidget(glw)
        glw_line = self.make_plot_widget()
        self.p_preview_line = self.add_plot(glw_line, 0, 0, "", "Index",
                                            "Value")
        self.p_preview_line.setClipToView(True)
        self.p_preview_line.setDownsampling(auto=True, mode="peak")
        self.plot_stack.addWidget(glw_line)
        image_layout.addWidget(self.plot_stack, 1)
        # Rows of (axis, index slider): 1 for 3D datasets and folders of
        # images, 2 for 4D datasets
        axis_tip = "Axis of the dataset to slice along."
        self.slice_rows = []
        for num in range(2):
            row = QWidget()
            hbox = QHBoxLayout(row)
            hbox.setContentsMargins(0, 0, 0, 0)
            hbox.setSpacing(util.UI_SPACING_L)
            label = self.make_label(f"Axis {num + 1}", axis_tip)
            combo = self.make_combo([], tip=axis_tip)
            combo.setFixedWidth(util.SMALL_ENTRY_W)
            combo.currentIndexChanged.connect(
                lambda _i, n=num: self.on_preview_axis_changed(n))
            slider = SliderRow("Index")
            slider.label.setMinimumWidth(util.SMALL_ENTRY_W)
            slider.valueChanged.connect(lambda _v: self.slice_timer.start())
            hbox.addWidget(label)
            hbox.addWidget(combo)
            hbox.addWidget(slider, 1)
            row.hide()
            image_layout.addWidget(row)
            self.slice_rows.append((row, label, combo, slider))
        self.slice_timer = QTimer(self)
        self.slice_timer.setSingleShot(True)
        self.slice_timer.setInterval(util.SLICE_UPDATE_DELAY_MS)
        self.slice_timer.timeout.connect(self.update_preview_slice)
        self.preview.addWidget(image_page)
        splitter.addWidget(self.preview)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 1)
        splitter.setStretchFactor(2, 3)
        # Same initial width for the folder tree and the file list
        splitter.setSizes([1000, 1000, 4500])
        layout.addWidget(splitter, 1)
        self.build_tool_windows()
        self.unify_widget_heights()

    def build_tool_windows(self):
        """Line profile, histogram and flat-field windows of the shown
        image."""
        self.profile_dialog = QDialog(self)
        self.profile_dialog.setWindowTitle("Line profile")
        profile_layout = QVBoxLayout(self.profile_dialog)
        self.lbl_profile = QLabel("Click the image for a row; double-click "
                                  "for a column.")
        profile_layout.addWidget(self.lbl_profile)
        profile_glw = self.make_plot_widget()
        self.p_profile = self.add_plot(profile_glw, 0, 0, xlabel="X (pixel)",
                                       ylabel="Intensity")
        # No margin around the profile data
        self.p_profile.getViewBox().setDefaultPadding(0)
        self.profile_curve = self.p_profile.plot(
            pen=pg.mkPen(util.COLORS["blue"], width=1.0))
        profile_layout.addWidget(profile_glw, 1)

        self.histogram_dialog = QDialog(self)
        self.histogram_dialog.setWindowTitle("Histogram")
        histogram_layout = QVBoxLayout(self.histogram_dialog)
        self.histogram = self.make_histogram("horizontal")
        # Fill the window height instead of pyqtgraph's 152-px cap
        self.histogram.item.vb.setMaximumHeight(16777215)
        self.histogram.setEnabled(False)
        self.histogram_image = pg.ImageItem()
        self.histogram.item.setImageItem(self.histogram_image)
        self.histogram.item.plot.setPen(pg.mkPen(util.COLORS["blue"]))
        histogram_layout.addWidget(self.histogram, 1)
        self.histogram.item.sigLevelsChanged.connect(
            lambda _item: self.on_histogram_levels_changed())

        self.flat_dialog = QDialog(self)
        self.flat_dialog.setWindowTitle("Flat-field correction")
        flat_layout = QVBoxLayout(self.flat_dialog)
        flat_layout.setContentsMargins(util.UI_MARGIN_L, util.UI_MARGIN_L,
                                       util.UI_MARGIN_L, util.UI_MARGIN_L)
        flat_layout.setSpacing(util.UI_SPACING_L)
        path_tip = ("Flat-field images: an HDF file (2D or 3D dataset), a "
                    "tif file or a folder of tif files (averaged).")
        grid = self.make_group(flat_layout, "Flat field")
        grid.setColumnMinimumWidth(0, 0)
        grid.addWidget(self.make_label("Path", path_tip), 0, 0)
        self.edit_flat_path = self.make_line_edit(tip=path_tip)
        self.edit_flat_path.editingFinished.connect(self.on_flat_path_edited)
        self.btn_flat_folder = self.make_button(
            "Folder...", lambda: self.browse_flat(True),
            "Select a folder of tif files.")
        self.btn_flat_file = self.make_button(
            "File...", lambda: self.browse_flat(False),
            "Select an HDF or tif file.")
        width = max(QFontMetrics(QApplication.font()).horizontalAdvance(
            b.text()) for b in (self.btn_flat_folder, self.btn_flat_file)) + 24
        for button in (self.btn_flat_folder, self.btn_flat_file):
            button.setFixedWidth(width)
        grid.addWidget(self.edit_flat_path, 0, 1, 1, 3)
        grid.addWidget(make_button_row(self.btn_flat_folder,
                                       self.btn_flat_file), 0, 4)
        key_tip = "2D or 3D dataset of the flat-field images."
        grid.addWidget(self.make_label("HDF key", key_tip), 1, 0)
        self.combo_flat_key = self.make_combo([], tip=key_tip, editable=True)
        self.combo_flat_key.setEnabled(False)
        grid.addWidget(self.combo_flat_key, 1, 1, 1, 4)
        ratio_tip = ("Ratio between the exposure times of the projections "
                     "and the flat field.")
        grid.addWidget(self.make_label("Ratio", ratio_tip), 2, 0)
        self.edit_flat_ratio = self.make_line_edit("1.0", tip=ratio_tip)
        grid.addWidget(self.edit_flat_ratio, 2, 1)
        avg_tip = "Averaging of the flat-field images."
        grid.addWidget(self.make_label("Averaging", avg_tip), 2, 2)
        self.combo_flat_avg = self.make_combo(util.REF_AVERAGES, tip=avg_tip)
        grid.addWidget(self.combo_flat_avg, 2, 3, 1, 2)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(3, 1)

        # "Flat-field corrected" while the correction is applied
        self.lbl_flat_info = QLabel("")
        self.lbl_flat_info.hide()
        flat_layout.addWidget(self.lbl_flat_info)
        self.btn_flat_apply = self.make_button(
            "Load and apply", self.apply_flat_field,
            "Load and average the flat field, then correct the shown images "
            "(image / (ratio x flat), algotom flat_field_correction without "
            "dark field). Projections use the whole flat field; sinograms "
            "(HDF data sliced along axis 1) use its row.")
        self.btn_flat_remove = self.make_button(
            "Show raw", self.remove_flat_field,
            "Stop correcting the shown images (the flat field stays loaded).")
        flat_layout.addWidget(make_button_row(self.btn_flat_apply,
                                              self.btn_flat_remove))
        for dialog in (self.profile_dialog, self.histogram_dialog,
                       self.flat_dialog):
            dialog.setSizeGripEnabled(False)

    def show_tool(self, name):
        dialog = {"profile": self.profile_dialog,
                  "histogram": self.histogram_dialog,
                  "flat": self.flat_dialog}[name]
        if not dialog.isVisible():
            # Sized from the main window height
            geometry = self.window().geometry()
            height = round(geometry.height() * (0.4 if name == "flat"
                                                else 0.5))
            # Width:height = 3:1 (half the height of a 3:2 window); the
            # histogram is 2/3 of that height, the flat-field dialog fits
            # its content
            width = round(height * 1.5)
            if name == "flat":
                height = dialog.sizeHint().height()
            elif name == "histogram":
                height = round(height / 3)
            else:
                height //= 2
            dialog.resize(width, height)
            dialog.move(geometry.center() - dialog.rect().center())
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()
        if name == "profile":
            self.update_profile()
        elif name == "histogram":
            self.update_histogram()

    def set_flat_info(self, text):
        """Flat-field state under the frame; the dialog height follows."""
        self.lbl_flat_info.setText(text)
        self.lbl_flat_info.setVisible(bool(text))
        self.flat_dialog.layout().activate()
        self.flat_dialog.resize(self.flat_dialog.width(),
                                self.flat_dialog.sizeHint().height())

    def show_preview_page(self, name):
        pages = {"info": 0, "text": 1, "image": 2}
        self.preview.setCurrentIndex(pages[name])

    def set_hdf_controls_visible(self, visible):
        for widget in (self.lbl_hdf_key, self.combo_preview_key,
                       self.btn_hdf_content):
            widget.setVisible(visible)

    def show_plot_page(self, line):
        self.plot_stack.setCurrentIndex(1 if line else 0)

    def setup_slice_row(self, num, label, size, index=0, show_axis=False):
        """Slider of row 'num' over 'size' images. Without the axis combo,
        the row is shown only if there are several images."""
        row, lbl_axis, combo, slider = self.slice_rows[num]
        lbl_axis.setVisible(show_axis)
        combo.setVisible(show_axis)
        slider.label.setText(label)
        slider.set_range(size - 1)
        slider.set_value(index, notify=False)
        row.setVisible(show_axis or size > 1)

    def hide_slice_rows(self, start=0):
        for row, _, _, _ in self.slice_rows[start:]:
            row.hide()


class HdfContentWindow(QWidget):
    """HDF viewer: the file hierarchy on the left and brief
    information on the selected item on the right. Double-click a 1D
    dataset to show it as a table, a 2D+ dataset to preview it in the
    browser."""

    datasetActivated = Signal(str, str)

    def __init__(self, parent, file_path, nodes):
        super().__init__(parent, Qt.Window)
        self.setAttribute(Qt.WA_DeleteOnClose)
        # Without a styled background, a QWidget window is painted black
        self.setObjectName("HdfContentWindow")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setWindowTitle(f"HDF Viewer: {file_path}")
        place_window(self, parent.window(), util.TEXT_WIN_RATIO)
        self.file_path = file_path
        self.tables = []
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)
        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(False)
        splitter.setHandleWidth(0)
        self.tree = QTreeWidget()
        self.tree.setHeaderLabel("HDF File Hierarchy")
        self.tree.setIndentation(10)
        self.tree.setUniformRowHeights(True)
        self.tree.setToolTip("Double-click a 1D dataset to show it as a "
                             "table, a 2D or larger dataset to preview it "
                             "in the Data browser.")
        self.tree.itemSelectionChanged.connect(self.on_select)
        self.tree.itemDoubleClicked.connect(self.on_double_click)
        splitter.addWidget(self.tree)
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(0)
        right_layout.addWidget(QLabel("Brief Information"), 0)
        self.text_info = QTextEdit()
        self.text_info.setReadOnly(True)
        self.text_info.setLineWrapMode(QTextEdit.NoWrap)
        right_layout.addWidget(self.text_info, 1)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 9)
        splitter.setStretchFactor(1, 8)
        layout.addWidget(splitter, 1)
        self.populate(nodes)

    def populate(self, nodes):
        items = {}
        for path, kind, shape, dtype, link in nodes:
            parent = items.get(path.rpartition("/")[0], self.tree)
            item = QTreeWidgetItem(parent, [path.rpartition("/")[2]])
            item.setData(0, Qt.UserRole, path)
            item.setData(0, Qt.UserRole + 1, (kind, shape, dtype))
            if kind == "broken":
                item.setForeground(0, QColor(util.COLORS["red"]))
            if link:
                item.setToolTip(0, link)
            items[path] = item
        if len(nodes) <= 500:
            self.tree.expandAll()
        if self.tree.topLevelItemCount():
            self.tree.setCurrentItem(self.tree.topLevelItem(0))

    @staticmethod
    def tree_item_path(item):
        return item.data(0, Qt.UserRole)

    def on_select(self):
        items = self.tree.selectedItems()
        if not items:
            return
        path = items[0].data(0, Qt.UserRole)
        try:
            text = util.hdf_item_info(self.file_path, path)
        except Exception as error:
            text = f"HDF Path: /{path}\nCan't read the item: {error}"
        self.text_info.setPlainText(text)

    def on_double_click(self, item, _column):
        path = item.data(0, Qt.UserRole)
        kind, shape, _dtype = item.data(0, Qt.UserRole + 1)
        if kind != "dataset" or shape is None:
            return
        if len(shape) == 1:
            try:
                data = util.load_hdf_table(self.file_path, path)
            except Exception as error:
                QMessageBox.critical(self, "Error", str(error))
                return
            table = TableViewerWindow(
                self, f"{self.file_path} <> HDF-key: {path}", data)
            self.tables.append(table)
            table.destroyed.connect(
                lambda _obj=None, t=table: self.tables.remove(t)
                if t in self.tables else None)
            table.show()
        elif len(shape) >= 2:
            self.datasetActivated.emit(self.file_path, path)


def place_window(window, main, ratio):
    """Size a child window to ratio x the main window, centered on it."""
    width = int(main.width() * ratio)
    height = int(main.height() * ratio)
    center = main.frameGeometry().center()
    window.setGeometry(center.x() - width // 2, center.y() - height // 2,
                       width, height)


class NumpyTableModel(QAbstractTableModel):
    """Read-only table of a 1D/2D array (rows created on demand)."""

    def __init__(self, data, parent=None, columns=None):
        super().__init__(parent)
        self._data = np.asarray(data)
        if self._data.ndim == 1:
            self._data = self._data.reshape(-1, 1)
        self.columns = columns

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else int(self._data.shape[0])

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else int(self._data.shape[1])

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid():
            return None
        value = self._data[index.row(), index.column()]
        if role == Qt.DisplayRole:
            if isinstance(value, (float, np.floating)):
                return f"{float(value):.6g}"
            if isinstance(value, bytes):
                return value.decode("utf-8", "replace")
            return str(value)
        if role == Qt.UserRole:
            # Sort numbers by value, not as text
            if isinstance(value, (np.integer, np.floating, int, float)):
                return float(value)
            return str(value)
        if role == Qt.TextAlignmentRole:
            return Qt.AlignRight | Qt.AlignVCenter
        return None

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if role != Qt.DisplayRole:
            return None
        if orientation == Qt.Horizontal:
            if self.columns:
                return self.columns[section]
            return f"Col {section}"
        return f"Row {section}"


class ReadOnlyCellDelegate(QStyledItemDelegate):
    """Cells of a read-only table: long texts (paths) elided on the left;
    a click on the selected cell (or double-click) opens a read-only
    editor to see, select and copy the full text."""

    def initStyleOption(self, option, index):
        super().initStyleOption(option, index)
        option.textElideMode = Qt.ElideLeft

    def createEditor(self, parent, option, index):
        editor = QLineEdit(parent)
        editor.setReadOnly(True)
        editor.setFrame(False)
        return editor

    def setEditorData(self, editor, index):
        editor.setText(str(index.data() or ""))
        editor.selectAll()

    def setModelData(self, editor, model, index):
        pass


class SimpleTableWindow(QDialog):
    """Read-only table of a few rows (column names, values), as high as its
    content. With on_delete(rows), right-clicking rows offers to delete
    them (after confirmation). path_columns: stretched columns of paths
    (the window then has the given width). A click on a selected cell (or
    double-click) shows its full text to select and copy; right-click:
    Copy; Ctrl+C copies the current cell."""

    def __init__(self, parent, title, on_delete=None, path_columns=(),
                 width=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.on_delete = on_delete
        self.path_columns = tuple(path_columns)
        self.width_hint = width
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        self.table = QTableWidget()
        self.table.setEditTriggers(QAbstractItemView.DoubleClicked |
                                   QAbstractItemView.SelectedClicked |
                                   QAbstractItemView.EditKeyPressed)
        self.table.setItemDelegate(ReadOnlyCellDelegate(self.table))
        self.table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.table.setWordWrap(False)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().setDefaultAlignment(Qt.AlignCenter)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setContextMenuPolicy(Qt.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self.show_menu)
        copy = QShortcut(QKeySequence.Copy, self.table)
        copy.setContext(Qt.WidgetShortcut)
        copy.activated.connect(self.copy_current)
        layout.addWidget(self.table)

    def cell_text(self, row, col):
        item = self.table.item(row, col)
        return item.text() if item is not None else ""

    def copy_current(self):
        index = self.table.currentIndex()
        if index.isValid():
            QApplication.clipboard().setText(
                self.cell_text(index.row(), index.column()))

    def copy_rows(self, rows):
        QApplication.clipboard().setText("\n".join(
            "\t".join(self.cell_text(r, c)
                      for c in range(self.table.columnCount()))
            for r in rows))

    def selected_rows(self, pos=None):
        rows = sorted({index.row() for index in
                       self.table.selectionModel().selectedRows()})
        if pos is not None:
            row = self.table.rowAt(pos.y())
            if row >= 0 and row not in rows:
                # Right-click outside the selection: that row only
                self.table.selectRow(row)
                rows = [row]
        return rows

    def build_menu(self, pos):
        rows = self.selected_rows(pos)
        if not rows:
            return None
        menu = QMenu(self)
        row, col = self.table.rowAt(pos.y()), self.table.columnAt(pos.x())
        if row >= 0 and col >= 0:
            name = self.table.horizontalHeaderItem(col).text()
            text = self.cell_text(row, col)
            menu.addAction(f"Copy {name}").triggered.connect(
                lambda _c=False, t=text:
                QApplication.clipboard().setText(t))
        what = "row" if len(rows) == 1 else f"{len(rows)} rows"
        menu.addAction(f"Copy {what}").triggered.connect(
            lambda _c=False: self.copy_rows(rows))
        if self.on_delete is not None:
            menu.addSeparator()
            text = f"Delete row {rows[0] + 1}" if len(rows) == 1 else \
                f"Delete {len(rows)} rows"
            menu.addAction(text).triggered.connect(
                lambda _checked=False: self.delete_rows(rows))
        return menu

    def show_menu(self, pos):
        menu = self.build_menu(pos)
        if menu is not None:
            menu.exec(self.table.viewport().mapToGlobal(pos))
            menu.deleteLater()

    def delete_rows(self, rows, confirm=True):
        if confirm:
            what = f"row {rows[0] + 1}" if len(rows) == 1 else \
                f"these {len(rows)} rows"
            answer = QMessageBox.question(
                self, "Delete", f"Delete {what} from the list?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if answer != QMessageBox.Yes:
                return
        self.on_delete(rows)

    def set_rows(self, columns, rows):
        table = self.table
        table.clear()
        table.setColumnCount(len(columns))
        table.setRowCount(len(rows))
        table.setHorizontalHeaderLabels(list(columns))
        for row, values in enumerate(rows):
            for col, value in enumerate(values):
                item = QTableWidgetItem(value if isinstance(value, str)
                                        else f"{value:g}")
                if not isinstance(value, str):
                    item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                elif col in self.path_columns and value:
                    item.setToolTip(value)
                table.setItem(row, col, item)
        table.resizeColumnsToContents()
        table.resizeRowsToContents()
        frame = 2 * table.frameWidth()
        width = table.verticalHeader().sizeHint().width() + frame + sum(
            table.columnWidth(c) for c in range(table.columnCount()))
        height = table.horizontalHeader().sizeHint().height() + frame + sum(
            table.rowHeight(r) for r in range(table.rowCount()))
        margins = self.layout().contentsMargins()
        screen = self.screen().availableGeometry()
        if self.path_columns:
            # The paths share the width left by the other columns
            header = table.horizontalHeader()
            for col in range(table.columnCount()):
                header.setSectionResizeMode(
                    col, QHeaderView.Stretch if col in self.path_columns
                    else QHeaderView.ResizeToContents)
            if self.width_hint:
                width = self.width_hint - margins.left() - margins.right()
        self.resize(min(width + margins.left() + margins.right(),
                        int(0.9 * screen.width())),
                    min(height + margins.top() + margins.bottom(),
                        int(0.8 * screen.height())))


class TableViewerWindow(QWidget):
    """Table of a 1D/2D array: find, copy the selection,
    save as CSV."""

    def __init__(self, parent, title, data, columns=None):
        super().__init__(parent, Qt.Window)
        self.setAttribute(Qt.WA_DeleteOnClose)
        self.setObjectName("TableViewerWindow")
        self.columns = columns
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setWindowTitle(title)
        place_window(self, parent.window(), util.TEXT_WIN_RATIO)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)
        bar = QHBoxLayout()
        bar.setSpacing(4)
        self.edit_find = QLineEdit()
        self.edit_find.setPlaceholderText("Find\u2026")
        self.btn_copy = QPushButton("Copy Selection")
        self.btn_save = QPushButton("Save CSV")
        self.lbl_info = QLabel("")
        self.lbl_info.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        for widget in (self.edit_find, self.btn_copy, self.btn_save):
            widget.setFixedHeight(util.BTN_H)
        for button in (self.btn_copy, self.btn_save):
            button.setFixedWidth(QFontMetrics(QApplication.font())
                                 .horizontalAdvance("Copy Selection") + 24)
        bar.addWidget(self.edit_find, 1)
        bar.addWidget(self.btn_copy, 0)
        bar.addWidget(self.btn_save, 0)
        bar.addWidget(self.lbl_info, 0)
        layout.addLayout(bar, 0)
        self.view = QTableView()
        self.view.setAlternatingRowColors(True)
        self.view.setSelectionBehavior(QAbstractItemView.SelectItems)
        self.view.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.view.setSortingEnabled(True)
        self.view.setWordWrap(False)
        self.view.setCornerButtonEnabled(False)
        self.view.setHorizontalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.view.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
        header = self.view.horizontalHeader()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(QHeaderView.Interactive)
        header.setDefaultAlignment(Qt.AlignCenter)
        rows_header = self.view.verticalHeader()
        rows_header.setSectionResizeMode(QHeaderView.Fixed)
        rows_header.setDefaultSectionSize(22)
        layout.addWidget(self.view, 1)
        self.model = NumpyTableModel(data, self, columns)
        self.proxy = QSortFilterProxyModel(self)
        self.proxy.setSourceModel(self.model)
        self.proxy.setSortRole(Qt.UserRole)
        self.proxy.setFilterCaseSensitivity(Qt.CaseInsensitive)
        self.view.setModel(self.proxy)
        self.view.sortByColumn(-1, Qt.AscendingOrder)
        rows, cols = self.model.rowCount(), self.model.columnCount()
        self.lbl_info.setText(f"{rows} \u00d7 {cols}")
        self.edit_find.textChanged.connect(self.proxy.setFilterFixedString)
        self.btn_copy.clicked.connect(self.copy_selection)
        self.btn_save.clicked.connect(self.save_csv)
        # Sizing to the content checks every row: only for small tables
        if rows <= 10000:
            self.view.resizeColumnsToContents()
        else:
            header.setDefaultSectionSize(160)

    def selected_text(self):
        """Selection as tab-separated rows (pastes into spreadsheets)."""
        indexes = self.view.selectionModel().selectedIndexes()
        if not indexes:
            return ""
        cells = {(i.row(), i.column()): i.data() for i in indexes}
        rows = sorted({r for r, _ in cells})
        cols = sorted({c for _, c in cells})
        return "\n".join("\t".join(str(cells.get((r, c), "")) for c in cols)
                         for r in rows)

    def copy_selection(self):
        text = self.selected_text()
        if text:
            QApplication.clipboard().setText(text)

    def save_csv(self):
        if self.proxy.rowCount() == 0:
            QMessageBox.information(self, "Nothing to save",
                                    "The table is empty.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Table As", util.get_last_folder("table"),
            "CSV (*.csv)")
        if not path:
            return
        if not path.lower().endswith(".csv"):
            path += ".csv"
            # Not checked by the dialog (the name had no extension)
            if os.path.exists(path) and QMessageBox.question(
                    self, "Save Table As", f"{os.path.basename(path)} "
                    f"already exists. Replace it?") != QMessageBox.Yes:
                return
        util.set_last_folder("table", path)
        rows = [[self.proxy.index(r, c).data()
                 for c in range(self.proxy.columnCount())]
                for r in range(self.proxy.rowCount())]
        if self.columns:
            rows.insert(0, list(self.columns))
        try:
            util.save_table(path, rows)
        except OSError as error:
            QMessageBox.critical(self, "Save failed", str(error))
            return
        QMessageBox.information(self, "Saved", f"CSV saved to:\n{path}")


# ---------------------------------------------------------------------------
# Image display and alignment windows
# ---------------------------------------------------------------------------

class ImageDisplayBar(QFrame):
    """Shared display controls; the owning window handles their signals."""

    def __init__(self, settings=None):
        super().__init__()
        settings = display if settings is None else settings
        self.setObjectName("DisplayBar")
        hbox = QHBoxLayout(self)
        hbox.setContentsMargins(util.UI_MARGIN_L, util.UI_MARGIN_S,
                                util.UI_MARGIN_L, util.UI_MARGIN_S)
        hbox.setSpacing(util.UI_SPACING_L)
        title = QLabel("Image display")
        title.setObjectName("BarTitle")
        hbox.addWidget(title)
        self.lbl_title = title
        self.combo_cmap = BaseTab.make_combo(
            util.IMAGE_CMAPS, settings["cmap"], "Colormap of the images.")
        self.combo_scale = BaseTab.make_combo(
            util.IMAGE_SCALES, settings["scale"],
            "Intensity scale of the images. Sigmoid and asinh use the "
            "contrast Min/Max % limits to normalize intensities before scaling.")
        self.combo_aspect = BaseTab.make_combo(
            util.IMAGE_ASPECTS, settings["aspect"],
            "auto: stretch the images to fill the plots.\n"
            "equal: square pixels, keep the original image ratio.")
        self.edit_pmin = BaseTab.make_line_edit(
            f'{settings["pmin"]:g}', util.MEDIUM_ENTRY_W,
            "Lower percentile of the intensity for the contrast. Press "
            "Enter or leave the field to apply.")
        self.edit_pmax = BaseTab.make_line_edit(
            f'{settings["pmax"]:g}', util.MEDIUM_ENTRY_W,
            "Upper percentile of the intensity for the contrast. Press "
            "Enter or leave the field to apply.")
        self.btn_reset = QPushButton("Reset")
        self.btn_reset.setFixedHeight(util.BTN_H)
        self.btn_reset.setToolTip("Reset the contrast and fit the images.")
        for widget in (self.combo_cmap, self.combo_scale, self.combo_aspect,
                       self.edit_pmin, self.edit_pmax, self.btn_reset):
            widget.setFixedWidth(util.MEDIUM_ENTRY_W)
        groups = [[("Colormap", self.combo_cmap),
                   ("Scale", self.combo_scale),
                   ("Aspect", self.combo_aspect)],
                  [("Contrast  Min %", self.edit_pmin),
                   ("Max %", self.edit_pmax)]]
        for group in groups:
            separator = QFrame()
            separator.setObjectName("BarSeparator")
            separator.setFixedSize(1, util.BTN_H - 6)
            hbox.addSpacing(util.UI_SPACING_M)
            hbox.addWidget(separator)
            hbox.addSpacing(util.UI_SPACING_M)
            for label, widget in group:
                hbox.addWidget(BaseTab.make_label(label, widget.toolTip()))
                widget.setFixedHeight(util.BTN_H)
                hbox.addWidget(widget)
                hbox.addSpacing(util.UI_SPACING_M)
        hbox.addWidget(self.btn_reset)
        hbox.addStretch(1)

    def arrange_evenly(self, items):
        """Lay out items = [(label or None, widget), ...] in one row, without
        title or separators: the widgets share the free width equally (one
        width), so the row also fits small windows."""
        hbox = self.layout()
        while hbox.count():
            item = hbox.takeAt(0)
            widget = item.widget()
            if widget is not None and widget not in [w for _, w in items]:
                widget.hide()
                widget.deleteLater()
        metrics = QFontMetrics(QApplication.font())
        # Compact spacing: the row must fit windows of ~1200 pixels
        hbox.setSpacing(util.UI_SPACING_M)
        for label, widget in items:
            if label:
                hbox.addWidget(BaseTab.make_label(label, widget.toolTip()))
            if isinstance(widget, QComboBox):
                # Shrinkable below the length of the longest item
                widget.setSizeAdjustPolicy(
                    QComboBox.AdjustToMinimumContentsLengthWithIcon)
                widget.setMinimumContentsLength(3)
            minimum = metrics.horizontalAdvance(widget.text()) + 12 \
                if isinstance(widget, QPushButton) else 40
            widget.setMinimumWidth(minimum)
            widget.setMaximumWidth(16777215)
            widget.setFixedHeight(util.BTN_H)
            widget.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
            hbox.addWidget(widget, 1)


class ManualAlignmentDialog(QDialog):
    """Align an oriented pair on one canvas with independent display controls."""

    alignmentApplied = Signal()

    def __init__(self, parent, first, second, overlap, side):
        super().__init__(parent)
        if first.ndim != 2 or first.shape != second.shape or not first.size:
            raise ValueError("Manual alignment requires matching nonempty 2D images!")
        if not np.all(np.isfinite(first)) or not np.all(np.isfinite(second)):
            raise ValueError("Manual alignment requires finite image intensities!")
        self.height, self.width = first.shape
        if side not in (0, 1) or not 0 <= overlap <= self.width:
            raise ValueError("Invalid starting overlap or overlap side!")
        self.initial_side = side
        self.source_images = np.stack((first, second))
        self.display_settings = dict(display, aspect="equal")
        self.lookup_table = get_colormap(
            self.display_settings["cmap"]).getLookupTable(nPts=256)
        self.horizontal_displacement = 0
        self.valid_overlap = 0
        self.overlap_side = side
        self.overlap_parts = None
        self.setWindowTitle("Manual alignment")
        self.setWindowFlags(self.windowFlags() | Qt.WindowMaximizeButtonHint |
                            Qt.WindowMinimizeButtonHint)
        self.setSizeGripEnabled(False)
        self.setModal(True)
        main_window = parent.window() if parent is not None else None
        geometry = main_window.geometry() if main_window is not None \
            else self.screen().availableGeometry()
        self.resize(round(geometry.width() * 0.97),
                    round(geometry.height() * 0.97))
        self.move(geometry.center() - self.rect().center())
        layout = QVBoxLayout(self)
        layout.setContentsMargins(util.UI_MARGIN_L, util.UI_MARGIN_L,
                                  util.UI_MARGIN_L, util.UI_MARGIN_L)
        layout.setSpacing(util.UI_SPACING_L)
        self.slider_overlap = SliderRow("Overlap")
        self.slider_overlap.label.setMinimumWidth(0)
        self.slider_overlap.lbl_max.setMinimumWidth(0)
        self.slider_overlap.layout().setContentsMargins(util.UI_MARGIN_S, 0, 0, 0)
        self.slider_overlap.set_range(self.width)
        self.slider_overlap.set_value(overlap, notify=False)
        layout.addWidget(self.slider_overlap)
        self.combo_stripe = BaseTab.make_combo(
            tuple(util.STRIPE_METHODS),
            tip="Remove stripe artifacts (algotom prep.removal, default "
                "parameters) from each image before filtering and display "
                "scaling, e.g. for sinograms. Source data are unchanged.")
        # Images after stripe removal, by method (computed once)
        self.stripe_images = {"None": self.source_images}
        self.combo_filter = BaseTab.make_combo(
            ("None", "Sobel", "Prewitt"),
            tip="Filter each image before display scaling: axis=0, mode=nearest. "
                "Source data are unchanged.")
        self.combo_mode = BaseTab.make_combo(("Blend", "Difference", "Overlay"))
        self.combo_mode.setToolTip(
            "Blend: equal-weight average. Difference: image 1 - image 2 plus "
            "the mean of both images, with the contrast of the images. Overlay: left image in red, right image in cyan; "
            "misaligned features show colored double edges, aligned features "
            "look gray. The preview updates only in response to your controls.")
        self.full_widget = pg.GraphicsLayoutWidget()
        self.full_widget.setBackground(sel_theme["PG_BG"])
        self.full_widget.ci.layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.full_widget, 1)
        self.full_plot = self.full_widget.addPlot()
        self.full_plot.layout.setContentsMargins(0, 0, 0, 0)
        for axis in ("left", "bottom", "right", "top"):
            self.full_plot.hideAxis(axis)
        self.full_plot.invertY(True)
        self.first_item = pg.ImageItem()
        self.second_item = pg.ImageItem()
        self.full_plot.addItem(self.first_item)
        self.full_plot.addItem(self.second_item)
        self.full_overlap_item = pg.ImageItem()
        self.full_overlap_item.setZValue(1)
        self.full_plot.addItem(self.full_overlap_item)
        self.overlap_marker = QGraphicsRectItem()
        self.overlap_marker.setBrush(Qt.NoBrush)
        self.overlap_marker.setPen(pg.mkPen(util.COLORS["green"], width=2))
        self.overlap_marker.setAcceptedMouseButtons(Qt.NoButton)
        self.overlap_marker.setZValue(2)
        self.full_plot.addItem(self.overlap_marker, ignoreBounds=True)
        self.histogram = BaseTab.make_histogram("horizontal")
        self.histogram.setFixedHeight(100)
        self.histogram.setToolTip(
            "Combined histogram of both images after filtering and scaling. "
            "Drag either contrast limit or the selected interval to adjust "
            "both images. Percentile controls and Reset restore automatic limits.")
        self.histogram_image = pg.ImageItem()
        self.histogram.item.setImageItem(self.histogram_image)
        layout.addWidget(self.histogram)
        self.display_bar = ImageDisplayBar(self.display_settings)
        self.btn_use_alignment = BaseTab.make_button(
            "Use alignment", self.use_alignment)
        bar = self.display_bar
        bar.arrange_evenly([
            ("Colormap", bar.combo_cmap), ("Scale", bar.combo_scale),
            ("Aspect", bar.combo_aspect), ("Min %", bar.edit_pmin),
            ("Max %", bar.edit_pmax), (None, bar.btn_reset),
            ("Stripe removal", self.combo_stripe),
            ("Filter", self.combo_filter), ("Mode", self.combo_mode),
            (None, self.btn_use_alignment)])
        layout.addWidget(self.display_bar)
        for button in self.findChildren(QPushButton):
            button.setAutoDefault(False)
            button.setDefault(False)
        self.slider_overlap.valueChanged.connect(self.update_alignment)
        self.combo_stripe.currentTextChanged.connect(self.update_display)
        self.combo_filter.currentTextChanged.connect(self.update_display)
        self.combo_mode.currentTextChanged.connect(self.render_overlap)
        self.display_bar.combo_cmap.currentTextChanged.connect(self.update_colormap)
        self.display_bar.combo_scale.currentTextChanged.connect(self.update_display)
        self.display_bar.combo_aspect.currentTextChanged.connect(self.update_aspect)
        for edit in (self.display_bar.edit_pmin, self.display_bar.edit_pmax):
            edit.editingFinished.connect(self.update_display)
        self.display_bar.btn_reset.clicked.connect(self.reset_display)
        self.histogram.item.sigLevelsChanged.connect(self.update_histogram_levels)
        self.update_display()
        self.fit_view()

    def use_alignment(self):
        self.alignmentApplied.emit()
        self.accept()

    def destriped_images(self):
        """Source images after the selected stripe removal (cached)."""
        method = self.combo_stripe.currentText()
        if method not in self.stripe_images:
            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                self.stripe_images[method] = np.stack([
                    util.remove_stripes(image, method)
                    for image in self.source_images])
            except Exception as error:
                QApplication.restoreOverrideCursor()
                with QSignalBlocker(self.combo_stripe):
                    self.combo_stripe.setCurrentText("None")
                QMessageBox.critical(self, "Error",
                                     f"Stripe removal ({method}) failed: {error}")
                return self.source_images
            QApplication.restoreOverrideCursor()
        return self.stripe_images[method]

    def update_display(self):
        bar = self.display_bar
        try:
            pmin = util.to_number(bar.edit_pmin.text(), "Min %")
            pmax = util.to_number(bar.edit_pmax.text(), "Max %")
            if not 0 <= pmin < pmax <= 100:
                raise ValueError("Percentiles must satisfy 0 <= Min < Max <= 100!")
        except ValueError as error:
            QMessageBox.critical(self, "Error", str(error))
            bar.edit_pmin.setText(f'{self.display_settings["pmin"]:g}')
            bar.edit_pmax.setText(f'{self.display_settings["pmax"]:g}')
            return
        self.display_settings.update(
            cmap=bar.combo_cmap.currentText(), scale=bar.combo_scale.currentText(),
            aspect=bar.combo_aspect.currentText(), pmin=pmin, pmax=pmax)
        data = self.destriped_images()
        filter_name = self.combo_filter.currentText()
        if filter_name != "None":
            image_filter = {"Sobel": sobel, "Prewitt": prewitt}[filter_name]
            data = np.stack([
                image_filter(image.astype(np.float64), axis=0, mode="nearest")
                for image in data])
        if self.display_settings["scale"] == "log":
            data = util.log_scale(data)
        low, high = util.get_levels(data, pmin, pmax)
        self.display_data = data
        with QSignalBlocker(self.histogram.item):
            self.histogram_image.setImage(
                data.reshape(-1, self.width), levels=(low, high), autoLevels=False)
            self.histogram.item.setLevels(low, high)
            self.histogram.item.setHistogramRange(
                *util.get_levels(data, 0, 100), padding=0.02)
        self.render_display(low, high)
        self.update_colormap()
        self.update_aspect()

    def update_histogram_levels(self):
        low, high = self.histogram.item.getLevels()
        if not np.isfinite((low, high)).all() or high <= low:
            with QSignalBlocker(self.histogram.item):
                self.histogram.item.setLevels(*self.contrast_levels)
            QMessageBox.critical(
                self, "Error", "Contrast limits must be finite and Min < Max!")
            return
        self.render_display(low, high)

    def render_display(self, low, high):
        self.contrast_levels = (low, high)
        scale = self.display_settings["scale"]
        self.images = util.contrast_scale(
            self.display_data, low, high, "linear" if scale == "log" else scale)
        for item, image in zip((self.first_item, self.second_item), self.images):
            item.setImage(image, levels=(0, 1), autoLevels=False)
        self.first_item.setRect(QRectF(-0.5, -0.5, self.width, self.height))
        self.update_alignment()

    def update_colormap(self):
        self.display_settings["cmap"] = self.display_bar.combo_cmap.currentText()
        lookup = get_colormap(self.display_settings["cmap"]).getLookupTable(nPts=256)
        self.lookup_table = lookup
        for item in (self.first_item, self.second_item):
            item.setLookupTable(lookup)
        # The red-cyan overlay is drawn in RGB, without a colormap
        if self.combo_mode.currentText() != "Overlay":
            self.full_overlap_item.setLookupTable(lookup)

    def update_aspect(self):
        self.display_settings["aspect"] = self.display_bar.combo_aspect.currentText()
        self.full_plot.setAspectLocked(self.display_settings["aspect"] == "equal")

    def reset_display(self):
        self.display_bar.edit_pmin.setText(f"{util.IMAGE_PERCENTILES[0]:g}")
        self.display_bar.edit_pmax.setText(f"{util.IMAGE_PERCENTILES[1]:g}")
        self.update_display()
        self.fit_view()

    def update_alignment(self):
        direction = 1 if self.initial_side == 1 else -1
        displacement = direction * (self.width - self.slider_overlap.value())
        self.horizontal_displacement = displacement
        self.overlap_side = int(displacement > 0) if displacement \
            else self.initial_side
        start = max(0, displacement)
        end = min(self.width, displacement + self.width)
        self.valid_overlap = max(0, end - start)
        self.second_item.setRect(
            QRectF(displacement - 0.5, -0.5, self.width, self.height))
        self.overlap_start = start
        if self.valid_overlap:
            parts = (np.s_[:, start:end],
                     np.s_[:, start - displacement:end - displacement])
            self.overlap_parts = tuple(
                image[part] for image, part in zip(self.images, parts))
            # Filtered (and log-scaled) data, before the contrast limits
            self.overlap_data = tuple(
                data[part] for data, part in zip(self.display_data, parts))
        else:
            self.overlap_parts = self.overlap_data = None
        self.render_overlap()

    def render_overlap(self):
        available = self.overlap_parts is not None
        self.full_overlap_item.setVisible(available)
        self.overlap_marker.setVisible(available)
        mode = self.combo_mode.currentText()
        if not available:
            return
        first, second = self.overlap_parts
        if mode == "Overlay":
            # Red: the image on the left; cyan (green + blue): on the right
            left, right = (first, second) if self.horizontal_displacement >= 0 \
                else (second, first)
            image = np.stack((left, right, right), axis=-1)
            self.full_overlap_item.setLookupTable(None)
        elif mode == "Blend":
            image = 0.5 * (first + second)
            self.full_overlap_item.setLookupTable(self.lookup_table)
        else:
            # Image 1 - image 2 around the mean of both whole images, shown
            # with the contrast of the main images (no rescaling per overlap)
            diff = self.overlap_data[0] - self.overlap_data[1] + \
                float(np.mean(self.display_data))
            low, high = self.contrast_levels
            scale = self.display_settings["scale"]
            image = util.contrast_scale(
                diff, low, high, "linear" if scale == "log" else scale)
            self.full_overlap_item.setLookupTable(self.lookup_table)
        self.full_overlap_item.setImage(image, levels=(0, 1), autoLevels=False)
        rect = QRectF(self.overlap_start - 0.5, -0.5,
                      self.valid_overlap, self.height)
        self.full_overlap_item.setRect(rect)
        self.overlap_marker.setRect(rect)

    def fit_view(self):
        self.full_plot.autoRange(padding=0)

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_Escape):
            event.accept()
            return
        super().keyPressEvent(event)


# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------

class ColumnLineDelegate(QStyledItemDelegate):
    """Item delegate drawing a vertical separator line on the right of each
    column but the last visible one."""

    def paint(self, painter, option, index):
        super().paint(painter, option, index)
        view = self.parent()
        header = view.header()
        last = max(header.logicalIndex(i) for i in range(header.count())
                   if not header.isSectionHidden(header.logicalIndex(i)))
        if index.column() == last:
            return
        painter.save()
        painter.setPen(QColor(sel_theme["BORDER"]))
        right = header.sectionViewportPosition(index.column()) + \
            header.sectionSize(index.column()) - 1
        painter.drawLine(right, option.rect.top(), right, option.rect.bottom())
        painter.restore()


class PathIconProvider(QFileIconProvider):
    """Folder and file icons of the current Qt style."""

    def __init__(self, style):
        super().__init__()
        self.dir_icon = style.standardIcon(QStyle.SP_DirIcon)
        self.file_icon = style.standardIcon(QStyle.SP_FileIcon)

    def icon(self, info):
        if isinstance(info, QFileInfo):
            return self.dir_icon if info.isDir() else self.file_icon
        return super().icon(info)


class MultiPathDialog(QDialog):
    """Select several files, or several folders, at any depth of a folder
    tree. mode is "files" or "folders"; exts filters the files shown."""

    def __init__(self, parent, title, root, mode="files", exts=()):
        super().__init__(parent)
        self.mode = mode
        self.columns_sized = False
        self.setWindowTitle(title)
        self.setSizeGripEnabled(False)
        main_window = parent.window() if parent is not None else None
        geometry = main_window.geometry() if main_window is not None \
            else self.screen().availableGeometry()
        self.resize(round(geometry.width() * 0.5),
                    round(geometry.height() * 0.5))
        self.move(geometry.center() - self.rect().center())
        c = sel_theme
        self.setStyleSheet(f"""
            QTreeView#PathTree {{
                background-color: {c['SURFACE2']};
                alternate-background-color: {c['ALT_ROW']};
                border: 1px solid {c['BORDER']};
                border-radius: 2px;
                outline: none;
            }}
            QTreeView#PathTree::item {{
                padding: 3px 6px;
                border: none;
            }}
            QTreeView#PathTree::item:hover {{
                background-color: {c['BTN_HOV']};
            }}
            QTreeView#PathTree::item:selected {{
                background-color: {c['SEL_BG']};
                color: {c['SEL_FG']};
            }}
            QTreeView#PathTree QHeaderView::section {{
                background-color: {c['SURFACE']};
                color: {c['TEXT_HEAD']};
                border: none;
                border-right: 1px solid {c['BORDER']};
                border-bottom: 1px solid {c['BORDER']};
                padding: 5px 8px;
                font-weight: 600;
            }}
            QTreeView#PathTree QHeaderView::section:last {{
                border-right: none;
            }}
            QLineEdit#PathLocation {{
                background-color: {c['SURFACE2']};
            }}
            QLabel#PathCount {{
                color: {c['TEXT_DIM']};
            }}
        """)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(util.UI_MARGIN_L, util.UI_MARGIN_L,
                                  util.UI_MARGIN_L, util.UI_MARGIN_L)
        layout.setSpacing(util.UI_SPACING_L)

        top = QHBoxLayout()
        top.setSpacing(util.UI_SPACING_ML)
        top.addWidget(QLabel("Location"))
        self.lbl_root = QLineEdit()
        self.lbl_root.setObjectName("PathLocation")
        self.lbl_root.setReadOnly(True)
        self.lbl_root.setFixedHeight(util.BTN_H)
        top.addWidget(self.lbl_root, 1)
        self.btn_up = BaseTab.make_button("Up", self.go_up,
                                          "Show the parent folder.")
        self.btn_down = BaseTab.make_button(
            "Down", self.go_down,
            "Show the content of the selected (or current) folder only.")
        self.btn_browse = BaseTab.make_button(
            "Browse...", self.browse_root,
            "Choose the folder shown at the top of the tree.")
        for button in (self.btn_up, self.btn_down, self.btn_browse):
            button.setFixedWidth(util.PATH_BTN_W)
            top.addWidget(button)
        layout.addLayout(top)

        self.model = QFileSystemModel(self)
        self.model.setIconProvider(PathIconProvider(self.style()))
        filters = QDir.AllDirs | QDir.NoDotAndDotDot
        if mode == "files":
            filters |= QDir.Files
            self.model.setNameFilters([f"*{ext}" for ext in exts])
            self.model.setNameFilterDisables(False)
        self.model.setFilter(filters)
        self.tree = QTreeView()
        self.tree.setObjectName("PathTree")
        self.tree.setModel(self.model)
        self.tree.setItemDelegate(ColumnLineDelegate(self.tree))
        self.tree.setAlternatingRowColors(True)
        self.tree.setUniformRowHeights(True)
        self.tree.setAnimated(True)
        self.tree.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.tree.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.tree.setSortingEnabled(True)
        self.tree.sortByColumn(0, Qt.AscendingOrder)
        self.tree.setColumnHidden(2, True)
        self.tree.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        header = self.tree.header()
        header.setStretchLastSection(True)
        header.setSectionsMovable(False)
        header.setMinimumSectionSize(60)
        for column in (0, 1, 3):
            header.setSectionResizeMode(column, QHeaderView.Interactive)
        header.setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.tree.setToolTip(
            "Expand folders to any depth. Ctrl-click or Shift-click to "
            f"select several {mode}, also in different folders. Drag the "
            "column separators to resize the columns.")
        layout.addWidget(self.tree, 1)

        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        line.setFixedHeight(1)
        line.setStyleSheet(f"background-color: {c['BORDER']}; border: none;")
        layout.addWidget(line)
        bottom = QHBoxLayout()
        bottom.setSpacing(util.UI_SPACING_L)
        self.lbl_count = QLabel()
        self.lbl_count.setObjectName("PathCount")
        bottom.addWidget(self.lbl_count, 1)
        self.check_append = QCheckBox("Add to the current list")
        self.check_append.setToolTip("Unticked: the selection replaces the "
                                     "current list.")
        bottom.addWidget(self.check_append)
        bottom.addSpacing(util.UI_SPACING_L)
        btn_ok = BaseTab.make_button("Use selection", self.accept_selection)
        btn_ok.setObjectName("AccentOutlineBtn")
        btn_cancel = BaseTab.make_button("Cancel", self.reject)
        for button in (btn_ok, btn_cancel):
            button.setAutoDefault(False)
            button.setFixedWidth(util.MEDIUM_ENTRY_W + 10)
            bottom.addWidget(button)
        layout.addLayout(bottom)
        self.tree.selectionModel().selectionChanged.connect(
            lambda _s, _d: self.update_count())
        self.tree.selectionModel().currentChanged.connect(
            lambda _c, _p: self.update_down())
        self.set_root(root)

    def showEvent(self, event):
        super().showEvent(event)
        if not self.columns_sized:
            self.columns_sized = True
            self.size_columns()

    def size_columns(self):
        """Name, size and date columns at 2:1:1 of the visible width."""
        width = self.tree.viewport().width()
        self.tree.setColumnWidth(0, width // 2)
        self.tree.setColumnWidth(1, width // 4)
        self.tree.setColumnWidth(3, width - width // 2 - width // 4)

    def set_root(self, root):
        root = os.path.abspath(root if os.path.isdir(root)
                               else os.path.expanduser("~"))
        self.root = root
        self.model.setRootPath(root)
        self.tree.setRootIndex(self.model.index(root))
        self.tree.clearSelection()
        self.tree.setCurrentIndex(QModelIndex())
        self.lbl_root.setText(root)
        self.btn_up.setEnabled(os.path.dirname(root) != root)
        self.update_count()
        self.update_down()

    def go_up(self):
        self.set_root(os.path.dirname(self.root))

    def down_target(self):
        """Folder to show with Down: the current item if it's a folder,
        else the single selected folder, or None."""
        index = self.tree.currentIndex()
        path = self.model.filePath(index) if index.isValid() else ""
        if os.path.isdir(path):
            return path
        folders = [self.model.filePath(i) for i in
                   self.tree.selectionModel().selectedRows(0)
                   if self.model.isDir(i)]
        return folders[0] if len(folders) == 1 else None

    def update_down(self):
        self.btn_down.setEnabled(self.down_target() is not None)

    def go_down(self):
        target = self.down_target()
        if target is None:
            QMessageBox.warning(self, "No folder selected",
                                "Click a folder in the tree first.")
            return
        self.set_root(target)

    def browse_root(self):
        folder = QFileDialog.getExistingDirectory(
            self, "Choose the top folder", self.root)
        if folder:
            self.set_root(folder)

    def selected_paths(self):
        """Selected files (or folders) of the mode, naturally sorted."""
        paths = {self.model.filePath(index) for index in
                 self.tree.selectionModel().selectedRows(0)}
        wanted = os.path.isfile if self.mode == "files" else os.path.isdir
        return sorted((os.path.normpath(p) for p in paths if wanted(p)),
                      key=util.natural_key)

    def update_count(self):
        count = len(self.selected_paths())
        noun = self.mode[:-1] if count == 1 else self.mode
        self.lbl_count.setText(f"{count} {noun} selected")

    def accept_selection(self):
        if not self.selected_paths():
            QMessageBox.warning(self, "Nothing selected",
                                f"Select one or more {self.mode}.")
            return
        self.accept()


class AutoAlignmentDialog(QDialog):
    """Parameters of algotom prep.calculation.find_overlap; Run emits
    runRequested with them, the owner shows the result with show_result."""

    runRequested = Signal(dict)

    def __init__(self, parent, title, width):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setModal(True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(util.UI_MARGIN_L, util.UI_MARGIN_L,
                                  util.UI_MARGIN_L, util.UI_MARGIN_L)
        layout.setSpacing(util.UI_SPACING_L)
        grid = BaseTab.make_grid()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setColumnStretch(1, 1)
        self.spin_window = QSpinBox()
        self.spin_window.setRange(2, max(2, width - 1))
        self.spin_window.setValue(
            min(max(2, min(150, int(0.1 * width))), width - 1))
        self.spin_window.setToolTip(
            "Width of the searching window (pixels), slid over image 1: it "
            "must be smaller than the expected overlap.")
        self.combo_side = BaseTab.make_combo(
            ("Auto", "Left", "Right"),
            tip="Overlap side in image 1: Auto finds it (slower).")
        self.check_denoise = QCheckBox("Denoise (Gaussian filter)")
        self.check_denoise.setChecked(True)
        self.check_norm = QCheckBox("Normalize")
        self.check_overlap = QCheckBox("Use overlap (combined images)")
        rows = (("Window width", self.spin_window), ("Side", self.combo_side))
        for row, (label, widget) in enumerate(rows):
            grid.addWidget(QLabel(label), row, 0)
            grid.addWidget(widget, row, 1)
        for row, check in enumerate((self.check_denoise, self.check_norm,
                                     self.check_overlap), len(rows)):
            grid.addWidget(check, row, 0, 1, 2)
        layout.addLayout(grid)
        self.lbl_result = QLabel("Click Run to find the overlap.")
        self.lbl_result.setWordWrap(True)
        layout.addWidget(self.lbl_result)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self.btn_run = BaseTab.make_button("Run", self.run)
        btn_close = BaseTab.make_button("Close", self.close)
        for button in (self.btn_run, btn_close):
            button.setAutoDefault(False)
            button.setFixedWidth(util.MEDIUM_ENTRY_W)
            buttons.addWidget(button)
        layout.addLayout(buttons)
        for cls in (QSpinBox, QComboBox, QCheckBox):
            for widget in self.findChildren(cls):
                widget.setFixedHeight(util.BTN_H)

    def parameters(self):
        side = self.combo_side.currentText()
        return {"win_width": self.spin_window.value(),
                "side": None if side == "Auto" else int(side == "Right"),
                "denoise": self.check_denoise.isChecked(),
                "norm": self.check_norm.isChecked(),
                "use_overlap": self.check_overlap.isChecked()}

    def run(self):
        self.lbl_result.setText("Running...")
        self.runRequested.emit(self.parameters())

    def show_result(self, text):
        self.lbl_result.setText(text)


class EqualWidthTabBar(QTabBar):
    """Tab bar giving every tab the width of the widest one, whichever tab
    is selected (the selected tab has a bold font)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.tab_width = 0

    def bold_extra(self, index):
        """Extra width of a tab label in bold, as when it's selected."""
        if index == self.currentIndex():
            return 0
        bold = QFont(self.font())
        bold.setWeight(QFont.DemiBold)
        text = self.tabText(index)
        return max(QFontMetrics(bold).horizontalAdvance(text)
                   - QFontMetrics(self.font()).horizontalAdvance(text), 0)

    def tabSizeHint(self, index):
        size = super().tabSizeHint(index)
        widths = [super(EqualWidthTabBar, self).tabSizeHint(i).width()
                  + self.bold_extra(i) for i in range(self.count())]
        # Never shrink, so the tabs keep their positions
        self.tab_width = max([self.tab_width] + widths)
        size.setWidth(self.tab_width)
        return size

    def minimumTabSizeHint(self, index):
        return self.tabSizeHint(index)

    def tabInserted(self, index):
        self.tab_width = 0
        super().tabInserted(index)

    def tabRemoved(self, index):
        self.tab_width = 0
        super().tabRemoved(index)

    def changeEvent(self, event):
        if event.type() in (QEvent.FontChange, QEvent.StyleChange):
            self.tab_width = 0
        super().changeEvent(event)


class MainWindow(QMainWindow):
    """Main window: a tab per tool, a shared status bar."""

    def __init__(self, tabs):
        super().__init__()
        self.setWindowTitle(util.APP_NAME)
        if os.path.exists(ICON_PATH):
            self.setWindowIcon(QIcon(ICON_PATH))
        self.setGeometry(calculate_geometry(util.MAIN_WIN_RATIO))
        self.close_handler = None
        central = QWidget()
        layout = QVBoxLayout(central)
        layout.setContentsMargins(util.UI_MARGIN_M, util.UI_MARGIN_M,
                                  util.UI_MARGIN_M, util.UI_MARGIN_S)
        layout.setSpacing(util.UI_SPACING_ML)
        self.tab_widget = QTabWidget()
        self.tab_widget.setTabBar(EqualWidthTabBar())
        for widget, title in tabs:
            self.tab_widget.addTab(widget, title)
        layout.addWidget(self.tab_widget, 1)
        layout.addWidget(self.build_display_bar(), 0)
        self.setCentralWidget(central)
        status_bar = QStatusBar(self)
        status_bar.setSizeGripEnabled(False)
        self.setStatusBar(status_bar)
        self.lbl_status = QLabel("Ready")
        self.lbl_status.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.lbl_status.setSizePolicy(QSizePolicy.Ignored,
                                      QSizePolicy.Preferred)
        status_bar.addWidget(self.lbl_status, 1)
        self.lbl_cursor = QLabel("")
        status_bar.addPermanentWidget(self.lbl_cursor)
        status_bar.addPermanentWidget(QLabel("Theme"))
        self.combo_theme = QComboBox()
        self.combo_theme.addItems(list(THEMES))
        self.combo_theme.setCurrentText(DEFAULT_THEME)
        status_bar.addPermanentWidget(self.combo_theme)
        for widget, _ in tabs:
            widget.status_func = self.lbl_status.setText
            widget.cursor_func = self.lbl_cursor.setText

    def build_display_bar(self):
        """Colormap, scale, aspect and contrast of the images of all tabs.
        Combo boxes apply on change; percentiles apply on Enter."""
        bar = ImageDisplayBar()
        self.combo_cmap = bar.combo_cmap
        self.combo_scale = bar.combo_scale
        self.combo_aspect = bar.combo_aspect
        self.edit_pmin = bar.edit_pmin
        self.edit_pmax = bar.edit_pmax
        self.btn_reset = bar.btn_reset
        return bar

    def center_on_screen(self):
        screen = self.screen().availableGeometry()
        frame = self.frameGeometry()
        frame.moveCenter(screen.center())
        self.move(frame.topLeft())

    def closeEvent(self, event):
        if self.close_handler is not None and not self.close_handler():
            event.ignore()
            return
        event.accept()
