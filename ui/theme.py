"""Arknights / PRTS tactical industrial Dark & Light QSS themes and vector tray icons."""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QApplication

DARK_QSS = """
* {
    font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif;
    font-size: 13px;
}
QMainWindow, QWidget#CentralRoot, QDialog {
    background-color: #0e0f12;
    color: #e6e8ec;
}
QScrollArea, QScrollArea > QWidget > QWidget {
    background-color: transparent;
    border: none;
}
QFrame#Sidebar {
    background-color: #13151a;
    border-right: 1px solid #262932;
}
QFrame#TopBar {
    background-color: #13151a;
    border-bottom: 1px solid #262932;
}
QFrame#Card {
    background-color: #17191f;
    border: 1px solid #282c36;
    border-top: 2px solid #353b48;
    border-radius: 2px;
}
QFrame#HeroCard {
    background-color: #17191f;
    border: 1px solid #2c313d;
    border-top: 2px solid #ffd200;
    border-radius: 2px;
}
QLabel {
    color: #e6e8ec;
    background: transparent;
}
QLabel#BrandTitle {
    color: #ffffff;
    font-size: 17px;
    font-weight: 800;
    letter-spacing: 1px;
}
QLabel#BrandSub {
    color: #ffd200;
    font-family: "Consolas", "Cascadia Mono", monospace;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 1px;
}
QLabel#CodeTag {
    color: #6f7787;
    font-family: "Consolas", "Cascadia Mono", monospace;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 1px;
}
QLabel#SectionTitle {
    color: #f4f6f8;
    font-size: 14px;
    font-weight: 700;
    letter-spacing: 0.5px;
}
QLabel#MutedLabel {
    color: #8f98a8;
    font-size: 12px;
}
QLabel#HintLabel {
    color: #6b7384;
    font-size: 11px;
}
QLabel#WarnLabel {
    color: #ffd200;
    font-size: 12px;
    font-weight: 600;
}
QLabel#ErrorLabel {
    color: #f87171;
    font-size: 12px;
}
QLabel#TelemetryPill {
    background-color: #101216;
    border: 1px solid #2a2f3a;
    border-left: 2px solid #22d3ee;
    border-radius: 1px;
    padding: 3px 10px;
    color: #d5dbe6;
    font-family: "Consolas", "Microsoft YaHei UI", monospace;
    font-size: 12px;
}
QLabel#StatePill {
    border-radius: 1px;
    padding: 4px 12px;
    font-family: "Consolas", "Microsoft YaHei UI", monospace;
    font-weight: 700;
    font-size: 12px;
    background-color: #1d2028;
    color: #9ba3b2;
    border: 1px solid #353b48;
}
QLabel#StatePill[vcState="running"] {
    background-color: rgba(34, 211, 238, 0.14);
    color: #22d3ee;
    border: 1px solid #22d3ee;
}
QLabel#StatePill[vcState="bypass"] {
    background-color: rgba(255, 210, 0, 0.14);
    color: #ffd200;
    border: 1px solid #ffd200;
}
QLabel#StatePill[vcState="muted"] {
    background-color: rgba(239, 68, 68, 0.16);
    color: #f87171;
    border: 1px solid #ef4444;
}
QLabel#StatePill[vcState="loading"] {
    background-color: rgba(255, 210, 0, 0.12);
    color: #fde047;
    border: 1px solid #eab308;
}
QPushButton {
    background-color: #20232b;
    color: #e6e8ec;
    border: 1px solid #333845;
    border-radius: 2px;
    padding: 6px 13px;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #282c36;
    border-color: #4f5769;
}
QPushButton:pressed {
    background-color: #181a20;
}
QPushButton:disabled {
    background-color: #15171c;
    color: #4d5462;
    border-color: #232730;
}
QPushButton[navBtn="true"] {
    text-align: left;
    padding: 10px 12px;
    border: 1px solid transparent;
    border-left: 3px solid transparent;
    border-radius: 1px;
    background-color: transparent;
    color: #8f98a8;
    font-weight: 600;
    letter-spacing: 0.4px;
}
QPushButton[navBtn="true"]:hover {
    background-color: #1c1f26;
    color: #f3f4f6;
    border-left: 3px solid #4b5263;
}
QPushButton[navBtn="true"]:checked {
    background-color: #1f232c;
    color: #ffffff;
    border: 1px solid #2e3442;
    border-left: 3px solid #ffd200;
    font-weight: 700;
}
QPushButton[sideAction="true"] {
    text-align: left;
    padding: 7px 10px;
    border-radius: 1px;
    background-color: #15181e;
    color: #adb5c4;
    border: 1px solid #262a34;
    font-size: 12px;
}
QPushButton[sideAction="true"]:hover {
    background-color: #20242e;
    border-color: #ffd200;
    color: #ffffff;
}
QPushButton[segmented="true"] {
    background-color: #121419;
    color: #8f98a8;
    border: 1px solid #2a2e38;
    border-radius: 1px;
    padding: 7px 14px;
    font-weight: 600;
}
QPushButton[segmented="true"]:hover {
    color: #f3f4f6;
    border-color: #50586b;
}
QPushButton[segmented="true"]:checked {
    background-color: #ffd200;
    color: #101215;
    border-color: #ffd200;
    font-weight: 800;
}
QPushButton[quickSlot="true"] {
    background-color: #121419;
    color: #cfd5e0;
    border: 1px solid #2a2f3a;
    border-left: 2px solid #3c4352;
    border-radius: 1px;
    padding: 7px 9px;
    text-align: left;
    font-size: 12px;
}
QPushButton[quickSlot="true"]:hover {
    border-color: #22d3ee;
    border-left: 2px solid #22d3ee;
    background-color: #1a1f28;
    color: #ffffff;
}
QPushButton#AdvToggleBtn {
    text-align: left;
    background-color: #13151b;
    color: #9ba3b2;
    border: 1px solid #282d38;
    border-left: 2px solid #ffd200;
    border-radius: 1px;
    padding: 6px 10px;
    font-size: 12px;
    font-weight: 700;
}
QPushButton#AdvToggleBtn:hover {
    background-color: #1c2028;
    color: #ffffff;
}
QPushButton#PrimaryBtn {
    background-color: #ffd200;
    color: #101215;
    border: 1px solid #ffd200;
    font-weight: 800;
    padding: 8px 18px;
}
QPushButton#PrimaryBtn:hover {
    background-color: #ffe047;
    border-color: #ffe047;
}
QPushButton#PrimaryBtn:disabled {
    background-color: #363222;
    color: #7a7357;
    border-color: #363222;
}
QPushButton#LiveStartBtn {
    background-color: #ffd200;
    color: #0e0f12;
    border: 1px solid #ffd200;
    border-radius: 2px;
    font-weight: 800;
    font-size: 14px;
    letter-spacing: 0.6px;
    padding: 10px 22px;
}
QPushButton#LiveStartBtn:hover {
    background-color: #ffe047;
    border-color: #ffe047;
}
QPushButton#LiveStartBtn[active="true"] {
    background-color: #e53935;
    color: #ffffff;
    border-color: #e53935;
}
QPushButton#LiveStartBtn[active="true"]:hover {
    background-color: #ef4444;
    border-color: #ef4444;
}
QPushButton#BypassBtn:checked {
    background-color: rgba(255, 210, 0, 0.16);
    color: #ffd200;
    border: 1px solid #ffd200;
    font-weight: 700;
}
QPushButton#MuteBtn:checked {
    background-color: rgba(239, 68, 68, 0.18);
    color: #f87171;
    border: 1px solid #ef4444;
    font-weight: 700;
}
QPushButton#DangerBtn {
    background-color: rgba(239, 68, 68, 0.14);
    color: #f87171;
    border: 1px solid rgba(239, 68, 68, 0.45);
}
QPushButton#DangerBtn:hover {
    background-color: #e53935;
    color: #ffffff;
}
QComboBox, QLineEdit, QPlainTextEdit, QSpinBox, QDoubleSpinBox {
    background-color: #101216;
    color: #eef0f4;
    border: 1px solid #2b303c;
    border-radius: 2px;
    padding: 5px 8px;
    selection-background-color: #ffd200;
    selection-color: #0e0f12;
}
QComboBox:focus, QLineEdit:focus, QPlainTextEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus {
    border-color: #22d3ee;
}
QComboBox::drop-down {
    border: none;
    width: 22px;
}
QComboBox QAbstractItemView {
    background-color: #16181e;
    color: #e6e8ec;
    border: 1px solid #383e4c;
    selection-background-color: #ffd200;
    selection-color: #0e0f12;
}
QSlider::groove:horizontal {
    height: 4px;
    background: #272b35;
    border-radius: 0px;
}
QSlider::sub-page:horizontal {
    background: #22d3ee;
    border-radius: 0px;
}
QSlider::handle:horizontal {
    background: #ffd200;
    border: 1px solid #0e0f12;
    width: 10px;
    height: 16px;
    margin: -6px 0;
    border-radius: 1px;
}
QSlider::handle:horizontal:hover {
    background: #ffffff;
    border-color: #ffd200;
}
QCheckBox, QRadioButton {
    color: #e6e8ec;
    spacing: 7px;
}
QCheckBox::indicator {
    width: 15px;
    height: 15px;
    border: 1px solid #485060;
    border-radius: 1px;
    background-color: #101216;
}
QCheckBox::indicator:checked {
    background-color: #ffd200;
    border-color: #ffd200;
}
QProgressBar {
    background-color: #101216;
    border: 1px solid #2b303c;
    border-radius: 1px;
    height: 10px;
    text-align: center;
    color: #d5dbe6;
    font-family: "Consolas", monospace;
    font-size: 11px;
}
QProgressBar::chunk {
    background-color: #22d3ee;
    border-radius: 0px;
}
QListWidget, QTableWidget {
    background-color: #101216;
    border: 1px solid #282c36;
    border-radius: 2px;
    color: #e6e8ec;
    alternate-background-color: #15181e;
}
QListWidget::item {
    padding: 7px 10px;
    border-bottom: 1px solid #1d2028;
}
QListWidget::item:selected {
    background-color: rgba(255, 210, 0, 0.16);
    color: #ffd200;
}
QScrollBar:vertical {
    background: #101216;
    width: 7px;
    margin: 0px;
}
QScrollBar::handle:vertical {
    background: #333845;
    border-radius: 0px;
    min-height: 24px;
}
QScrollBar::handle:vertical:hover {
    background: #ffd200;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
}
QMenu {
    background-color: #16181e;
    color: #e6e8ec;
    border: 1px solid #383e4c;
    padding: 4px;
}
QMenu::item {
    padding: 6px 18px;
    border-radius: 1px;
}
QMenu::item:selected {
    background-color: #ffd200;
    color: #0e0f12;
}
"""

LIGHT_QSS = """
* {
    font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif;
    font-size: 13px;
}
QMainWindow, QWidget#CentralRoot, QDialog {
    background-color: #e8eaee;
    color: #17191e;
}
QScrollArea, QScrollArea > QWidget > QWidget {
    background-color: transparent;
    border: none;
}
QFrame#Sidebar {
    background-color: #dfe2e8;
    border-right: 1px solid #c5cad3;
}
QFrame#TopBar {
    background-color: #f4f5f7;
    border-bottom: 1px solid #c5cad3;
}
QFrame#Card {
    background-color: #f7f8fa;
    border: 1px solid #c9ced7;
    border-top: 2px solid #262a33;
    border-radius: 2px;
}
QFrame#HeroCard {
    background-color: #f7f8fa;
    border: 1px solid #bfc5d0;
    border-top: 2px solid #eab308;
    border-radius: 2px;
}
QLabel {
    color: #17191e;
    background: transparent;
}
QLabel#BrandTitle {
    color: #111318;
    font-size: 17px;
    font-weight: 800;
    letter-spacing: 1px;
}
QLabel#BrandSub {
    color: #0e7490;
    font-family: "Consolas", "Cascadia Mono", monospace;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 1px;
}
QLabel#CodeTag {
    color: #6b7280;
    font-family: "Consolas", "Cascadia Mono", monospace;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 1px;
}
QLabel#SectionTitle {
    color: #111318;
    font-size: 14px;
    font-weight: 700;
}
QLabel#MutedLabel {
    color: #525966;
    font-size: 12px;
}
QLabel#HintLabel {
    color: #6b7280;
    font-size: 11px;
}
QLabel#WarnLabel {
    color: #b45309;
    font-size: 12px;
    font-weight: 600;
}
QLabel#ErrorLabel {
    color: #dc2626;
    font-size: 12px;
}
QLabel#TelemetryPill {
    background-color: #ffffff;
    border: 1px solid #c5cad3;
    border-left: 2px solid #0891b2;
    border-radius: 1px;
    padding: 3px 10px;
    color: #252932;
    font-family: "Consolas", "Microsoft YaHei UI", monospace;
    font-size: 12px;
}
QLabel#StatePill {
    border-radius: 1px;
    padding: 4px 12px;
    font-family: "Consolas", "Microsoft YaHei UI", monospace;
    font-weight: 700;
    font-size: 12px;
    background-color: #e5e7eb;
    color: #374151;
    border: 1px solid #9ca3af;
}
QLabel#StatePill[vcState="running"] {
    background-color: #cffafe;
    color: #0e7490;
    border: 1px solid #0891b2;
}
QLabel#StatePill[vcState="bypass"] {
    background-color: #fef3c7;
    color: #92400e;
    border: 1px solid #d97706;
}
QLabel#StatePill[vcState="muted"] {
    background-color: #fee2e2;
    color: #b91c1c;
    border: 1px solid #dc2626;
}
QLabel#StatePill[vcState="loading"] {
    background-color: #fef9c3;
    color: #854d0e;
    border: 1px solid #ca8a04;
}
QPushButton {
    background-color: #eceef2;
    color: #17191e;
    border: 1px solid #bfc5d0;
    border-radius: 2px;
    padding: 6px 13px;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #ffffff;
    border-color: #17191e;
}
QPushButton:disabled {
    background-color: #e5e7eb;
    color: #9ca3af;
    border-color: #d1d5db;
}
QPushButton[navBtn="true"] {
    text-align: left;
    padding: 10px 12px;
    border: 1px solid transparent;
    border-left: 3px solid transparent;
    border-radius: 1px;
    background-color: transparent;
    color: #4b5563;
    font-weight: 600;
}
QPushButton[navBtn="true"]:hover {
    background-color: #d2d6de;
    color: #111318;
    border-left: 3px solid #6b7280;
}
QPushButton[navBtn="true"]:checked {
    background-color: #17191e;
    color: #ffffff;
    border: 1px solid #17191e;
    border-left: 3px solid #ffd200;
    font-weight: 700;
}
QPushButton[sideAction="true"] {
    text-align: left;
    padding: 7px 10px;
    border-radius: 1px;
    background-color: #f4f5f7;
    color: #252932;
    border: 1px solid #c5cad3;
    font-size: 12px;
}
QPushButton[sideAction="true"]:hover {
    background-color: #ffffff;
    border-color: #17191e;
}
QPushButton[segmented="true"] {
    background-color: #eceef2;
    color: #4b5563;
    border: 1px solid #c5cad3;
    border-radius: 1px;
    padding: 7px 14px;
    font-weight: 600;
}
QPushButton[segmented="true"]:hover {
    color: #111318;
    border-color: #6b7280;
}
QPushButton[segmented="true"]:checked {
    background-color: #17191e;
    color: #ffd200;
    border-color: #17191e;
    font-weight: 800;
}
QPushButton[quickSlot="true"] {
    background-color: #ffffff;
    color: #1f2937;
    border: 1px solid #c5cad3;
    border-left: 2px solid #9ca3af;
    border-radius: 1px;
    padding: 7px 9px;
    text-align: left;
    font-size: 12px;
}
QPushButton[quickSlot="true"]:hover {
    border-color: #0891b2;
    border-left: 2px solid #0891b2;
    background-color: #f0f9ff;
}
QPushButton#AdvToggleBtn {
    text-align: left;
    background-color: #eceef2;
    color: #252932;
    border: 1px solid #c5cad3;
    border-left: 2px solid #eab308;
    border-radius: 1px;
    padding: 6px 10px;
    font-size: 12px;
    font-weight: 700;
}
QPushButton#AdvToggleBtn:hover {
    background-color: #ffffff;
    color: #111318;
}
QPushButton#PrimaryBtn {
    background-color: #17191e;
    color: #ffd200;
    border: 1px solid #17191e;
    font-weight: 800;
    padding: 8px 18px;
}
QPushButton#PrimaryBtn:hover {
    background-color: #262a33;
}
QPushButton#LiveStartBtn {
    background-color: #17191e;
    color: #ffd200;
    border: 1px solid #17191e;
    border-radius: 2px;
    font-weight: 800;
    font-size: 14px;
    letter-spacing: 0.6px;
    padding: 10px 22px;
}
QPushButton#LiveStartBtn:hover {
    background-color: #2b303a;
}
QPushButton#LiveStartBtn[active="true"] {
    background-color: #dc2626;
    color: #ffffff;
    border-color: #dc2626;
}
QPushButton#BypassBtn:checked {
    background-color: #fef3c7;
    color: #92400e;
    border: 1px solid #d97706;
    font-weight: 700;
}
QPushButton#MuteBtn:checked {
    background-color: #fee2e2;
    color: #b91c1c;
    border: 1px solid #dc2626;
    font-weight: 700;
}
QPushButton#DangerBtn {
    background-color: #fee2e2;
    color: #b91c1c;
    border: 1px solid #fca5a5;
}
QPushButton#DangerBtn:hover {
    background-color: #dc2626;
    color: #ffffff;
}
QComboBox, QLineEdit, QPlainTextEdit, QSpinBox, QDoubleSpinBox {
    background-color: #ffffff;
    color: #17191e;
    border: 1px solid #bfc5d0;
    border-radius: 2px;
    padding: 5px 8px;
    selection-background-color: #17191e;
    selection-color: #ffd200;
}
QComboBox:focus, QLineEdit:focus, QPlainTextEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus {
    border-color: #0891b2;
}
QComboBox QAbstractItemView {
    background-color: #ffffff;
    color: #17191e;
    border: 1px solid #9ca3af;
    selection-background-color: #17191e;
    selection-color: #ffd200;
}
QSlider::groove:horizontal {
    height: 4px;
    background: #c5cad3;
    border-radius: 0px;
}
QSlider::sub-page:horizontal {
    background: #0891b2;
    border-radius: 0px;
}
QSlider::handle:horizontal {
    background: #17191e;
    border: 1px solid #ffd200;
    width: 10px;
    height: 16px;
    margin: -6px 0;
    border-radius: 1px;
}
QCheckBox, QRadioButton {
    color: #17191e;
    spacing: 7px;
}
QCheckBox::indicator {
    width: 15px;
    height: 15px;
    border: 1px solid #6b7280;
    border-radius: 1px;
    background-color: #ffffff;
}
QCheckBox::indicator:checked {
    background-color: #17191e;
    border-color: #17191e;
}
QProgressBar {
    background-color: #dfe2e8;
    border: 1px solid #c5cad3;
    border-radius: 1px;
    height: 10px;
    text-align: center;
    color: #252932;
    font-family: "Consolas", monospace;
    font-size: 11px;
}
QProgressBar::chunk {
    background-color: #0891b2;
    border-radius: 0px;
}
QListWidget, QTableWidget {
    background-color: #ffffff;
    border: 1px solid #c5cad3;
    border-radius: 2px;
    color: #17191e;
}
QListWidget::item {
    padding: 7px 10px;
    border-bottom: 1px solid #e5e7eb;
}
QListWidget::item:selected {
    background-color: #17191e;
    color: #ffd200;
}
QScrollBar:vertical {
    background: #e8eaee;
    width: 7px;
    margin: 0px;
}
QScrollBar::handle:vertical {
    background: #9ca3af;
    border-radius: 0px;
    min-height: 24px;
}
QScrollBar::handle:vertical:hover {
    background: #17191e;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
}
QMenu {
    background-color: #ffffff;
    color: #17191e;
    border: 1px solid #9ca3af;
    padding: 4px;
}
QMenu::item {
    padding: 6px 18px;
    border-radius: 1px;
}
QMenu::item:selected {
    background-color: #17191e;
    color: #ffd200;
}
"""

_STATE_COLORS: dict[str, tuple[str, str]] = {
    "idle": ("#ffd200", "#17191f"),
    "running": ("#22d3ee", "#082f49"),
    "bypass": ("#ffd200", "#3b2f06"),
    "muted": ("#ef4444", "#450a0a"),
    "loading": ("#fde047", "#2e2808"),
}


def apply_theme(app: QApplication, mode: str = "dark") -> None:
    """Apply Dark or Light QSS stylesheet to the QApplication."""
    qss = LIGHT_QSS if str(mode).lower() == "light" else DARK_QSS
    app.setStyleSheet(qss)


def make_tray_icon(state: str = "idle") -> QIcon:
    """Render a crisp tactical vector badge icon indicating live VC state."""
    accent_hex, bg_hex = _STATE_COLORS.get(state, _STATE_COLORS["idle"])
    size = 64
    pm = QPixmap(size, size)
    pm.fill(Qt.GlobalColor.transparent)

    painter = QPainter(pm)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

    # Outer tactical square badge
    painter.setBrush(QColor(bg_hex))
    painter.setPen(QPen(QColor(accent_hex), 4.0))
    painter.drawRect(QRectF(5, 5, size - 10, size - 10))

    # Stylized microphone capsule in center
    painter.setBrush(QColor(accent_hex))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.drawRoundedRect(QRectF(25, 15, 14, 21), 5, 5)

    # Mic cradle arc + stand
    pen = QPen(QColor("#f8fafc"), 3.2)
    pen.setCapStyle(Qt.PenCapStyle.FlatCap)
    painter.setPen(pen)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawArc(QRectF(19, 19, 26, 22), 195 * 16, 150 * 16)
    painter.drawLine(QPointF(32, 41), QPointF(32, 49))
    painter.drawLine(QPointF(24, 49), QPointF(40, 49))

    painter.end()
    return QIcon(pm)
