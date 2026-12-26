"""Reusable audio console widgets, Win32 global HotkeyManager, and background TaskWorker."""
from __future__ import annotations

import ctypes
import math
import sys
import time
from typing import Any, Callable

from PySide6.QtCore import (
    QAbstractNativeEventFilter,
    QRectF,
    Qt,
    QThread,
    QTimer,
    Signal,
)
from PySide6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPen, QWheelEvent
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QSlider,
    QSpinBox,
    QWidget,
)

MOD_ALT = 0x0001
MOD_NOREPEAT = 0x4000
WM_HOTKEY = 0x0312


class NoWheelComboBox(QComboBox):
    """QComboBox that ignores mouse wheel events so scrolling the page never changes selection."""

    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802
        event.ignore()


class HazardStripeBar(QWidget):
    """Thin Arknights-inspired diagonal tactical stripe divider."""

    def __init__(self, height: int = 5, accent: str = "#ffd200", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._accent = QColor(accent)
        self.setFixedHeight(max(3, int(height)))

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        rect = self.rect()
        w, h = rect.width(), rect.height()
        painter.fillRect(rect, QColor(0, 0, 0, 0))
        pen = QPen(self._accent, 2.0)
        painter.setPen(pen)
        step = 10
        for x in range(-h, w + h, step):
            painter.drawLine(x, h, x + h, 0)
        painter.end()


class TaskWorker(QThread):
    """Run a blocking callable off the Qt UI thread and emit completion or error."""

    finished_ok = Signal(object)
    failed = Signal(str)
    progress = Signal(str, int)

    def __init__(self, fn: Callable[..., Any], *args: Any, pass_progress: bool = False, **kwargs: Any) -> None:
        super().__init__()
        self._fn = fn
        self._args = args
        self._kwargs = kwargs
        self._pass_progress = pass_progress

    def emit_progress(self, text: str, pct: int | None = None) -> None:
        self.progress.emit(str(text), -1 if pct is None else int(pct))

    def run(self) -> None:
        try:
            if self._pass_progress:
                res = self._fn(*self._args, on_progress=self.emit_progress, **self._kwargs)
            else:
                res = self._fn(*self._args, **self._kwargs)
            self.finished_ok.emit(res)
        except Exception as exc:
            self.failed.emit(str(exc))


class VUMeterWidget(QWidget):
    """Smooth 60fps peak-hold horizontal dB meter (-60..0 dB) painted with QPainter."""

    MIN_DB = -60.0
    MAX_DB = 0.0

    def __init__(self, label: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._label = label
        self._level_db: float = self.MIN_DB
        self._display_db: float = self.MIN_DB
        self._peak_db: float = self.MIN_DB
        self._peak_ts: float = 0.0
        self.setMinimumHeight(24)
        self.setMaximumHeight(28)

        self._timer = QTimer(self)
        self._timer.setInterval(16)  # ~60 Hz
        self._timer.timeout.connect(self._tick_animation)

    @property
    def level_db(self) -> float:
        return self._level_db

    @property
    def peak_db(self) -> float:
        return self._peak_db

    def set_level(self, db: float) -> None:
        try:
            val = float(db)
        except (TypeError, ValueError):
            val = self.MIN_DB
        if not math.isfinite(val):
            val = self.MIN_DB
        val = max(self.MIN_DB, min(self.MAX_DB, val))
        self._level_db = val
        if val >= self._display_db:
            self._display_db = val
        now = time.monotonic()
        if val >= self._peak_db:
            self._peak_db = val
            self._peak_ts = now
        if (val > self.MIN_DB or self._display_db > self.MIN_DB or self._peak_db > self.MIN_DB) and not self._timer.isActive():
            self._timer.start()
        self.update()

    def reset(self) -> None:
        self._level_db = self.MIN_DB
        self._display_db = self.MIN_DB
        self._peak_db = self.MIN_DB
        self._timer.stop()
        self.update()

    def _tick_animation(self) -> None:
        # Smooth release toward target level
        if self._display_db > self._level_db:
            self._display_db = max(self._level_db, self._display_db - 1.2)
        else:
            self._display_db = self._level_db

        # Peak hold for 0.65s then decay
        now = time.monotonic()
        if self._peak_db > self._display_db and (now - self._peak_ts) > 0.65:
            self._peak_db = max(self._display_db, self._peak_db - 0.65)

        if self._level_db <= self.MIN_DB and self._display_db <= self.MIN_DB and self._peak_db <= self.MIN_DB:
            self._display_db = self.MIN_DB
            self._peak_db = self.MIN_DB
            self._timer.stop()
        self.update()

    def _norm(self, db: float) -> float:
        return max(0.0, min(1.0, (db - self.MIN_DB) / (self.MAX_DB - self.MIN_DB)))

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        rect = self.rect()
        h = rect.height()
        w = rect.width()

        label_w = 84 if self._label else 0
        readout_w = 58
        gap = 8
        bar_x = label_w + (gap if label_w else 0)
        bar_w = max(48, w - bar_x - readout_w - gap)
        bar_h = 10
        bar_y = int((h - bar_h) / 2.0)

        # Label
        if self._label:
            painter.setPen(QColor("#8f98a8"))
            painter.drawText(
                QRectF(0, 0, label_w, h),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                self._label,
            )

        # Segmented tactical LED blocks
        segments = 28
        seg_gap = 2
        seg_w = max(2.0, (bar_w - seg_gap * (segments - 1)) / segments)
        frac = self._norm(self._display_db)
        lit_count = int(round(frac * segments)) if frac > 0.004 else 0
        peak_frac = self._norm(self._peak_db)
        peak_idx = int(round(peak_frac * (segments - 1))) if peak_frac > 0.01 else -1

        painter.setPen(Qt.PenStyle.NoPen)
        for i in range(segments):
            sx = bar_x + i * (seg_w + seg_gap)
            ratio = (i + 1) / float(segments)
            if ratio >= 0.90:
                on_color = QColor("#ef4444")
            elif ratio >= 0.72:
                on_color = QColor("#ffd200")
            else:
                on_color = QColor("#22d3ee")

            if i < lit_count or i == peak_idx:
                painter.setBrush(on_color)
            else:
                painter.setBrush(QColor("#232730"))
            painter.drawRect(QRectF(sx, bar_y, seg_w, bar_h))

        # Monospace dB readout
        font = QFont("Consolas", 9)
        painter.setFont(font)
        painter.setPen(QColor("#9ba3b2"))
        text = "-∞ dB" if self._display_db <= self.MIN_DB + 0.1 else f"{self._display_db:5.1f} dB"
        painter.drawText(
            QRectF(bar_x + bar_w + gap, 0, readout_w, h),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
            text,
        )
        painter.end()


class SliderSpinRow(QWidget):
    """Synchronized horizontal QSlider + QSpinBox/QDoubleSpinBox row without feedback loops."""

    valueChanged = Signal(float)

    def __init__(
        self,
        label: str,
        minimum: float,
        maximum: float,
        step: float,
        value: float,
        decimals: int = 2,
        suffix: str = "",
        tooltip: str = "",
        label_width: int = 104,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._min = float(minimum)
        self._max = float(maximum)
        self._step = float(step) if step > 0 else 1.0
        self._decimals = int(decimals)
        self._syncing = False

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 2, 0, 2)
        layout.setSpacing(10)

        self.label_widget = QLabel(label)
        self.label_widget.setMinimumWidth(label_width)
        self.label_widget.setMaximumWidth(label_width + 20)
        if tooltip:
            self.label_widget.setToolTip(tooltip)
            self.setToolTip(tooltip)

        self.slider = QSlider(Qt.Orientation.Horizontal)
        steps_count = max(1, int(round((self._max - self._min) / self._step)))
        self.slider.setRange(0, steps_count)
        self.slider.setSingleStep(1)

        if self._decimals == 0:
            self.spin: QSpinBox | QDoubleSpinBox = QSpinBox()
            self.spin.setRange(int(round(self._min)), int(round(self._max)))
            self.spin.setSingleStep(max(1, int(round(self._step))))
        else:
            self.spin = QDoubleSpinBox()
            self.spin.setDecimals(self._decimals)
            self.spin.setRange(self._min, self._max)
            self.spin.setSingleStep(self._step)
        if suffix:
            self.spin.setSuffix(suffix)
        self.spin.setFixedWidth(94)

        layout.addWidget(self.label_widget)
        layout.addWidget(self.slider, 1)
        layout.addWidget(self.spin)

        self.setValue(value)

        self.slider.valueChanged.connect(self._on_slider_changed)
        self.spin.valueChanged.connect(self._on_spin_changed)

    def _to_slider(self, val: float) -> int:
        idx = int(round((val - self._min) / self._step))
        return max(self.slider.minimum(), min(self.slider.maximum(), idx))

    def _from_slider(self, idx: int) -> float:
        val = self._min + idx * self._step
        val = max(self._min, min(self._max, val))
        return float(round(val)) if self._decimals == 0 else round(val, self._decimals)

    def value(self) -> float:
        return float(self.spin.value())

    def setValue(self, val: float) -> None:
        clamped = max(self._min, min(self._max, float(val)))
        self._syncing = True
        try:
            if isinstance(self.spin, QSpinBox):
                self.spin.setValue(int(round(clamped)))
            else:
                self.spin.setValue(round(clamped, self._decimals))
            self.slider.setValue(self._to_slider(clamped))
        finally:
            self._syncing = False

    def _on_slider_changed(self, idx: int) -> None:
        if self._syncing:
            return
        val = self._from_slider(idx)
        self._syncing = True
        try:
            if isinstance(self.spin, QSpinBox):
                self.spin.setValue(int(round(val)))
            else:
                self.spin.setValue(val)
        finally:
            self._syncing = False
        self.valueChanged.emit(float(self.spin.value()))

    def _on_spin_changed(self, val) -> None:
        if self._syncing:
            return
        fval = float(val)
        self._syncing = True
        try:
            self.slider.setValue(self._to_slider(fval))
        finally:
            self._syncing = False
        self.valueChanged.emit(fval)


class HotkeyManager(QAbstractNativeEventFilter):
    """Win32 global hotkey manager using RegisterHotKey/UnregisterHotKey with graceful conflict reporting."""

    DEFAULT_BINDINGS: tuple[tuple[int, str, int, int, str], ...] = (
        (0x4101, "Alt+S", MOD_ALT | MOD_NOREPEAT, ord("S"), "toggle_vc"),
        (0x4102, "Alt+B", MOD_ALT | MOD_NOREPEAT, ord("B"), "toggle_bypass"),
        (0x4103, "Alt+M", MOD_ALT | MOD_NOREPEAT, ord("M"), "toggle_mute"),
        (0x4104, "Alt+1", MOD_ALT | MOD_NOREPEAT, ord("1"), "slot_0"),
        (0x4105, "Alt+2", MOD_ALT | MOD_NOREPEAT, ord("2"), "slot_1"),
        (0x4106, "Alt+3", MOD_ALT | MOD_NOREPEAT, ord("3"), "slot_2"),
        (0x4107, "Alt+4", MOD_ALT | MOD_NOREPEAT, ord("4"), "slot_3"),
    )

    def __init__(self, on_action: Callable[[str], None] | None = None) -> None:
        super().__init__()
        self._on_action = on_action
        self._registered_ids: dict[int, str] = {}
        self._id_to_action: dict[int, str] = {}
        self._user32 = None
        if sys.platform == "win32":
            from ctypes import wintypes

            u32 = ctypes.WinDLL("user32", use_last_error=True)
            u32.RegisterHotKey.argtypes = [
                wintypes.HWND,
                ctypes.c_int,
                wintypes.UINT,
                wintypes.UINT,
            ]
            u32.RegisterHotKey.restype = wintypes.BOOL
            u32.UnregisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int]
            u32.UnregisterHotKey.restype = wintypes.BOOL
            self._user32 = u32

    def set_callback(self, on_action: Callable[[str], None] | None) -> None:
        self._on_action = on_action

    def _register_native(self, hid: int, mods: int, vk: int) -> bool:
        if sys.platform != "win32" or self._user32 is None:
            return False
        try:
            return bool(self._user32.RegisterHotKey(None, int(hid), int(mods), int(vk)))
        except Exception:
            return False

    def _unregister_native(self, hid: int) -> bool:
        if sys.platform != "win32" or self._user32 is None:
            return False
        try:
            return bool(self._user32.UnregisterHotKey(None, int(hid)))
        except Exception:
            return False

    def register_defaults(self) -> tuple[list[str], list[str]]:
        """Register default global hotkeys; returns (registered_labels, conflict_labels). Never raises."""
        self.unregister_all()
        registered: list[str] = []
        conflicts: list[str] = []
        for hid, label, mods, vk, action in self.DEFAULT_BINDINGS:
            ok = False
            try:
                ok = bool(self._register_native(hid, mods, vk))
            except Exception:
                ok = False
            if ok:
                self._registered_ids[hid] = label
                self._id_to_action[hid] = action
                registered.append(label)
            else:
                conflicts.append(label)
        return registered, conflicts

    def unregister_all(self) -> None:
        for hid in list(self._registered_ids):
            try:
                self._unregister_native(hid)
            except Exception:
                pass
        self._registered_ids.clear()
        self._id_to_action.clear()

    def nativeEventFilter(self, eventType, message):
        if sys.platform == "win32" and eventType in (b"windows_generic_MSG", b"windows_dispatcher_MSG"):
            try:
                from ctypes import wintypes

                msg = ctypes.cast(int(message), ctypes.POINTER(wintypes.MSG)).contents
                if msg.message == WM_HOTKEY:
                    action = self._id_to_action.get(int(msg.wParam))
                    if action and self._on_action is not None:
                        cb = self._on_action
                        QTimer.singleShot(0, lambda a=action, f=cb: f(a))
                        return True, 0
            except Exception:
                pass
        return False, 0
