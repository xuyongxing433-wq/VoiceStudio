"""Main window with sidebar navigation, top telemetry bar, system tray, and global hotkeys."""
from __future__ import annotations

import os
import socket
import subprocess
import sys
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QCloseEvent, QIcon
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMenu,
    QPushButton,
    QStackedWidget,
    QSystemTrayIcon,
    QVBoxLayout,
    QWidget,
)

import coordinator
import roles
from ui.live_vc_page import ENGINE_LABEL_MAP, LiveVcPage
from ui.offline_vc_page import OfflineVcPage
from ui.roles_page import RolesPage
from ui.theme import apply_theme, make_tray_icon
from ui.tts_page import TtsPage
from ui.widgets import HazardStripeBar, HotkeyManager, TaskWorker

CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _query_vram_text() -> str:
    """Query GPU VRAM via nvidia-smi in a lightweight subprocess (called off the UI thread)."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            creationflags=CREATE_NO_WINDOW,
            timeout=2.0,
            text=True,
            encoding="utf8",
        ).strip()
        first = out.splitlines()[0].strip() if out else ""
        parts = [p.strip() for p in first.split(",")]
        if len(parts) >= 2:
            used_gb = float(parts[0]) / 1024.0
            tot_gb = float(parts[1]) / 1024.0
            return f"显存 {used_gb:.1f} / {tot_gb:.1f} GB"
    except Exception:
        pass
    return "显存 --"


class MainWindow(QMainWindow):
    """VoiceStudio native PySide6 main application window."""

    def __init__(self, *, check_mode: bool = False, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.check_mode = bool(check_mode)
        self._quitting = False
        self._shut_down = False
        self._vram_worker: TaskWorker | None = None

        self.coord = coordinator.StudioCoordinator()
        self.live_ctrl = coordinator.LiveVcController(self.coord)
        self._vc_config = roles.load_vc_config()
        self._theme_mode: str = str(self._vc_config.get("theme", "dark"))

        self.setWindowTitle("声线工作台 · VoiceStudio")
        ico_path = roles.ROOT / "launcher" / "voicestudio.ico"
        if ico_path.is_file():
            self.setWindowIcon(QIcon(str(ico_path)))
        else:
            self.setWindowIcon(make_tray_icon("idle"))

        self._build_ui()
        self._apply_initial_geometry()

        # Connect cross-page signals
        self.roles_page.rolesChanged.connect(self._on_roles_changed)
        self.live_page.stateChanged.connect(self._on_vc_state_changed)
        self.live_page.telemetryUpdated.connect(self._on_vc_telemetry)
        self.live_page.engineChanged.connect(self._on_engine_changed)

        # Apply saved theme
        app = QApplication.instance()
        if isinstance(app, QApplication):
            apply_theme(app, self._theme_mode)
        self._update_theme_btn_text()

        # Global hotkeys & tray icon (skip native OS side effects in --check mode)
        self.hotkey_mgr = HotkeyManager(on_action=self._handle_hotkey_action)
        self.tray_icon: QSystemTrayIcon | None = None
        self._tray_menu: QMenu | None = None
        if not self.check_mode:
            self._setup_hotkeys()
            self._setup_tray()

        # Lightweight GPU VRAM poll timer (every 3s, runs off UI thread)
        self._vram_timer = QTimer(self)
        self._vram_timer.setInterval(3000)
        self._vram_timer.timeout.connect(self._poll_vram)
        if not self.check_mode:
            self._vram_timer.start()
            QTimer.singleShot(300, self._poll_vram)

    def _build_ui(self) -> None:
        central = QWidget()
        central.setObjectName("CentralRoot")
        self.setCentralWidget(central)

        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # --- Left Fixed-Width Sidebar (196px) ---
        sidebar = QFrame()
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(196)
        side_lay = QVBoxLayout(sidebar)
        side_lay.setContentsMargins(12, 16, 12, 14)
        side_lay.setSpacing(6)

        brand = QLabel("声线工作台")
        brand.setObjectName("BrandTitle")
        side_lay.addWidget(brand)

        sub = QLabel("PRTS // AUDIO-LINK")
        sub.setObjectName("BrandSub")
        side_lay.addWidget(sub)
        side_lay.addWidget(HazardStripeBar(height=4, accent="#ffd200"))
        side_lay.addSpacing(10)

        self.nav_group = QButtonGroup(self)
        self.nav_group.setExclusive(True)
        self.nav_buttons: list[QPushButton] = []
        nav_labels = (
            "01  实时变声",
            "02  角色配音",
            "03  翻唱与离线",
            "04  音色库管理",
        )
        for idx, text in enumerate(nav_labels):
            btn = QPushButton(text)
            btn.setCheckable(True)
            btn.setProperty("navBtn", True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _c=False, i=idx: self.switch_page(i))
            self.nav_group.addButton(btn, idx)
            self.nav_buttons.append(btn)
            side_lay.addWidget(btn)

        side_lay.addStretch(1)

        # Bottom utility actions
        self.web_btn = QPushButton("网页工作台 7865")
        self.web_btn.setProperty("sideAction", True)
        self.web_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.web_btn.clicked.connect(self._open_web_studio)
        side_lay.addWidget(self.web_btn)

        self.theme_btn = QPushButton("切换浅色主题")
        self.theme_btn.setProperty("sideAction", True)
        self.theme_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.theme_btn.clicked.connect(self.toggle_theme)
        side_lay.addWidget(self.theme_btn)

        self.log_btn = QPushButton("打开日志")
        self.log_btn.setProperty("sideAction", True)
        self.log_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.log_btn.clicked.connect(self._open_log)
        side_lay.addWidget(self.log_btn)

        root.addWidget(sidebar)

        # --- Right Pane: Top Telemetry Bar + Stacked Pages ---
        right_col = QVBoxLayout()
        right_col.setContentsMargins(0, 0, 0, 0)
        right_col.setSpacing(0)

        topbar = QFrame()
        topbar.setObjectName("TopBar")
        topbar.setFixedHeight(44)
        top_lay = QHBoxLayout(topbar)
        top_lay.setContentsMargins(16, 6, 16, 6)
        top_lay.setSpacing(10)

        self.engine_pill = QLabel(
            f"引擎: {ENGINE_LABEL_MAP.get(self._vc_config.get('live_engine', 'rvc'), 'RVC v2')}"
        )
        self.engine_pill.setObjectName("TelemetryPill")
        top_lay.addWidget(self.engine_pill)

        self.vram_pill = QLabel("显存 --")
        self.vram_pill.setObjectName("TelemetryPill")
        top_lay.addWidget(self.vram_pill)

        self.latency_pill = QLabel("延迟 -- ms")
        self.latency_pill.setObjectName("TelemetryPill")
        top_lay.addWidget(self.latency_pill)

        top_lay.addStretch(1)

        self.hotkey_warn_label = QLabel("")
        self.hotkey_warn_label.setObjectName("WarnLabel")
        self.hotkey_warn_label.hide()
        top_lay.addWidget(self.hotkey_warn_label)

        sys_tag = QLabel("PRTS // TERMINAL")
        sys_tag.setObjectName("CodeTag")
        top_lay.addWidget(sys_tag)

        right_col.addWidget(topbar)

        # Stacked Pages
        self.stack = QStackedWidget()
        self.live_page = LiveVcPage(self.coord, self.live_ctrl, self)
        self.tts_page = TtsPage(self.coord, self.live_ctrl, self)
        self.offline_page = OfflineVcPage(self.coord, self.live_ctrl, self)
        self.roles_page = RolesPage(self)

        self.stack.addWidget(self.live_page)
        self.stack.addWidget(self.tts_page)
        self.stack.addWidget(self.offline_page)
        self.stack.addWidget(self.roles_page)
        right_col.addWidget(self.stack, 1)

        root.addLayout(right_col, 1)
        self.switch_page(0)

    def _apply_initial_geometry(self) -> None:
        screen = QApplication.primaryScreen()
        if screen is not None:
            avail = screen.availableGeometry()
            w = min(1100, max(860, avail.width() - 48))
            h = min(740, max(580, avail.height() - 48))
            if h > avail.height():
                h = avail.height()
            if w > avail.width():
                w = avail.width()
            self.setMinimumSize(min(840, w), min(540, h))
            self.resize(w, h)
        else:
            self.setMinimumSize(840, 560)
            self.resize(1060, 700)

    def switch_page(self, index: int) -> None:
        if 0 <= index < self.stack.count():
            self.stack.setCurrentIndex(index)
            self.nav_buttons[index].setChecked(True)

    # ---------------- Global Hotkeys & Tray ----------------

    def _setup_hotkeys(self) -> None:
        app = QApplication.instance()
        if app is not None:
            app.installNativeEventFilter(self.hotkey_mgr)
        _registered, conflicts = self.hotkey_mgr.register_defaults()
        if conflicts:
            self.hotkey_warn_label.setText(f"热键冲突（已被占用）: {', '.join(conflicts)}")
            self.hotkey_warn_label.setToolTip("其他 Windows 程序已注册这些全局快捷键，其余快捷键仍可正常使用。")
            self.hotkey_warn_label.show()

    def _handle_hotkey_action(self, action: str) -> None:
        if action == "toggle_vc":
            self.live_page.toggle_vc()
        elif action == "toggle_bypass":
            self.live_page.toggle_bypass()
        elif action == "toggle_mute":
            self.live_page.toggle_mute()
        elif action.startswith("slot_"):
            try:
                idx = int(action.split("_", 1)[1])
                self.live_page.activate_quick_slot(idx)
            except ValueError:
                pass

    def _setup_tray(self) -> None:
        if not QSystemTrayIcon.isSystemTrayAvailable():
            return
        tray = QSystemTrayIcon(make_tray_icon("idle"), self)
        tray.setToolTip("声线工作台 · 待机")

        menu = QMenu(self)
        self._tray_menu = menu
        act_show = menu.addAction("显示主窗口")
        act_show.triggered.connect(self.restore_and_activate)
        menu.addSeparator()

        self._tray_toggle_act = menu.addAction("开始/停止变声 (Alt+S)")
        self._tray_toggle_act.triggered.connect(self.live_page.toggle_vc)

        self._tray_bypass_act = menu.addAction("原声直通 (Alt+B)")
        self._tray_bypass_act.triggered.connect(self.live_page.toggle_bypass)

        self._tray_mute_act = menu.addAction("静音 (Alt+M)")
        self._tray_mute_act.triggered.connect(self.live_page.toggle_mute)

        menu.addSeparator()
        act_quit = menu.addAction("退出程序")
        act_quit.triggered.connect(self.quit_application)

        tray.setContextMenu(menu)
        tray.activated.connect(self._on_tray_activated)
        tray.show()
        self.tray_icon = tray

    def _on_tray_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason in (
            QSystemTrayIcon.ActivationReason.DoubleClick,
            QSystemTrayIcon.ActivationReason.Trigger,
        ):
            self.restore_and_activate()

    def restore_and_activate(self) -> None:
        self.showNormal()
        self.raise_()
        self.activateWindow()

    # ---------------- Telemetry & Signals ----------------

    def _on_roles_changed(self) -> None:
        self.live_page.refresh_roles()
        self.tts_page.refresh_roles()
        self.offline_page.refresh_roles()

    def _on_engine_changed(self, label: str) -> None:
        self.engine_pill.setText(f"引擎: {label}")

    def _on_vc_state_changed(self, state: str) -> None:
        if self.tray_icon is not None:
            self.tray_icon.setIcon(make_tray_icon(state))
            state_txt = {
                "idle": "待机",
                "loading": "加载中",
                "running": "变声中",
                "bypass": "原声直通",
                "muted": "已静音",
            }.get(state, state)
            self.tray_icon.setToolTip(f"声线工作台 · {state_txt}")
        if state == "idle":
            self.latency_pill.setText("延迟 -- ms")

    def _on_vc_telemetry(self, infer_ms: float, block_ms: float, _xruns: int) -> None:
        self.latency_pill.setText(f"延迟 {infer_ms:.0f} / {block_ms:.0f} ms")

    def _poll_vram(self) -> None:
        if self._vram_worker is not None and self._vram_worker.isRunning():
            return
        w = TaskWorker(_query_vram_text)
        w.finished_ok.connect(lambda txt: self.vram_pill.setText(str(txt)))
        w.finished.connect(self._clear_vram_worker)
        self._vram_worker = w
        w.start()

    def _clear_vram_worker(self) -> None:
        w = self._vram_worker
        self._vram_worker = None
        if w is not None:
            w.deleteLater()

    # ---------------- Sidebar Utilities ----------------

    def _update_theme_btn_text(self) -> None:
        self.theme_btn.setText("切换浅色主题" if self._theme_mode == "dark" else "切换深色主题")

    def toggle_theme(self) -> None:
        self._theme_mode = "light" if self._theme_mode == "dark" else "dark"
        app = QApplication.instance()
        if isinstance(app, QApplication):
            apply_theme(app, self._theme_mode)
        self._update_theme_btn_text()
        try:
            self._vc_config = roles.save_vc_config({"theme": self._theme_mode})
        except OSError:
            pass

    def _open_web_studio(self) -> None:
        try:
            with socket.create_connection(("127.0.0.1", 7865), timeout=0.3):
                os.startfile("http://127.0.0.1:7865/")
                return
        except OSError:
            pass
        pyw = Path(sys.executable).with_name("pythonw.exe")
        py = pyw if pyw.is_file() else Path(sys.executable)
        try:
            subprocess.Popen(
                [str(py), "-X", "utf8", str(roles.ROOT / "web_studio.py"), "--open-browser"],
                cwd=roles.ROOT,
                env=dict(os.environ, PYTHONUTF8="1"),
            )
        except OSError:
            pass

    def _open_log(self) -> None:
        coordinator.LOG.parent.mkdir(parents=True, exist_ok=True)
        if not coordinator.LOG.exists():
            coordinator.LOG.write_text("", encoding="utf8")
        try:
            os.startfile(str(coordinator.LOG))
        except OSError:
            pass

    # ---------------- Close & Shutdown ----------------

    def closeEvent(self, event: QCloseEvent) -> None:
        cfg = roles.load_vc_config()
        if (
            not self._quitting
            and not self.check_mode
            and self.tray_icon is not None
            and self.tray_icon.isVisible()
            and cfg.get("minimize_to_tray", True)
        ):
            self.hide()
            self.tray_icon.showMessage(
                "声线工作台",
                "已最小化到系统托盘，双击图标可恢复窗口；右键菜单可退出程序。",
                QSystemTrayIcon.MessageIcon.Information,
                2500,
            )
            event.ignore()
            return
        self.shutdown()
        event.accept()
        if not self.check_mode:
            app = QApplication.instance()
            if app is not None:
                app.quit()

    def quit_application(self) -> None:
        self._quitting = True
        self.shutdown()
        self.close()
        app = QApplication.instance()
        if app is not None:
            app.quit()

    def shutdown(self) -> None:
        if self._shut_down:
            return
        self._shut_down = True
        self._vram_timer.stop()
        vram_w = self._vram_worker
        if vram_w is not None and vram_w.isRunning():
            vram_w.wait(3000)
        self.hotkey_mgr.unregister_all()
        app = QApplication.instance()
        if app is not None:
            try:
                app.removeNativeEventFilter(self.hotkey_mgr)
            except Exception:
                pass
        self.live_page.shutdown()
        self.tts_page.shutdown()
        self.offline_page.shutdown()
        self.roles_page.shutdown()
        try:
            self.coord._stop_all_residents()
        except Exception:
            pass
        if self.tray_icon is not None:
            self.tray_icon.hide()
