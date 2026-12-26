"""UI component tests, hotkey conflict handling, and app.py --check verification."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from PySide6.QtWidgets import QApplication, QSpinBox, QDoubleSpinBox

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _ensure_qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication(["pytest"])
    assert isinstance(app, QApplication)
    return app


def test_hotkey_manager_handles_win32_registration_conflict(monkeypatch):
    """Review Focus #5: Win32 RegisterHotKey failure must be caught gracefully and reported."""
    _ensure_qapp()
    from ui.widgets import HotkeyManager

    triggered: list[str] = []
    mgr = HotkeyManager(on_action=triggered.append)

    # Simulate another Windows app already owning Alt+S (VK_S = 0x53) and Alt+1 (0x31)
    conflict_vks = {ord("S"), ord("1")}
    unregistered: list[int] = []

    def fake_register(hid: int, mods: int, vk: int) -> bool:
        return vk not in conflict_vks

    def fake_unregister(hid: int) -> bool:
        unregistered.append(hid)
        return True

    monkeypatch.setattr(mgr, "_register_native", fake_register)
    monkeypatch.setattr(mgr, "_unregister_native", fake_unregister)

    registered, conflicts = mgr.register_defaults()

    assert "Alt+S" in conflicts
    assert "Alt+1" in conflicts
    assert "Alt+S" not in registered
    assert "Alt+1" not in registered
    for expected_ok in ("Alt+B", "Alt+M", "Alt+2", "Alt+3", "Alt+4"):
        assert expected_ok in registered
        assert expected_ok not in conflicts

    mgr.unregister_all()
    assert len(unregistered) == len(registered)


def test_vu_meter_and_slider_spin_widgets():
    """Verify VUMeterWidget clamping/peak-hold and SliderSpinRow bi-directional sync."""
    _ensure_qapp()
    from ui.widgets import SliderSpinRow, VUMeterWidget

    # VUMeterWidget clamping and peak-hold
    vu = VUMeterWidget("输入麦克风")
    vu.resize(260, 28)
    vu.set_level(-95.0)
    assert vu.level_db == -60.0
    vu.set_level(-18.5)
    assert vu.level_db == -18.5
    assert vu.peak_db >= -18.5
    vu.set_level(15.0)
    assert vu.level_db == 0.0
    assert vu.peak_db == 0.0
    # Ensure paint path executes cleanly
    vu.grab()

    # SliderSpinRow float mode
    float_row = SliderSpinRow(
        label="切分块",
        minimum=0.08,
        maximum=0.80,
        step=0.02,
        value=0.16,
        decimals=2,
        suffix=" s",
    )
    assert isinstance(float_row.spin, QDoubleSpinBox)
    seen_float: list[float] = []
    float_row.valueChanged.connect(seen_float.append)

    float_row.setValue(0.32)
    assert abs(float_row.value() - 0.32) < 1e-6
    # Programmatic setValue should not trigger runaway emissions
    assert len(seen_float) == 0

    float_row.spin.setValue(0.40)
    assert abs(float_row.value() - 0.40) < 1e-6
    assert len(seen_float) == 1
    assert abs(seen_float[0] - 0.40) < 1e-6

    # Moving slider updates spinbox and emits exactly once
    float_row.slider.setValue(float_row.slider.value() + 2)
    assert len(seen_float) == 2
    assert abs(float_row.value() - float_row.spin.value()) < 1e-6

    # SliderSpinRow integer mode
    int_row = SliderSpinRow(
        label="变调",
        minimum=-24,
        maximum=24,
        step=1,
        value=0,
        decimals=0,
        suffix=" 半音",
    )
    assert isinstance(int_row.spin, QSpinBox)
    seen_int: list[float] = []
    int_row.valueChanged.connect(seen_int.append)
    int_row.spin.setValue(6)
    assert int_row.value() == 6.0
    assert seen_int == [6.0]


def test_app_check_mode_passes():
    """Verify `python app.py --check` boots cleanly, validates all pages/engines, and exits 0."""
    proc = subprocess.run(
        [sys.executable, "-X", "utf8", str(ROOT / "app.py"), "--check"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf8",
        timeout=60,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "CHECK OK" in proc.stdout or "OK" in proc.stdout


def test_live_vc_startup_error_event_recovers_to_idle_and_stops_worker(tmp_path, monkeypatch):
    """Critical fix #1: startup 'error' event while 'loading' must recover to 'idle', stop worker, and keep error banner."""
    import time
    import coordinator
    import roles
    from ui.live_vc_page import LiveVcPage

    app = _ensure_qapp()
    monkeypatch.setattr(roles, "LIB", tmp_path)

    class _FakeLiveCtrl:
        def __init__(self) -> None:
            self._alive = True
            self._engine = "rvc"
            self.stop_calls = 0
            self._queue: list[dict] = [{"ok": False, "event": "error", "error": "CUDA out of memory"}]

        def alive(self) -> bool:
            return self._alive

        def active_engine(self) -> str | None:
            return self._engine if self._alive else None

        def poll_events(self) -> list[dict]:
            evs = list(self._queue)
            self._queue.clear()
            return evs

        def stop(self) -> None:
            self.stop_calls += 1
            self._alive = False

        def update_params(self, params: dict) -> None:
            pass

    coord = coordinator.StudioCoordinator(
        workers={},
        lock_path=tmp_path / "gpu.lock",
        out_dir=tmp_path / "out",
        log_path=tmp_path / "last.log",
        reg_path=tmp_path / "resident.json",
    )
    fake_ctrl = _FakeLiveCtrl()
    page = LiveVcPage(coord, fake_ctrl)  # type: ignore[arg-type]
    try:
        page._set_state("loading")
        page._poll_timer.start()
        page._poll_worker_events()

        deadline = time.monotonic() + 3.0
        while (page.vc_state != "idle" or page._active_workers) and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.01)

        assert fake_ctrl.stop_calls == 1
        assert fake_ctrl.alive() is False
        assert page.vc_state == "idle"
        assert page.start_btn.isEnabled() is True
        assert not page._poll_timer.isActive()
        assert "CUDA out of memory" in page.status_banner.text()
    finally:
        page.shutdown()


def test_live_vc_flush_and_reset_params_skip_cross_engine_forwarding(tmp_path, monkeypatch):
    """Important fix #3: editing or resetting params on another engine tab must not leak to the live worker."""
    import coordinator
    import roles
    from ui.live_vc_page import LiveVcPage

    _ensure_qapp()
    monkeypatch.setattr(roles, "LIB", tmp_path)

    class _FakeLiveCtrl:
        def __init__(self) -> None:
            self.updated: list[dict] = []

        def alive(self) -> bool:
            return True

        def active_engine(self) -> str:
            return "rvc"

        def poll_events(self) -> list[dict]:
            return []

        def update_params(self, params: dict) -> None:
            self.updated.append(dict(params))

        def stop(self) -> None:
            pass

    coord = coordinator.StudioCoordinator(
        workers={},
        lock_path=tmp_path / "gpu.lock",
        out_dir=tmp_path / "out",
        log_path=tmp_path / "last.log",
        reg_path=tmp_path / "resident.json",
    )
    fake_ctrl = _FakeLiveCtrl()
    page = LiveVcPage(coord, fake_ctrl)  # type: ignore[arg-type]
    try:
        # Switch UI to seedvc while live worker is running rvc
        page.select_engine("seedvc", persist=False)
        page._flush_params()
        page._reset_params()
        assert fake_ctrl.updated == [], f"Cross-engine params leaked: {fake_ctrl.updated}"

        # Switch UI back to matching rvc engine -> forwarding works
        page.select_engine("rvc", persist=False)
        page._flush_params()
        assert len(fake_ctrl.updated) == 1
    finally:
        page.shutdown()


def test_main_window_shutdown_is_idempotent(tmp_path, monkeypatch):
    """Important fix #4: repeated MainWindow.shutdown() calls must only execute teardown once."""
    import roles
    from ui.main_window import MainWindow

    _ensure_qapp()
    monkeypatch.setattr(roles, "LIB", tmp_path)

    win = MainWindow(check_mode=True)
    calls = 0
    orig_live_shutdown = win.live_page.shutdown

    def _counted_shutdown():
        nonlocal calls
        calls += 1
        orig_live_shutdown()

    monkeypatch.setattr(win.live_page, "shutdown", _counted_shutdown)

    win.shutdown()
    win.shutdown()
    win.close()

    assert calls == 1


def test_live_vc_toggle_guards_state_sync_and_monitor_warning(tmp_path, monkeypatch):
    """Verify bypass/mute guards while loading, mute/bypass desync protection, and monitor warning surfacing."""
    import coordinator
    import roles
    from ui.live_vc_page import LiveVcPage

    _ensure_qapp()
    monkeypatch.setattr(roles, "LIB", tmp_path)

    class _FakeLiveCtrl:
        def __init__(self) -> None:
            self.calls: list[tuple[str, bool]] = []
            self._queue: list[dict] = []

        def alive(self) -> bool:
            return True

        def active_engine(self) -> str:
            return "rvc"

        def poll_events(self) -> list[dict]:
            evs = list(self._queue)
            self._queue.clear()
            return evs

        def set_bypass(self, on: bool) -> None:
            self.calls.append(("bypass", on))

        def set_mute(self, on: bool) -> None:
            self.calls.append(("mute", on))

        def stop(self) -> None:
            pass

    coord = coordinator.StudioCoordinator(
        workers={},
        lock_path=tmp_path / "gpu.lock",
        out_dir=tmp_path / "out",
        log_path=tmp_path / "last.log",
        reg_path=tmp_path / "resident.json",
    )
    fake_ctrl = _FakeLiveCtrl()
    page = LiveVcPage(coord, fake_ctrl)  # type: ignore[arg-type]
    try:
        # While loading, bypass & mute must be blocked and reset unchecked
        page._set_state("loading")
        page.bypass_btn.setChecked(True)
        page.toggle_bypass()
        page.mute_btn.setChecked(True)
        page.toggle_mute()
        assert fake_ctrl.calls == []
        assert page.bypass_btn.isChecked() is False
        assert page.mute_btn.isChecked() is False

        # Muted state unchecks bypass_btn; enabling bypass while muted clears mute first
        page._set_state("bypass")
        assert page.bypass_btn.isChecked() is True
        page._set_state("muted")
        assert page.bypass_btn.isChecked() is False
        assert page.mute_btn.isChecked() is True
        page.toggle_bypass()
        assert fake_ctrl.calls == [("mute", False), ("bypass", True)]

        # Non-fatal monitor error on running/monitor_updated surfaces in status_banner
        fake_ctrl._queue.append(
            {"ok": True, "event": "state", "state": "running", "sample_rate": 48000, "monitor_error": "Device busy"}
        )
        page._poll_worker_events()
        assert page.vc_state == "running"
        assert "Device busy" in page.status_banner.text()

        fake_ctrl._queue.append({"ok": True, "event": "monitor_updated", "monitor_error": "Unplugged"})
        page._poll_worker_events()
        assert "Unplugged" in page.status_banner.text()
    finally:
        page.shutdown()


def test_tts_bert_seed_lock_toggle_controls_passed_seed(tmp_path, monkeypatch):
    """Verify BertVITS2pp only passes seed when bert_seed_lock is checked."""
    import time
    import coordinator
    import roles
    from ui.tts_page import TtsPage

    app = _ensure_qapp()
    monkeypatch.setattr(roles, "LIB", tmp_path)
    monkeypatch.setattr(roles, "bert_available", lambda: True)
    monkeypatch.setattr(roles, "catalog", lambda kind: {"测试角色": {"checkpoint": tmp_path / "ckpt.pt"}})

    captured_seeds: list[int | None] = []

    class _FakeCoord(coordinator.StudioCoordinator):
        def synth_bert(self, role, text, lang_label, params, target):
            captured_seeds.append(params.get("seed"))
            return {"ok": True}

    class _FakeLiveCtrl:
        def alive(self) -> bool:
            return False

    coord = _FakeCoord(
        workers={},
        lock_path=tmp_path / "gpu.lock",
        out_dir=tmp_path / "out",
        log_path=tmp_path / "last.log",
        reg_path=tmp_path / "resident.json",
    )
    monkeypatch.setattr(coordinator, "OUT", tmp_path / "out")
    page = TtsPage(coord, _FakeLiveCtrl())  # type: ignore[arg-type]
    try:
        # Select BertVITS2pp engine
        for i in range(page.engine_combo.count()):
            if page.engine_combo.itemData(i) == "bert":
                page.engine_combo.setCurrentIndex(i)
                break
        page.text_edit.setPlainText("你好世界")
        page.bert_autoplay.setChecked(False)
        page.bert_seed.setText("12345")

        # 1. Lock unchecked -> seed must be None
        page.bert_seed_lock.setChecked(False)
        page.start_synthesis()
        deadline = time.monotonic() + 3.0
        while page._workers and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.01)

        # 2. Lock checked -> seed must be 12345
        page.bert_seed_lock.setChecked(True)
        page.start_synthesis()
        deadline = time.monotonic() + 3.0
        while page._workers and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.01)

        assert captured_seeds == [None, 12345]
    finally:
        page.shutdown()


def test_no_wheel_combo_box_ignores_wheel_events():
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QWheelEvent
    from ui.widgets import NoWheelComboBox

    _ensure_qapp()
    combo = NoWheelComboBox()
    combo.addItems(["A", "B", "C"])
    combo.setCurrentIndex(0)

    ev = QWheelEvent(
        QPointF(5, 5),
        QPointF(5, 5),
        QPoint(0, 0),
        QPoint(0, -120),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    combo.wheelEvent(ev)
    assert combo.currentIndex() == 0
    assert not ev.isAccepted()


