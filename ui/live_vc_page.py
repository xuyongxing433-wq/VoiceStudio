"""Live real-time voice conversion page (centerpiece landing view)."""
from __future__ import annotations

import dataclasses
from typing import Any

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

import coordinator
import roles
from vc_engine.base import VCParams, list_audio_devices

from ui.widgets import HazardStripeBar, NoWheelComboBox, SliderSpinRow, TaskWorker, VUMeterWidget

ENGINE_SPECS: tuple[tuple[str, str, str], ...] = (
    ("rvc", "RVC v2", "RVC"),
    ("seedvc", "Seed-VC 零样本", "Seed"),
    ("vc63", "DDSP 6.3", "6.3"),
    ("vc", "DDSP 6.1", "6.1"),
)
ENGINE_LABEL_MAP: dict[str, str] = {k: label for k, label, _ in ENGINE_SPECS}
ENGINE_SHORT_MAP: dict[str, str] = {k: short for k, _, short in ENGINE_SPECS}

STATE_LABELS: dict[str, str] = {
    "idle": "待机",
    "loading": "加载中…",
    "stopping": "停止中…",
    "running": "变声中",
    "bypass": "原声直通",
    "muted": "已静音",
}


class LiveVcPage(QWidget):
    """Real-time low-latency VC control console."""

    stateChanged = Signal(str)
    telemetryUpdated = Signal(float, float, int)
    engineChanged = Signal(str)

    def __init__(
        self,
        coord: coordinator.StudioCoordinator,
        live_ctrl: coordinator.LiveVcController,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.coord = coord
        self.live_ctrl = live_ctrl

        self._vc_config: dict[str, Any] = roles.load_vc_config()
        self._active_engine: str = str(self._vc_config.get("live_engine", "rvc"))
        if self._active_engine not in roles.LIVE_ENGINES:
            self._active_engine = "rvc"
        self._vc_state: str = "idle"
        self._loading_params: bool = False
        self._loading_devices: bool = False
        self._active_workers: list[TaskWorker] = []

        self._devices_info: dict[str, Any] = {
            "inputs": [],
            "outputs": [],
            "default_input": None,
            "default_output": None,
        }

        self._build_ui()

        # Debounce timer for preset persistence + live parameter forwarding
        self._param_debounce = QTimer(self)
        self._param_debounce.setSingleShot(True)
        self._param_debounce.setInterval(180)
        self._param_debounce.timeout.connect(self._flush_params)

        # Telemetry polling timer (~30 Hz)
        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(33)
        self._poll_timer.timeout.connect(self._poll_worker_events)

        self.refresh_devices(initial=True)
        self.select_engine(self._active_engine, persist=False)
        self._refresh_quick_slots_ui()

    @property
    def active_engine(self) -> str:
        return self._active_engine

    @property
    def vc_state(self) -> str:
        return self._vc_state

    def _make_card(self, title: str | None = None, *, hero: bool = False) -> tuple[QFrame, QVBoxLayout]:
        card = QFrame()
        card.setObjectName("HeroCard" if hero else "Card")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(8)
        if title:
            lbl = QLabel(title)
            lbl.setObjectName("SectionTitle")
            lay.addWidget(lbl)
        return card, lay

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        outer.addWidget(scroll)

        content = QWidget()
        root = QVBoxLayout(content)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(12)
        scroll.setWidget(content)

        # --- Card 1: Engine Selector + Role Picker + 4 Quick Slots ---
        engine_card, engine_lay = self._make_card()

        eng_tag = QLabel("UNIT-01 // ENGINE & VOICE")
        eng_tag.setObjectName("CodeTag")
        engine_lay.addWidget(eng_tag)

        eng_row = QHBoxLayout()
        eng_row.setSpacing(8)
        eng_lbl = QLabel("变声引擎")
        eng_lbl.setObjectName("SectionTitle")
        eng_row.addWidget(eng_lbl)
        eng_row.addSpacing(6)

        self.engine_group = QButtonGroup(self)
        self.engine_group.setExclusive(True)
        self.engine_buttons: dict[str, QPushButton] = {}
        for key, label, _ in ENGINE_SPECS:
            btn = QPushButton(label)
            btn.setCheckable(True)
            btn.setProperty("segmented", True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _checked=False, k=key: self.select_engine(k, persist=True))
            self.engine_group.addButton(btn)
            self.engine_buttons[key] = btn
            eng_row.addWidget(btn)
        eng_row.addStretch(1)
        engine_lay.addLayout(eng_row)

        role_row = QHBoxLayout()
        role_row.setSpacing(8)
        role_row.addWidget(QLabel("目标音色"))
        self.role_combo = NoWheelComboBox()
        self.role_combo.setMinimumWidth(240)
        self.role_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.role_combo.currentTextChanged.connect(self._on_role_changed)
        role_row.addWidget(self.role_combo, 1)

        self.pin_btn = QPushButton("固定到槽位 ▾")
        self.pin_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.pin_btn.clicked.connect(self._show_pin_menu)
        role_row.addWidget(self.pin_btn)
        engine_lay.addLayout(role_row)

        # 4 Pinned Quick Slots (Alt+1..4)
        slots_grid = QGridLayout()
        slots_grid.setContentsMargins(0, 2, 0, 0)
        slots_grid.setSpacing(8)
        self.slot_buttons: list[QPushButton] = []
        for idx in range(4):
            btn = QPushButton(f"Alt+{idx + 1}  空槽位")
            btn.setProperty("quickSlot", True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setToolTip(f"点击或按 Alt+{idx + 1} 一键切换该槽位音色")
            btn.clicked.connect(lambda _checked=False, i=idx: self.activate_quick_slot(i))
            self.slot_buttons.append(btn)
            slots_grid.addWidget(btn, 0, idx)
        engine_lay.addLayout(slots_grid)
        root.addWidget(engine_card)

        # --- Card 2: Live Status & Transport ---
        transport_card, transport_lay = self._make_card(hero=True)

        status_head = QHBoxLayout()
        status_title = QLabel("实时状态与控制")
        status_title.setObjectName("SectionTitle")
        status_head.addWidget(status_title)
        status_code = QLabel("UNIT-02 // LIVE TRANSPORT")
        status_code.setObjectName("CodeTag")
        status_head.addSpacing(8)
        status_head.addWidget(status_code)
        status_head.addStretch(1)

        self.latency_badge = QLabel("推理 -- ms · 块 -- ms")
        self.latency_badge.setObjectName("TelemetryPill")
        status_head.addWidget(self.latency_badge)

        self.state_pill = QLabel("待机")
        self.state_pill.setObjectName("StatePill")
        self.state_pill.setProperty("vcState", "idle")
        status_head.addWidget(self.state_pill)
        transport_lay.addLayout(status_head)

        self.input_vu = VUMeterWidget("输入麦克风")
        self.output_vu = VUMeterWidget("变声输出")
        transport_lay.addWidget(self.input_vu)
        transport_lay.addWidget(self.output_vu)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(10)
        self.start_btn = QPushButton("开始变声 (Alt+S)")
        self.start_btn.setObjectName("LiveStartBtn")
        self.start_btn.setProperty("active", False)
        self.start_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.start_btn.clicked.connect(self.toggle_vc)
        btn_row.addWidget(self.start_btn, 2)

        self.bypass_btn = QPushButton("原声直通 (Alt+B)")
        self.bypass_btn.setObjectName("BypassBtn")
        self.bypass_btn.setCheckable(True)
        self.bypass_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.bypass_btn.clicked.connect(self.toggle_bypass)
        btn_row.addWidget(self.bypass_btn, 1)

        self.mute_btn = QPushButton("静音 (Alt+M)")
        self.mute_btn.setObjectName("MuteBtn")
        self.mute_btn.setCheckable(True)
        self.mute_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.mute_btn.clicked.connect(self.toggle_mute)
        btn_row.addWidget(self.mute_btn, 1)
        transport_lay.addLayout(btn_row)

        self.status_banner = QLabel("就绪：选择音色与音频设备后点击「开始变声」或按 Alt+S。")
        self.status_banner.setObjectName("MutedLabel")
        self.status_banner.setWordWrap(True)
        transport_lay.addWidget(self.status_banner)
        transport_lay.addWidget(HazardStripeBar(height=4, accent="#2b303c"))
        root.addWidget(transport_card)

        # --- Lower two-column grid: Audio Routing | Engine-Aware Tuning ---
        lower_row = QHBoxLayout()
        lower_row.setSpacing(12)

        # --- Card 3: Audio Routing ---
        audio_card, audio_lay = self._make_card()
        audio_head = QHBoxLayout()
        atitle = QLabel("音频路由")
        atitle.setObjectName("SectionTitle")
        audio_head.addWidget(atitle)
        acode = QLabel("UNIT-03 // IO")
        acode.setObjectName("CodeTag")
        audio_head.addSpacing(6)
        audio_head.addWidget(acode)
        audio_head.addStretch(1)
        self.refresh_dev_btn = QPushButton("刷新设备")
        self.refresh_dev_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.refresh_dev_btn.clicked.connect(lambda: self.refresh_devices(initial=False))
        audio_head.addWidget(self.refresh_dev_btn)
        audio_lay.addLayout(audio_head)

        audio_lay.addWidget(QLabel("输入麦克风（已自动排除 CABLE Output 防啸叫）"))
        self.input_combo = NoWheelComboBox()
        self.input_combo.currentIndexChanged.connect(self._on_audio_device_changed)
        audio_lay.addWidget(self.input_combo)

        audio_lay.addWidget(QLabel("主输出设备（推荐 VB-CABLE Input 给语音软件）"))
        self.output_combo = NoWheelComboBox()
        self.output_combo.currentIndexChanged.connect(self._on_audio_device_changed)
        audio_lay.addWidget(self.output_combo)

        self.monitor_check = QCheckBox("本地耳返监听（独立输出，实时生效）")
        self.monitor_check.toggled.connect(self._on_monitor_changed)
        audio_lay.addWidget(self.monitor_check)

        self.monitor_combo = NoWheelComboBox()
        self.monitor_combo.currentIndexChanged.connect(self._on_monitor_changed)
        audio_lay.addWidget(self.monitor_combo)

        self.monitor_gain_row = SliderSpinRow(
            label="耳返音量",
            minimum=0,
            maximum=100,
            step=5,
            value=80,
            decimals=0,
            suffix=" %",
            label_width=68,
        )
        self.monitor_gain_row.valueChanged.connect(lambda _v: self._on_monitor_changed())
        audio_lay.addWidget(self.monitor_gain_row)

        audio_hint = QLabel("提示：修改主输入/输出需重新开始变声生效；耳返监听与音量可在变声中随时热调。")
        audio_hint.setObjectName("HintLabel")
        audio_hint.setWordWrap(True)
        audio_lay.addWidget(audio_hint)
        audio_lay.addStretch(1)

        # --- Card 4: Engine-Aware Tuning ---
        tuning_card, tuning_lay = self._make_card()
        tune_head = QHBoxLayout()
        ttitle = QLabel("声学与延迟微调")
        ttitle.setObjectName("SectionTitle")
        tune_head.addWidget(ttitle)
        tcode = QLabel("UNIT-04 // TUNING")
        tcode.setObjectName("CodeTag")
        tune_head.addSpacing(6)
        tune_head.addWidget(tcode)
        tune_head.addStretch(1)
        self.reset_params_btn = QPushButton("重置默认")
        self.reset_params_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.reset_params_btn.clicked.connect(self._reset_params)
        tune_head.addWidget(self.reset_params_btn)
        tuning_lay.addLayout(tune_head)

        # Pitch row (hidden for Seed-VC!)
        self.pitch_row = SliderSpinRow(
            label="变调",
            minimum=-24,
            maximum=24,
            step=1,
            value=0,
            decimals=0,
            suffix=" 半音",
            tooltip="男转女一般 +8~+12，女转男一般 -8~-12",
        )
        self.pitch_row.valueChanged.connect(self._on_param_edited)
        tuning_lay.addWidget(self.pitch_row)

        self.seedvc_pitch_hint = QLabel("Seed-VC 22 kHz 零样本模型由参考音色自动决定音高，不支持手动变调。")
        self.seedvc_pitch_hint.setObjectName("HintLabel")
        self.seedvc_pitch_hint.setWordWrap(True)
        self.seedvc_pitch_hint.hide()
        tuning_lay.addWidget(self.seedvc_pitch_hint)

        # Common controls (threshold stays visible; stream buffer params collapse cleanly)
        self.threshold_row = SliderSpinRow("响应阈值", -60, 0, 1, -45, decimals=0, suffix=" dB")
        self.threshold_row.valueChanged.connect(self._on_param_edited)
        tuning_lay.addWidget(self.threshold_row)

        self.adv_toggle_btn = QPushButton("▸ 高级流控参数 // STREAM ADV (切分块 · 淡化 · 上下文)")
        self.adv_toggle_btn.setObjectName("AdvToggleBtn")
        self.adv_toggle_btn.setCheckable(True)
        self.adv_toggle_btn.setChecked(False)
        self.adv_toggle_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        tuning_lay.addWidget(self.adv_toggle_btn)

        self.adv_group = QWidget()
        adv_lay = QVBoxLayout(self.adv_group)
        adv_lay.setContentsMargins(0, 2, 0, 2)
        adv_lay.setSpacing(4)
        self.block_row = SliderSpinRow("切分块", 0.08, 0.80, 0.02, 0.16, decimals=2, suffix=" s")
        self.crossfade_row = SliderSpinRow("淡化", 0.02, 0.12, 0.01, 0.04, decimals=2, suffix=" s")
        self.extra_row = SliderSpinRow("额外上下文", 0.40, 2.50, 0.10, 1.00, decimals=2, suffix=" s")
        for row in (self.block_row, self.crossfade_row, self.extra_row):
            row.valueChanged.connect(self._on_param_edited)
            adv_lay.addWidget(row)
        self.adv_group.hide()
        tuning_lay.addWidget(self.adv_group)

        def _toggle_adv(checked: bool) -> None:
            self.adv_group.setVisible(checked)
            arrow = "▾" if checked else "▸"
            self.adv_toggle_btn.setText(f"{arrow} 高级流控参数 // STREAM ADV (切分块 · 淡化 · 上下文)")

        self.adv_toggle_btn.toggled.connect(_toggle_adv)

        # Engine-specific container: RVC
        self.rvc_group = QWidget()
        rvc_lay = QVBoxLayout(self.rvc_group)
        rvc_lay.setContentsMargins(0, 4, 0, 0)
        rvc_lay.setSpacing(4)
        self.index_rate_row = SliderSpinRow("Index 检索", 0.0, 1.0, 0.05, 0.50, decimals=2)
        self.protect_row = SliderSpinRow("清音保护", 0.0, 0.5, 0.01, 0.33, decimals=2)
        self.rms_mix_row = SliderSpinRow("音量融合", 0.0, 1.0, 0.05, 0.25, decimals=2)
        for row in (self.index_rate_row, self.protect_row, self.rms_mix_row):
            row.valueChanged.connect(self._on_param_edited)
            rvc_lay.addWidget(row)
        rvc_f0_row = QHBoxLayout()
        rvc_f0_lbl = QLabel("F0 算法")
        rvc_f0_lbl.setMinimumWidth(104)
        self.rvc_f0_combo = NoWheelComboBox()
        self.rvc_f0_combo.addItems(["fcpe", "rmvpe"])
        self.rvc_f0_combo.currentTextChanged.connect(self._on_param_edited)
        rvc_f0_row.addWidget(rvc_f0_lbl)
        rvc_f0_row.addWidget(self.rvc_f0_combo, 1)
        rvc_lay.addLayout(rvc_f0_row)
        tuning_lay.addWidget(self.rvc_group)

        # Engine-specific container: Seed-VC
        self.seedvc_group = QWidget()
        seed_lay = QVBoxLayout(self.seedvc_group)
        seed_lay.setContentsMargins(0, 4, 0, 0)
        seed_lay.setSpacing(4)
        self.diff_steps_row = SliderSpinRow("扩散步数", 4, 12, 1, 6, decimals=0, suffix=" 步")
        self.cfg_rate_row = SliderSpinRow("CFG 强度", 0.0, 1.0, 0.05, 0.70, decimals=2)
        for row in (self.diff_steps_row, self.cfg_rate_row):
            row.valueChanged.connect(self._on_param_edited)
            seed_lay.addWidget(row)
        tuning_lay.addWidget(self.seedvc_group)

        # Engine-specific container: DDSP 6.3 / 6.1
        self.ddsp_group = QWidget()
        ddsp_lay = QVBoxLayout(self.ddsp_group)
        ddsp_lay.setContentsMargins(0, 4, 0, 0)
        ddsp_lay.setSpacing(4)
        self.formant_row = SliderSpinRow("共振峰", -2.0, 2.0, 0.1, 0.0, decimals=1)
        self.infer_step_row = SliderSpinRow("推理步数", 5, 20, 1, 10, decimals=0, suffix=" 步")
        self.t_start_row = SliderSpinRow("t_start", 0.0, 1.0, 0.05, 0.0, decimals=2)
        for row in (self.formant_row, self.infer_step_row, self.t_start_row):
            row.valueChanged.connect(self._on_param_edited)
            ddsp_lay.addWidget(row)
        ddsp_f0_row = QHBoxLayout()
        ddsp_f0_lbl = QLabel("F0 算法")
        ddsp_f0_lbl.setMinimumWidth(104)
        self.ddsp_f0_combo = NoWheelComboBox()
        self.ddsp_f0_combo.addItems(["fcpe", "rmvpe"])
        self.ddsp_f0_combo.currentTextChanged.connect(self._on_param_edited)
        ddsp_f0_row.addWidget(ddsp_f0_lbl)
        ddsp_f0_row.addWidget(self.ddsp_f0_combo, 1)
        ddsp_lay.addLayout(ddsp_f0_row)
        tuning_lay.addWidget(self.ddsp_group)

        tuning_lay.addStretch(1)

        lower_row.addWidget(audio_card, 4)
        lower_row.addWidget(tuning_card, 5)
        root.addLayout(lower_row)
        root.addStretch(1)

    # ---------------- Devices ----------------

    def _select_combo_device(self, combo: QComboBox, saved_val: Any, fallback_id: int | None) -> None:
        if combo.count() == 0:
            return
        if saved_val is not None:
            for idx in range(combo.count()):
                data = combo.itemData(idx)
                if isinstance(data, dict):
                    if (isinstance(saved_val, str) and data.get("name") == saved_val) or (
                        isinstance(saved_val, int) and data.get("id") == saved_val
                    ):
                        combo.setCurrentIndex(idx)
                        return
        if fallback_id is not None:
            for idx in range(combo.count()):
                data = combo.itemData(idx)
                if isinstance(data, dict) and data.get("id") == fallback_id:
                    combo.setCurrentIndex(idx)
                    return
        combo.setCurrentIndex(0)

    def refresh_devices(self, initial: bool = False) -> None:
        self._loading_devices = True
        try:
            try:
                info = list_audio_devices()
            except Exception as exc:
                info = {"inputs": [], "outputs": [], "default_input": None, "default_output": None}
                self._set_banner(f"音频设备枚举失败：{exc}", error=True)
            self._devices_info = info

            cfg = roles.load_vc_config()
            self._vc_config = cfg

            self.input_combo.clear()
            for dev in info["inputs"]:
                label = f"{dev['name']} ({dev['hostapi']})"
                self.input_combo.addItem(label, dev)
            self._select_combo_device(self.input_combo, cfg.get("input_device"), info.get("default_input"))

            self.output_combo.clear()
            self.monitor_combo.clear()
            non_cable_default: int | None = None
            for dev in info["outputs"]:
                tag = "★ [VB-CABLE] " if dev.get("is_cable_input") else ""
                label = f"{tag}{dev['name']} ({dev['hostapi']})"
                self.output_combo.addItem(label, dev)
                if not dev.get("is_cable_input") and non_cable_default is None:
                    non_cable_default = dev["id"]
                self.monitor_combo.addItem(f"{dev['name']} ({dev['hostapi']})", dev)

            self._select_combo_device(self.output_combo, cfg.get("output_device"), info.get("default_output"))
            self._select_combo_device(self.monitor_combo, cfg.get("monitor_device"), non_cable_default)

            self.monitor_check.setChecked(bool(cfg.get("monitor_enabled", False)))
            gain_pct = int(round(float(cfg.get("monitor_gain", 0.8)) * 100.0))
            self.monitor_gain_row.setValue(max(0, min(100, gain_pct)))
            self.monitor_combo.setEnabled(self.monitor_check.isChecked())
            self.monitor_gain_row.setEnabled(self.monitor_check.isChecked())
            if not initial:
                self._set_banner(
                    f"已刷新音频设备：{len(info['inputs'])} 个输入，{len(info['outputs'])} 个输出。"
                )
        finally:
            self._loading_devices = False

    def _current_device_id(self, combo: QComboBox) -> int | None:
        data = combo.currentData()
        if isinstance(data, dict) and data.get("id") is not None:
            return int(data["id"])
        return None

    def _current_device_name(self, combo: QComboBox) -> str | None:
        data = combo.currentData()
        if isinstance(data, dict) and data.get("name"):
            return str(data["name"])
        return None

    def _on_audio_device_changed(self) -> None:
        if self._loading_devices:
            return
        try:
            self._vc_config = roles.save_vc_config(
                {
                    "input_device": self._current_device_name(self.input_combo),
                    "output_device": self._current_device_name(self.output_combo),
                }
            )
        except OSError:
            pass

    def _on_monitor_changed(self) -> None:
        enabled = self.monitor_check.isChecked()
        self.monitor_combo.setEnabled(enabled)
        self.monitor_gain_row.setEnabled(enabled)
        if self._loading_devices:
            return
        gain = round(self.monitor_gain_row.value() / 100.0, 2)
        mon_dev_id = self._current_device_id(self.monitor_combo)
        try:
            self._vc_config = roles.save_vc_config(
                {
                    "monitor_enabled": enabled,
                    "monitor_device": self._current_device_name(self.monitor_combo),
                    "monitor_gain": gain,
                }
            )
        except OSError:
            pass
        if self.live_ctrl.alive():
            try:
                self.live_ctrl.set_monitor(enabled, device=mon_dev_id, gain=gain)
            except Exception as exc:
                self._set_banner(f"耳返切换失败：{exc}", error=True)

    # ---------------- Engines, Roles & Presets ----------------

    def select_engine(self, engine: str, *, persist: bool = True) -> None:
        if engine not in roles.LIVE_ENGINES:
            return
        self._active_engine = engine
        btn = self.engine_buttons.get(engine)
        if btn is not None:
            btn.setChecked(True)

        # Show/hide pitch & engine-specific parameter groups
        is_seed = engine == "seedvc"
        self.pitch_row.setVisible(not is_seed)
        self.seedvc_pitch_hint.setVisible(is_seed)
        self.rvc_group.setVisible(engine == "rvc")
        self.seedvc_group.setVisible(engine == "seedvc")
        self.ddsp_group.setVisible(engine in ("vc63", "vc"))

        self.refresh_roles()
        self.engineChanged.emit(ENGINE_LABEL_MAP.get(engine, engine))
        if persist:
            try:
                self._vc_config = roles.save_vc_config({"live_engine": engine})
            except OSError:
                pass

    def refresh_roles(self) -> None:
        eng = self._active_engine
        cat = roles.catalog(eng)
        names = list(cat.keys())
        saved_name = roles.selected(eng)
        prev_text = self.role_combo.currentText()

        self.role_combo.blockSignals(True)
        self.role_combo.clear()
        self.role_combo.addItems(names)
        chosen = saved_name if saved_name in names else (prev_text if prev_text in names else (names[0] if names else ""))
        if chosen:
            self.role_combo.setCurrentText(chosen)
        self.role_combo.blockSignals(False)

        self._load_preset_for_current_role()
        self._refresh_quick_slots_ui()

    def _on_role_changed(self, name: str) -> None:
        if not name:
            return
        try:
            roles.remember(self._active_engine, name)
        except OSError:
            pass
        self._load_preset_for_current_role()

        # If live VC is currently running on the same engine, perform warm role switch immediately
        if self.live_ctrl.alive() and self.live_ctrl.active_engine() == self._active_engine:
            role_data = roles.catalog(self._active_engine).get(name)
            if role_data:
                try:
                    self.live_ctrl.switch_role(role_data, params=self.collect_params())
                    self._set_banner(f"正在热切换至「{name}」…")
                except Exception as exc:
                    self._set_banner(f"热切换音色失败：{exc}", error=True)

    def _default_params_for_engine(self, engine: str, role_data: dict | None = None) -> dict[str, Any]:
        base = dataclasses.asdict(VCParams())
        if engine == "seedvc":
            base["pitch"] = 0.0
            base["block_time"] = 0.30
            base["extra_time"] = 0.80
        elif engine == "vc":
            base["t_start"] = float((role_data or {}).get("start", 0.7))
        elif engine == "vc63":
            base["t_start"] = float((role_data or {}).get("start", 0.0))
        return base

    def _load_preset_for_current_role(self) -> None:
        eng = self._active_engine
        role_name = self.role_combo.currentText().strip()
        role_data = roles.catalog(eng).get(role_name) if role_name else None
        merged = self._default_params_for_engine(eng, role_data)
        if role_name:
            merged.update(roles.get_vc_preset(eng, role_name))

        self._loading_params = True
        try:
            self.pitch_row.setValue(float(merged.get("pitch", 0.0)))
            self.threshold_row.setValue(float(merged.get("threshold_db", -45.0)))
            self.block_row.setValue(float(merged.get("block_time", 0.16)))
            self.crossfade_row.setValue(float(merged.get("crossfade_time", 0.04)))
            self.extra_row.setValue(float(merged.get("extra_time", 1.0)))

            self.index_rate_row.setValue(float(merged.get("index_rate", 0.5)))
            self.protect_row.setValue(float(merged.get("protect", 0.33)))
            self.rms_mix_row.setValue(float(merged.get("rms_mix_rate", 0.25)))
            f0 = str(merged.get("f0_method", "fcpe"))
            self.rvc_f0_combo.setCurrentText(f0 if f0 in ("fcpe", "rmvpe") else "fcpe")

            self.diff_steps_row.setValue(int(merged.get("diffusion_steps", 6)))
            self.cfg_rate_row.setValue(float(merged.get("inference_cfg_rate", 0.7)))

            self.formant_row.setValue(float(merged.get("formant_shift", 0.0)))
            self.infer_step_row.setValue(int(merged.get("infer_step", 10)))
            self.t_start_row.setValue(float(merged.get("t_start", 0.0)))
            self.ddsp_f0_combo.setCurrentText(f0 if f0 in ("fcpe", "rmvpe") else "fcpe")
        finally:
            self._loading_params = False

    def collect_params(self) -> dict[str, Any]:
        eng = self._active_engine
        f0 = self.rvc_f0_combo.currentText() if eng == "rvc" else self.ddsp_f0_combo.currentText()
        return {
            "pitch": 0.0 if eng == "seedvc" else float(self.pitch_row.value()),
            "threshold_db": float(self.threshold_row.value()),
            "block_time": float(self.block_row.value()),
            "crossfade_time": float(self.crossfade_row.value()),
            "extra_time": float(self.extra_row.value()),
            "index_rate": float(self.index_rate_row.value()),
            "protect": float(self.protect_row.value()),
            "rms_mix_rate": float(self.rms_mix_row.value()),
            "f0_method": f0,
            "diffusion_steps": int(round(self.diff_steps_row.value())),
            "inference_cfg_rate": float(self.cfg_rate_row.value()),
            "formant_shift": float(self.formant_row.value()),
            "infer_step": int(round(self.infer_step_row.value())),
            "t_start": float(self.t_start_row.value()),
        }

    def _on_param_edited(self, *_args) -> None:
        if self._loading_params:
            return
        self._param_debounce.start()

    def _flush_params(self) -> None:
        params = self.collect_params()
        role_name = self.role_combo.currentText().strip()
        if role_name:
            try:
                roles.save_vc_preset(self._active_engine, role_name, params)
            except OSError:
                pass
        if self.live_ctrl.alive() and self.live_ctrl.active_engine() == self._active_engine:
            try:
                self.live_ctrl.update_params(params)
            except Exception as exc:
                self._set_banner(f"实时参数同步失败：{exc}", error=True)

    def _reset_params(self) -> None:
        role_name = self.role_combo.currentText().strip()
        role_data = roles.catalog(self._active_engine).get(role_name) if role_name else None
        defaults = self._default_params_for_engine(self._active_engine, role_data)
        if role_name:
            try:
                roles.save_vc_preset(self._active_engine, role_name, defaults)
            except OSError:
                pass
        self._load_preset_for_current_role()
        if self.live_ctrl.alive() and self.live_ctrl.active_engine() == self._active_engine:
            try:
                self.live_ctrl.update_params(self.collect_params())
            except Exception:
                pass
        self._set_banner("已恢复当前引擎的默认实时参数。")

    # ---------------- Quick Slots (Alt+1..4) ----------------

    def _refresh_quick_slots_ui(self) -> None:
        self._vc_config = roles.load_vc_config()
        slots = self._vc_config.get("quick_slots") or [None, None, None, None]
        for idx, btn in enumerate(self.slot_buttons):
            entry = slots[idx] if idx < len(slots) else None
            if isinstance(entry, dict) and entry.get("engine") in ENGINE_SHORT_MAP and entry.get("role"):
                short = ENGINE_SHORT_MAP[entry["engine"]]
                rname = str(entry["role"])
                shown = rname if len(rname) <= 12 else rname[:11] + "…"
                btn.setText(f"Alt+{idx + 1} [{short}] {shown}")
                btn.setToolTip(f"Alt+{idx + 1}: {ENGINE_LABEL_MAP[entry['engine']]} · {rname}")
            else:
                btn.setText(f"Alt+{idx + 1}  空槽位")
                btn.setToolTip(f"未绑定。点击「固定到槽位」可将当前音色固定到 Alt+{idx + 1}")

    def _show_pin_menu(self) -> None:
        role_name = self.role_combo.currentText().strip()
        menu = QMenu(self)
        for idx in range(4):
            act = menu.addAction(f"固定当前音色到 槽位 {idx + 1} (Alt+{idx + 1})")
            act.setEnabled(bool(role_name))
            act.triggered.connect(lambda _c=False, i=idx: self._pin_to_slot(i))
        menu.addSeparator()
        for idx in range(4):
            clr = menu.addAction(f"清空 槽位 {idx + 1}")
            clr.triggered.connect(lambda _c=False, i=idx: self._clear_slot(i))
        menu.exec(self.pin_btn.mapToGlobal(self.pin_btn.rect().bottomLeft()))

    def _pin_to_slot(self, idx: int) -> None:
        role_name = self.role_combo.currentText().strip()
        if not role_name:
            return
        cfg = roles.load_vc_config()
        slots = list(cfg.get("quick_slots") or [None, None, None, None])
        while len(slots) < 4:
            slots.append(None)
        slots[idx] = {"engine": self._active_engine, "role": role_name}
        self._vc_config = roles.save_vc_config({"quick_slots": slots})
        self._refresh_quick_slots_ui()
        self._set_banner(f"已将「{role_name}」固定到快捷槽位 {idx + 1} (Alt+{idx + 1})。")

    def _clear_slot(self, idx: int) -> None:
        cfg = roles.load_vc_config()
        slots = list(cfg.get("quick_slots") or [None, None, None, None])
        while len(slots) < 4:
            slots.append(None)
        slots[idx] = None
        self._vc_config = roles.save_vc_config({"quick_slots": slots})
        self._refresh_quick_slots_ui()

    def activate_quick_slot(self, idx: int) -> None:
        if self._vc_state in ("loading", "stopping"):
            return
        cfg = roles.load_vc_config()
        slots = cfg.get("quick_slots") or [None, None, None, None]
        entry = slots[idx] if 0 <= idx < len(slots) else None
        if not isinstance(entry, dict) or not entry.get("engine") or not entry.get("role"):
            self._set_banner(f"槽位 {idx + 1} 为空，请先点击「固定到槽位」绑定常用音色。")
            return
        target_eng = str(entry["engine"])
        target_role = str(entry["role"])
        cat = roles.catalog(target_eng)
        if target_role not in cat:
            self._set_banner(f"槽位 {idx + 1} 绑定的音色「{target_role}」已不存在。", error=True)
            return

        was_live = self.live_ctrl.alive()
        running_eng = self.live_ctrl.active_engine()

        if target_eng != self._active_engine:
            self.select_engine(target_eng, persist=True)
        # Set role without duplicate trigger, then route switch
        self.role_combo.blockSignals(True)
        self.role_combo.setCurrentText(target_role)
        self.role_combo.blockSignals(False)
        try:
            roles.remember(target_eng, target_role)
        except OSError:
            pass
        self._load_preset_for_current_role()

        if not was_live:
            self._set_banner(f"已切至槽位 {idx + 1}：{ENGINE_LABEL_MAP[target_eng]} · {target_role}（按 Alt+S 启动）。")
            return

        if running_eng == target_eng:
            try:
                self.live_ctrl.switch_role(cat[target_role], params=self.collect_params())
                self._set_banner(f"正在热切换至槽位 {idx + 1}：{target_role}…")
            except Exception as exc:
                self._set_banner(f"热切换失败：{exc}", error=True)
        else:
            # Cross-engine switch requires clean restart
            self._set_banner(f"跨引擎切换至 {ENGINE_LABEL_MAP[target_eng]} · {target_role}，正在重启变声引擎…")
            self.start_vc()

    # ---------------- Live VC Lifecycle ----------------

    def _track_worker(self, worker: TaskWorker) -> None:
        self._active_workers.append(worker)
        worker.finished.connect(lambda w=worker: self._cleanup_worker(w))

    def _cleanup_worker(self, worker: TaskWorker) -> None:
        if worker in self._active_workers:
            self._active_workers.remove(worker)
        worker.deleteLater()

    def _set_state(self, state: str) -> None:
        self._vc_state = state
        self.state_pill.setText(STATE_LABELS.get(state, state))
        self.state_pill.setProperty("vcState", state)
        self.state_pill.style().unpolish(self.state_pill)
        self.state_pill.style().polish(self.state_pill)

        active = state in ("running", "bypass", "muted")
        transitioning = state in ("loading", "stopping")
        self.start_btn.setEnabled(not transitioning)
        self.start_btn.setProperty("active", active)
        self.start_btn.style().unpolish(self.start_btn)
        self.start_btn.style().polish(self.start_btn)
        if state == "loading":
            self.start_btn.setText("正在加载模型…")
        elif state == "stopping":
            self.start_btn.setText("正在停止…")
        elif active:
            self.start_btn.setText("停止变声 (Alt+S)")
        else:
            self.start_btn.setText("开始变声 (Alt+S)")

        if state == "idle":
            self.bypass_btn.setChecked(False)
            self.mute_btn.setChecked(False)
            self.input_vu.reset()
            self.output_vu.reset()
            self.latency_badge.setText("推理 -- ms · 块 -- ms")
        elif state == "bypass":
            self.bypass_btn.setChecked(True)
            self.mute_btn.setChecked(False)
        elif state == "muted":
            self.bypass_btn.setChecked(False)
            self.mute_btn.setChecked(True)
        elif state == "running":
            self.bypass_btn.setChecked(False)
            self.mute_btn.setChecked(False)

        self.stateChanged.emit(state)

    def _set_banner(self, text: str, error: bool = False) -> None:
        self.status_banner.setText(text)
        self.status_banner.setObjectName("ErrorLabel" if error else "MutedLabel")
        self.status_banner.style().unpolish(self.status_banner)
        self.status_banner.style().polish(self.status_banner)

    def toggle_vc(self) -> None:
        if self._vc_state in ("loading", "stopping"):
            return
        if self.live_ctrl.alive():
            self.stop_vc()
        else:
            self.start_vc()

    def start_vc(self) -> None:
        if self._vc_state in ("loading", "stopping"):
            return
        role_name = self.role_combo.currentText().strip()
        role_data = roles.catalog(self._active_engine).get(role_name)
        if not role_data:
            self._set_banner("当前引擎下还没有可用音色，请先到「音色库管理」导入或下载示例模型。", error=True)
            return

        params = self.collect_params()
        audio_cfg = {
            "input_device": self._current_device_id(self.input_combo),
            "output_device": self._current_device_id(self.output_combo),
            "monitor_enabled": self.monitor_check.isChecked(),
            "monitor_device": self._current_device_id(self.monitor_combo),
            "monitor_gain": round(self.monitor_gain_row.value() / 100.0, 2),
        }
        eng = self._active_engine
        self._poll_timer.stop()
        self._set_state("loading")
        self._set_banner(f"正在加载 {ENGINE_LABEL_MAP[eng]} · 「{role_name}」并开启音频流…")

        worker = TaskWorker(self.live_ctrl.start, eng, role_data, params, audio_cfg, "cuda")
        worker.finished_ok.connect(self._on_start_dispatched)
        worker.failed.connect(self._on_start_failed)
        self._track_worker(worker)
        worker.start()

    def _on_start_dispatched(self, _res: Any) -> None:
        if not self._poll_timer.isActive():
            self._poll_timer.start()

    def _on_start_failed(self, err: str) -> None:
        self._poll_timer.stop()
        self._set_state("idle")
        self._set_banner(f"启动实时变声失败：{err}", error=True)

    def stop_vc(self, *, preserve_banner: bool = False, force: bool = False) -> None:
        if self._vc_state == "stopping" and not force:
            return
        if self._vc_state == "loading" and not force:
            return
        self._poll_timer.stop()
        self._set_state("stopping")
        if not preserve_banner:
            self._set_banner("正在停止实时变声并释放显存…")
        worker = TaskWorker(self.live_ctrl.stop)
        worker.finished_ok.connect(lambda _r, pb=preserve_banner: self._on_stopped(preserve_banner=pb))
        worker.failed.connect(lambda _e, pb=preserve_banner: self._on_stopped(preserve_banner=pb))
        self._track_worker(worker)
        worker.start()

    def _on_stopped(self, *, preserve_banner: bool = False) -> None:
        self._set_state("idle")
        if not preserve_banner:
            self._set_banner("实时变声已停止，显存已回收。")

    def toggle_bypass(self) -> None:
        if self._vc_state not in ("running", "bypass", "muted") or not self.live_ctrl.alive():
            self.bypass_btn.setChecked(False)
            self._set_banner("请先开启实时变声后再切换原声直通。")
            return
        new_val = self._vc_state != "bypass"
        try:
            if new_val and self._vc_state == "muted":
                self.live_ctrl.set_mute(False)
            self.live_ctrl.set_bypass(new_val)
        except Exception as exc:
            self.bypass_btn.setChecked(self._vc_state == "bypass")
            self._set_banner(f"切换直通失败：{exc}", error=True)

    def toggle_mute(self) -> None:
        if self._vc_state not in ("running", "bypass", "muted") or not self.live_ctrl.alive():
            self.mute_btn.setChecked(False)
            self._set_banner("请先开启实时变声后再切换静音。")
            return
        new_val = self._vc_state != "muted"
        try:
            if new_val and self._vc_state == "bypass":
                self.live_ctrl.set_bypass(False)
            self.live_ctrl.set_mute(new_val)
        except Exception as exc:
            self.mute_btn.setChecked(self._vc_state == "muted")
            self._set_banner(f"切换静音失败：{exc}", error=True)

    def _poll_worker_events(self) -> None:
        events = self.live_ctrl.poll_events()
        for ev in events:
            etype = ev.get("event")
            if etype == "telemetry":
                self.input_vu.set_level(float(ev.get("input_db", -90.0)))
                self.output_vu.set_level(float(ev.get("output_db", -90.0)))
                infer_ms = float(ev.get("infer_ms", 0.0))
                block_ms = float(ev.get("block_ms", 0.0))
                xruns = int(ev.get("xruns", 0))
                xrun_txt = f" · 丢帧 {xruns}" if xruns > 0 else ""
                self.latency_badge.setText(f"推理 {infer_ms:.0f} ms · 块 {block_ms:.0f} ms{xrun_txt}")
                self.telemetryUpdated.emit(infer_ms, block_ms, xruns)
                st = str(ev.get("state") or "")
                if st in ("running", "bypass", "muted") and st != self._vc_state:
                    self._set_state(st)
            elif etype == "state":
                st = str(ev.get("state") or "idle")
                self._set_state(st)
                if st == "running":
                    sr = ev.get("sample_rate")
                    sr_txt = f" ({sr} Hz)" if sr else ""
                    mon_err = str(ev.get("monitor_error") or "").strip()
                    if mon_err:
                        self._set_banner(
                            f"实时变声运行中{sr_txt}，但耳返开启失败（主输出正常）：{mon_err}",
                            error=True,
                        )
                    else:
                        self._set_banner(
                            f"实时变声运行中：{ENGINE_LABEL_MAP.get(self._active_engine, self._active_engine)} · {self.role_combo.currentText()}{sr_txt}"
                        )
            elif etype == "monitor_updated":
                mon_err = str(ev.get("monitor_error") or "").strip()
                if mon_err:
                    self._set_banner(
                        f"耳返开启失败（主输出不受影响）：{mon_err}",
                        error=True,
                    )
            elif etype == "warning":
                warn_msg = str(ev.get("message") or "").strip()
                if warn_msg:
                    self._set_banner(f"警告：{warn_msg}", error=True)
            elif etype == "error":
                err = str(ev.get("error") or "实时变声运行异常。")
                self._set_banner(f"变声提示：{err}", error=True)
                if self._vc_state == "loading":
                    self._poll_timer.stop()
                    if self.live_ctrl.alive():
                        self.stop_vc(preserve_banner=True, force=True)
                    else:
                        self._set_state("idle")
                elif not self.live_ctrl.alive():
                    self._poll_timer.stop()
                    self._set_state("idle")
            elif etype == "eof":
                self._poll_timer.stop()
                if self._vc_state not in ("idle", "stopping"):
                    self._set_state("idle")
                    self._set_banner("实时变声进程已退出，请点击「打开日志」排查详情。", error=True)

    def shutdown(self) -> None:
        self._poll_timer.stop()
        self._param_debounce.stop()
        for worker in list(self._active_workers):
            if worker.isRunning():
                worker.wait(5000)
        try:
            self.live_ctrl.stop()
        except Exception:
            pass
