"""Text-to-Speech (角色配音) page supporting GPT-SoVITS v5, v2, and optional BertVITS2pp."""
from __future__ import annotations

import os
import winsound
from datetime import datetime
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

import coordinator
import roles
from ui.widgets import TaskWorker


class TtsPage(QWidget):
    """Ported 角色配音 page backed by StudioCoordinator."""

    def __init__(
        self,
        coord: coordinator.StudioCoordinator,
        live_ctrl: coordinator.LiveVcController,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.coord = coord
        self.live_ctrl = live_ctrl
        self._bert_ok = roles.bert_available()
        self._last_wav: Path | None = None
        self._busy = False
        self._workers: list[TaskWorker] = []

        self._engines: list[tuple[str, str]] = [
            ("GPT-SoVITS v5", "gsv5"),
            ("GPT-SoVITS v2", "tts"),
        ]
        if self._bert_ok:
            self._engines.append(("BertVITS2pp v1.1", "bert"))

        self._build_ui()
        self._load_saved_state()

    def _make_card(self, title: str | None = None) -> tuple[QFrame, QVBoxLayout]:
        card = QFrame()
        card.setObjectName("Card")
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

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        outer.addWidget(scroll)

        content = QWidget()
        root = QVBoxLayout(content)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(12)
        scroll.setWidget(content)

        # --- Engine / Role / Language selector card ---
        top_card, top_lay = self._make_card("配音引擎与角色")
        row = QHBoxLayout()
        row.setSpacing(10)

        row.addWidget(QLabel("引擎"))
        self.engine_combo = QComboBox()
        for label, key in self._engines:
            self.engine_combo.addItem(label, key)
        self.engine_combo.currentIndexChanged.connect(self._on_engine_changed)
        row.addWidget(self.engine_combo)

        row.addWidget(QLabel("角色"))
        self.role_combo = QComboBox()
        self.role_combo.setMinimumWidth(200)
        self.role_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.role_combo.currentTextChanged.connect(self._on_role_changed)
        row.addWidget(self.role_combo, 1)

        row.addWidget(QLabel("语种"))
        self.lang_combo = QComboBox()
        self.lang_combo.setMinimumWidth(110)
        row.addWidget(self.lang_combo)

        top_lay.addLayout(row)
        root.addWidget(top_card)

        # --- Text editor card ---
        text_card, text_lay = self._make_card()
        thead = QHBoxLayout()
        tlbl = QLabel("配音台词")
        tlbl.setObjectName("SectionTitle")
        thead.addWidget(tlbl)
        thead.addStretch(1)
        self.char_counter = QLabel("0 字")
        self.char_counter.setObjectName("MutedLabel")
        thead.addWidget(self.char_counter)
        clear_btn = QPushButton("清空")
        clear_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        clear_btn.clicked.connect(lambda: self.text_edit.clear())
        thead.addWidget(clear_btn)
        text_lay.addLayout(thead)

        self.text_edit = QPlainTextEdit()
        self.text_edit.setPlaceholderText("在此输入要合成的台词…（按 Ctrl+Enter 快速生成配音）")
        self.text_edit.setMinimumHeight(130)
        self.text_edit.textChanged.connect(self._update_char_count)
        text_lay.addWidget(self.text_edit)

        shortcut = QShortcut(QKeySequence("Ctrl+Return"), self.text_edit)
        shortcut.activated.connect(self.start_synthesis)
        shortcut2 = QShortcut(QKeySequence("Ctrl+Enter"), self.text_edit)
        shortcut2.activated.connect(self.start_synthesis)

        root.addWidget(text_card)

        # --- Engine-aware parameter bar ---
        param_card, param_lay = self._make_card("合成参数")

        # GSV5 params
        self.gsv5_panel = QWidget()
        g_lay = QHBoxLayout(self.gsv5_panel)
        g_lay.setContentsMargins(0, 0, 0, 0)
        g_lay.setSpacing(10)

        g_lay.addWidget(QLabel("语速"))
        self.gsv5_speed = QDoubleSpinBox()
        self.gsv5_speed.setRange(0.5, 2.0)
        self.gsv5_speed.setSingleStep(0.05)
        self.gsv5_speed.setDecimals(2)
        g_lay.addWidget(self.gsv5_speed)

        g_lay.addWidget(QLabel("采样步数"))
        self.gsv5_steps = QSpinBox()
        self.gsv5_steps.setRange(8, 64)
        self.gsv5_steps.setSingleStep(4)
        g_lay.addWidget(self.gsv5_steps)

        g_lay.addWidget(QLabel("温度"))
        self.gsv5_temp = QDoubleSpinBox()
        self.gsv5_temp.setRange(0.1, 1.5)
        self.gsv5_temp.setSingleStep(0.05)
        self.gsv5_temp.setDecimals(2)
        g_lay.addWidget(self.gsv5_temp)

        g_lay.addWidget(QLabel("Top-K"))
        self.gsv5_topk = QSpinBox()
        self.gsv5_topk.setRange(1, 50)
        g_lay.addWidget(self.gsv5_topk)

        self.gsv5_autoplay = QCheckBox("生成后自动试听")
        g_lay.addWidget(self.gsv5_autoplay)
        g_lay.addStretch(1)
        param_lay.addWidget(self.gsv5_panel)

        # TTS v2 note
        self.v2_note = QLabel("GPT-SoVITS v2 按标点符号自动切分合成，单次建议不超过 600 字。")
        self.v2_note.setObjectName("MutedLabel")
        param_lay.addWidget(self.v2_note)

        # BertVITS2pp params (only populated/shown when bert_available)
        self.bert_panel = QWidget()
        b_root = QVBoxLayout(self.bert_panel)
        b_root.setContentsMargins(0, 0, 0, 0)
        b_root.setSpacing(6)

        b_row1 = QHBoxLayout()
        b_row1.setSpacing(8)
        b_row1.addWidget(QLabel("语速(length)"))
        self.bert_length = QDoubleSpinBox()
        self.bert_length.setRange(0.5, 2.0)
        self.bert_length.setSingleStep(0.05)
        b_row1.addWidget(self.bert_length)

        b_row1.addWidget(QLabel("噪声"))
        self.bert_noise = QDoubleSpinBox()
        self.bert_noise.setRange(0.0, 1.5)
        self.bert_noise.setSingleStep(0.05)
        b_row1.addWidget(self.bert_noise)

        b_row1.addWidget(QLabel("时长噪声"))
        self.bert_noise_w = QDoubleSpinBox()
        self.bert_noise_w.setRange(0.0, 1.5)
        self.bert_noise_w.setSingleStep(0.05)
        b_row1.addWidget(self.bert_noise_w)

        b_row1.addWidget(QLabel("SDP"))
        self.bert_sdp = QDoubleSpinBox()
        self.bert_sdp.setRange(0.0, 1.0)
        self.bert_sdp.setSingleStep(0.05)
        b_row1.addWidget(self.bert_sdp)
        b_row1.addStretch(1)
        b_root.addLayout(b_row1)

        b_row2 = QHBoxLayout()
        b_row2.setSpacing(8)
        b_row2.addWidget(QLabel("句停顿"))
        self.bert_sent_pause = QDoubleSpinBox()
        self.bert_sent_pause.setRange(0.0, 2.0)
        self.bert_sent_pause.setSingleStep(0.05)
        b_row2.addWidget(self.bert_sent_pause)

        b_row2.addWidget(QLabel("顿号停顿"))
        self.bert_clause_pause = QDoubleSpinBox()
        self.bert_clause_pause.setRange(0.0, 1.0)
        self.bert_clause_pause.setSingleStep(0.05)
        b_row2.addWidget(self.bert_clause_pause)

        b_row2.addWidget(QLabel("种子"))
        self.bert_seed = QLineEdit()
        self.bert_seed.setPlaceholderText("随机")
        self.bert_seed.setFixedWidth(90)
        b_row2.addWidget(self.bert_seed)

        self.bert_seed_lock = QCheckBox("锁定种子")
        b_row2.addWidget(self.bert_seed_lock)

        self.bert_autoplay = QCheckBox("自动试听")
        b_row2.addWidget(self.bert_autoplay)
        b_row2.addStretch(1)
        b_root.addLayout(b_row2)

        b_row3 = QHBoxLayout()
        b_row3.setSpacing(8)
        b_row3.addWidget(QLabel("混读排除语种:"))
        self.bert_excl_checks: dict[str, QCheckBox] = {}
        for lbl, code in (("中文", "chinese"), ("日文", "japanese"), ("英文", "english"), ("韩文", "korean")):
            cb = QCheckBox(lbl)
            self.bert_excl_checks[code] = cb
            b_row3.addWidget(cb)
        b_row3.addStretch(1)
        b_root.addLayout(b_row3)

        param_lay.addWidget(self.bert_panel)
        root.addWidget(param_card)

        # --- Action bar ---
        action_card, action_lay = self._make_card()
        act_row = QHBoxLayout()
        act_row.setSpacing(8)

        self.synth_btn = QPushButton("生成配音 (Ctrl+Enter)")
        self.synth_btn.setObjectName("PrimaryBtn")
        self.synth_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.synth_btn.clicked.connect(self.start_synthesis)
        act_row.addWidget(self.synth_btn)

        self.play_btn = QPushButton("试听")
        self.play_btn.setEnabled(False)
        self.play_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.play_btn.clicked.connect(self.play_last)
        act_row.addWidget(self.play_btn)

        self.stop_audio_btn = QPushButton("停止")
        self.stop_audio_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.stop_audio_btn.clicked.connect(self.stop_audio)
        act_row.addWidget(self.stop_audio_btn)

        self.release_vram_btn = QPushButton("释放显存")
        self.release_vram_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.release_vram_btn.clicked.connect(self.release_vram)
        act_row.addWidget(self.release_vram_btn)

        self.open_out_btn = QPushButton("输出目录")
        self.open_out_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.open_out_btn.clicked.connect(self._open_output_dir)
        act_row.addWidget(self.open_out_btn)

        act_row.addStretch(1)
        action_lay.addLayout(act_row)

        self.status_label = QLabel("就绪。")
        self.status_label.setObjectName("MutedLabel")
        self.status_label.setWordWrap(True)
        action_lay.addWidget(self.status_label)
        root.addWidget(action_card)
        root.addStretch(1)

    def _current_engine(self) -> str:
        return str(self.engine_combo.currentData() or "gsv5")

    def _load_saved_state(self) -> None:
        g = roles.load_gsv5_params()
        self.gsv5_speed.setValue(float(g["speed_factor"]))
        self.gsv5_steps.setValue(int(g["sample_steps"]))
        self.gsv5_temp.setValue(float(g["temperature"]))
        self.gsv5_topk.setValue(int(g["top_k"]))
        self.gsv5_autoplay.setChecked(bool(g["autoplay"]))

        b = roles.load_bert_params()
        self.bert_length.setValue(float(b["length_scale"]))
        self.bert_noise.setValue(float(b["noise_scale"]))
        self.bert_noise_w.setValue(float(b["noise_scale_w"]))
        self.bert_sdp.setValue(float(b["sdp_ratio"]))
        self.bert_sent_pause.setValue(float(b["sentence_pause"]))
        self.bert_clause_pause.setValue(float(b["clause_pause"]))
        self.bert_seed.setText(str(b.get("seed") or ""))
        self.bert_seed_lock.setChecked(bool(b.get("seed_locked")))
        self.bert_autoplay.setChecked(bool(b.get("autoplay", True)))
        excl = set(b.get("exclude_languages") or [])
        for code, cb in self.bert_excl_checks.items():
            cb.setChecked(code in excl)

        saved_eng = roles.selected("engine")
        for idx in range(self.engine_combo.count()):
            if self.engine_combo.itemData(idx) == saved_eng:
                self.engine_combo.setCurrentIndex(idx)
                break
        self._on_engine_changed()

    def _on_engine_changed(self) -> None:
        eng = self._current_engine()
        self.gsv5_panel.setVisible(eng == "gsv5")
        self.v2_note.setVisible(eng == "tts")
        self.bert_panel.setVisible(eng == "bert" and self._bert_ok)

        self.lang_combo.clear()
        if eng == "gsv5":
            self.lang_combo.addItems(list(roles.GSV5_LANGS.keys()))
        elif eng == "bert":
            self.lang_combo.addItems(list(roles.LANGS.keys()))
        else:
            self.lang_combo.addItems(["中文", "日文"])

        self.refresh_roles()

    def refresh_roles(self) -> None:
        eng = self._current_engine()
        names = list(roles.catalog(eng).keys())
        saved = roles.selected(eng)
        self.role_combo.blockSignals(True)
        self.role_combo.clear()
        self.role_combo.addItems(names)
        if saved in names:
            self.role_combo.setCurrentText(saved)
        elif names:
            self.role_combo.setCurrentIndex(0)
        self.role_combo.blockSignals(False)

    def _on_role_changed(self, name: str) -> None:
        if not name:
            return
        try:
            roles.remember(self._current_engine(), name)
        except OSError:
            pass

    def _update_char_count(self) -> None:
        n = len(self.text_edit.toPlainText().strip())
        self.char_counter.setText(f"{n} 字")

    def _set_status(self, text: str, error: bool = False) -> None:
        self.status_label.setText(text)
        self.status_label.setObjectName("ErrorLabel" if error else "MutedLabel")
        self.status_label.style().unpolish(self.status_label)
        self.status_label.style().polish(self.status_label)

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        self.synth_btn.setEnabled(not busy)
        self.release_vram_btn.setEnabled(not busy)

    def _track_worker(self, w: TaskWorker) -> None:
        self._workers.append(w)
        w.finished.connect(lambda worker=w: self._drop_worker(worker))

    def _drop_worker(self, w: TaskWorker) -> None:
        if w in self._workers:
            self._workers.remove(w)
        w.deleteLater()

    def start_synthesis(self) -> None:
        if self._busy:
            return
        if self.live_ctrl.alive():
            self._set_status("实时变声正在运行并占用显存，请先在「实时变声」页停止变声后再合成配音。", error=True)
            return

        eng = self._current_engine()
        role_name = self.role_combo.currentText().strip()
        role_data = roles.catalog(eng).get(role_name)
        if not role_data:
            self._set_status("请先选择一个有效角色。", error=True)
            return

        text = self.text_edit.toPlainText().strip()
        if not text:
            self._set_status("请输入配音台词。", error=True)
            return

        lang_label = self.lang_combo.currentText()
        coordinator.OUT.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        target = coordinator.OUT / f"{eng}_{stamp}.wav"

        autoplay = True
        if eng == "gsv5":
            params = {
                "speed_factor": float(self.gsv5_speed.value()),
                "sample_steps": int(self.gsv5_steps.value()),
                "temperature": float(self.gsv5_temp.value()),
                "top_k": int(self.gsv5_topk.value()),
                "autoplay": self.gsv5_autoplay.isChecked(),
            }
            autoplay = params["autoplay"]
            try:
                roles.save_gsv5_params(params)
                roles.remember("engine", eng)
            except OSError:
                pass
            fn = lambda: (self.coord.synth_gsv5(role_data, text, lang_label, params, target), target)
        elif eng == "bert":
            seed_txt = self.bert_seed.text().strip()
            seed_val: int | None = None
            if self.bert_seed_lock.isChecked() and seed_txt:
                try:
                    seed_val = int(seed_txt)
                except ValueError:
                    self._set_status("随机种子必须为整数。", error=True)
                    return
            excl = [code for code, cb in self.bert_excl_checks.items() if cb.isChecked()]
            params = {
                "length_scale": float(self.bert_length.value()),
                "noise_scale": float(self.bert_noise.value()),
                "noise_scale_w": float(self.bert_noise_w.value()),
                "sdp_ratio": float(self.bert_sdp.value()),
                "sentence_pause": float(self.bert_sent_pause.value()),
                "clause_pause": float(self.bert_clause_pause.value()),
                "seed": seed_txt,
                "seed_locked": self.bert_seed_lock.isChecked(),
                "autoplay": self.bert_autoplay.isChecked(),
                "exclude_languages": excl,
            }
            autoplay = params["autoplay"]
            try:
                roles.save_bert_params(params)
                roles.remember("engine", eng)
            except OSError:
                pass
            call_params = dict(params)
            call_params["seed"] = seed_val
            fn = lambda: (self.coord.synth_bert(role_data, text, lang_label, call_params, target), target)
        else:
            try:
                roles.remember("engine", eng)
            except OSError:
                pass
            fn = lambda: (self.coord.run_engine_job("tts", "tts", role_name, [str(target), lang_label], stdin_text=text), target)

        self._set_busy(True)
        self._set_status(f"正在生成配音（{self.engine_combo.currentText()} · {role_name}）…")
        worker = TaskWorker(fn)
        worker.finished_ok.connect(lambda res, ap=autoplay: self._on_synth_done(res, ap))
        worker.failed.connect(self._on_synth_failed)
        self._track_worker(worker)
        worker.start()

    def _on_synth_done(self, result: Any, autoplay: bool) -> None:
        self._set_busy(False)
        _res, target = result
        self._last_wav = Path(target)
        self.play_btn.setEnabled(self._last_wav.is_file())
        self._set_status(f"配音完成：{self._last_wav.name}")
        if autoplay and self._last_wav.is_file():
            self.play_last()

    def _on_synth_failed(self, err: str) -> None:
        self._set_busy(False)
        self._set_status(f"配音失败：{err}", error=True)

    def play_last(self) -> None:
        if self._last_wav and self._last_wav.is_file():
            try:
                winsound.PlaySound(str(self._last_wav), winsound.SND_FILENAME | winsound.SND_ASYNC)
            except RuntimeError as exc:
                self._set_status(f"播放失败：{exc}", error=True)

    def stop_audio(self) -> None:
        try:
            winsound.PlaySound(None, winsound.SND_PURGE)
        except RuntimeError:
            pass

    def release_vram(self) -> None:
        if self._busy:
            return
        if self.live_ctrl.alive():
            self._set_status("请先停止实时变声再释放显存。", error=True)
            return
        self._set_busy(True)
        self._set_status("正在释放常驻配音模型显存…")
        worker = TaskWorker(self.coord.release_vram)
        worker.finished_ok.connect(lambda _r: (self._set_busy(False), self._set_status("已释放配音常驻进程显存。")))
        worker.failed.connect(lambda e: (self._set_busy(False), self._set_status(f"释放显存失败：{e}", error=True)))
        self._track_worker(worker)
        worker.start()

    def _open_output_dir(self) -> None:
        coordinator.OUT.mkdir(parents=True, exist_ok=True)
        try:
            os.startfile(str(coordinator.OUT))
        except OSError as exc:
            self._set_status(f"无法打开输出目录：{exc}", error=True)

    def shutdown(self) -> None:
        self.stop_audio()
        for worker in list(self._workers):
            if worker.isRunning():
                worker.wait(5000)
