"""Offline song cover & dry-vocal voice conversion page (翻唱与离线变声)."""
from __future__ import annotations

import os
import winsound
from datetime import datetime
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

import coordinator
import roles
from ui.widgets import TaskWorker

OFFLINE_ENGINES: tuple[tuple[str, str], ...] = (
    ("DDSP 6.3", "vc63"),
    ("DDSP 6.1", "vc"),
    ("RVC v2", "rvc"),
    ("Seed-VC 零样本", "seedvc"),
)


class OfflineVcPage(QWidget):
    """Ported 翻唱与离线变声 page backed by StudioCoordinator.run_engine_job."""

    def __init__(
        self,
        coord: coordinator.StudioCoordinator,
        live_ctrl: coordinator.LiveVcController,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.coord = coord
        self.live_ctrl = live_ctrl
        self._busy = False
        self._last_wav: Path | None = None
        self._workers: list[TaskWorker] = []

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

        # --- Engine & Role ---
        top_card, top_lay = self._make_card("离线转换引擎与音色")
        row = QHBoxLayout()
        row.setSpacing(10)

        row.addWidget(QLabel("变声引擎"))
        self.engine_combo = QComboBox()
        for label, key in OFFLINE_ENGINES:
            self.engine_combo.addItem(label, key)
        self.engine_combo.currentIndexChanged.connect(self._on_engine_changed)
        row.addWidget(self.engine_combo)

        row.addWidget(QLabel("目标音色"))
        self.role_combo = QComboBox()
        self.role_combo.setMinimumWidth(220)
        self.role_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.role_combo.currentTextChanged.connect(self._on_role_changed)
        row.addWidget(self.role_combo, 1)
        top_lay.addLayout(row)
        root.addWidget(top_card)

        # --- Source audio & Mode ---
        src_card, src_lay = self._make_card("源音频与转换模式")

        file_row = QHBoxLayout()
        file_row.setSpacing(8)
        file_row.addWidget(QLabel("音频文件"))
        self.source_edit = QLineEdit()
        self.source_edit.setPlaceholderText("选择 .wav / .flac / .mp3 / .ogg / .m4a / .aac 音频（1 秒 ~ 10 分钟）")
        file_row.addWidget(self.source_edit, 1)
        browse_btn = QPushButton("选择文件…")
        browse_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        browse_btn.clicked.connect(self._browse_audio)
        file_row.addWidget(browse_btn)
        src_lay.addLayout(file_row)

        mode_row = QHBoxLayout()
        mode_row.setSpacing(16)
        mode_row.addWidget(QLabel("处理模式"))
        self.mode_group = QButtonGroup(self)
        self.song_radio = QRadioButton("完整歌曲（分离人声并混回伴奏）")
        self.voice_radio = QRadioButton("纯人声（干声转换）")
        self.song_radio.setChecked(True)
        self.mode_group.addButton(self.song_radio)
        self.mode_group.addButton(self.voice_radio)
        mode_row.addWidget(self.song_radio)
        mode_row.addWidget(self.voice_radio)
        mode_row.addStretch(1)
        src_lay.addLayout(mode_row)

        self.seedvc_mode_hint = QLabel("提示：Seed-VC 22 kHz 模型专为说话纯人声设计，已自动锁定为「纯人声（干声转换）」且无需手动移调。")
        self.seedvc_mode_hint.setObjectName("WarnLabel")
        self.seedvc_mode_hint.setWordWrap(True)
        self.seedvc_mode_hint.hide()
        src_lay.addWidget(self.seedvc_mode_hint)

        self.pitch_container = QWidget()
        p_lay = QHBoxLayout(self.pitch_container)
        p_lay.setContentsMargins(0, 2, 0, 0)
        p_lay.setSpacing(10)
        p_lay.addWidget(QLabel("移调（半音）"))
        self.pitch_spin = QSpinBox()
        self.pitch_spin.setRange(-24, 24)
        self.pitch_spin.setValue(0)
        self.pitch_spin.setSuffix(" 半音")
        self.pitch_spin.setFixedWidth(100)
        p_lay.addWidget(self.pitch_spin)
        p_hint = QLabel("男转女通常 +8~+12，女转男通常 -8~-12，同性 0。")
        p_hint.setObjectName("HintLabel")
        p_lay.addWidget(p_hint)
        p_lay.addStretch(1)
        src_lay.addWidget(self.pitch_container)

        root.addWidget(src_card)

        # --- Progress & Actions ---
        act_card, act_lay = self._make_card("执行与输出")

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        act_lay.addWidget(self.progress_bar)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self.convert_btn = QPushButton("开始转换")
        self.convert_btn.setObjectName("PrimaryBtn")
        self.convert_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.convert_btn.clicked.connect(self.start_conversion)
        btn_row.addWidget(self.convert_btn)

        self.play_btn = QPushButton("试听")
        self.play_btn.setEnabled(False)
        self.play_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.play_btn.clicked.connect(self.play_last)
        btn_row.addWidget(self.play_btn)

        self.stop_btn = QPushButton("停止")
        self.stop_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.stop_btn.clicked.connect(self.stop_audio)
        btn_row.addWidget(self.stop_btn)

        self.open_out_btn = QPushButton("输出目录")
        self.open_out_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.open_out_btn.clicked.connect(self._open_output_dir)
        btn_row.addWidget(self.open_out_btn)

        btn_row.addStretch(1)
        act_lay.addLayout(btn_row)

        self.status_label = QLabel("就绪：选择音频与目标音色后点击「开始转换」。")
        self.status_label.setObjectName("MutedLabel")
        self.status_label.setWordWrap(True)
        act_lay.addWidget(self.status_label)

        root.addWidget(act_card)
        root.addStretch(1)

    def _current_engine(self) -> str:
        return str(self.engine_combo.currentData() or "vc63")

    def _load_saved_state(self) -> None:
        saved = roles.selected("vc_engine")
        for idx in range(self.engine_combo.count()):
            if self.engine_combo.itemData(idx) == saved:
                self.engine_combo.setCurrentIndex(idx)
                break
        self._on_engine_changed()

    def _on_engine_changed(self) -> None:
        eng = self._current_engine()
        is_seed = eng == "seedvc"
        self.song_radio.setEnabled(not is_seed)
        if is_seed:
            self.voice_radio.setChecked(True)
        self.seedvc_mode_hint.setVisible(is_seed)
        self.pitch_container.setVisible(not is_seed)
        self.pitch_spin.setEnabled(not is_seed)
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

    def _browse_audio(self) -> None:
        fn, _ = QFileDialog.getOpenFileName(
            self,
            "选择源音频",
            "",
            "音频文件 (*.wav *.flac *.mp3 *.ogg *.m4a *.aac);;所有文件 (*.*)",
        )
        if fn:
            self.source_edit.setText(fn)

    def _set_status(self, text: str, error: bool = False) -> None:
        self.status_label.setText(text)
        self.status_label.setObjectName("ErrorLabel" if error else "MutedLabel")
        self.status_label.style().unpolish(self.status_label)
        self.status_label.style().polish(self.status_label)

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        self.convert_btn.setEnabled(not busy)
        self.engine_combo.setEnabled(not busy)
        self.role_combo.setEnabled(not busy)

    def _track_worker(self, w: TaskWorker) -> None:
        self._workers.append(w)
        w.finished.connect(lambda worker=w: self._drop_worker(worker))

    def _drop_worker(self, w: TaskWorker) -> None:
        if w in self._workers:
            self._workers.remove(w)
        w.deleteLater()

    def start_conversion(self) -> None:
        if self._busy:
            return
        if self.live_ctrl.alive():
            self._set_status("实时变声正在运行并占用显存，请先停止实时变声后再执行离线转换。", error=True)
            return

        eng = self._current_engine()
        role_name = self.role_combo.currentText().strip()
        if not role_name or role_name not in roles.catalog(eng):
            self._set_status("请先选择一个有效音色。", error=True)
            return

        src_text = self.source_edit.text().strip()
        src_path = Path(src_text)
        if not src_text or not src_path.is_file():
            self._set_status("请先选择有效的源音频文件。", error=True)
            return

        mode = "voice" if (eng == "seedvc" or self.voice_radio.isChecked()) else "song"
        pitch = 0 if eng == "seedvc" else int(self.pitch_spin.value())

        coordinator.OUT.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        target = coordinator.OUT / f"{eng}_{mode}_{stamp}.wav"

        try:
            roles.remember("vc_engine", eng)
        except OSError:
            pass

        self._set_busy(True)
        self.progress_bar.setRange(0, 0)  # indeterminate until percentage reported
        self._set_status(f"正在转换（{self.engine_combo.currentText()} · {role_name}）…")

        def _run(on_progress=None):
            self.coord.run_engine_job(
                mode,
                eng,
                role_name,
                [str(target), str(src_path), str(pitch)],
                on_progress=on_progress,
            )
            return target

        worker = TaskWorker(_run, pass_progress=True)
        worker.progress.connect(self._on_progress)
        worker.finished_ok.connect(self._on_done)
        worker.failed.connect(self._on_failed)
        self._track_worker(worker)
        worker.start()

    def _on_progress(self, text: str, pct: int) -> None:
        self._set_status(text)
        if pct >= 0:
            self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(max(0, min(100, pct)))
        else:
            self.progress_bar.setRange(0, 0)

    def _on_done(self, target: Any) -> None:
        self._set_busy(False)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(100)
        self._last_wav = Path(target)
        self.play_btn.setEnabled(self._last_wav.is_file())
        self._set_status(f"转换完成：{self._last_wav.name}")

    def _on_failed(self, err: str) -> None:
        self._set_busy(False)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self._set_status(f"转换失败：{err}", error=True)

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
