"""Voice role library management + Pretrained assets & HF mirror manager page."""
from __future__ import annotations

import json
import winsound
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

import roles
import vc_download
from ui.widgets import TaskWorker

KIND_SPECS: list[tuple[str, str]] = [
    ("rvc", "RVC v2"),
    ("seedvc", "Seed-VC"),
    ("vc63", "DDSP 6.3"),
    ("vc", "DDSP 6.1"),
    ("gsv5", "GPT-SoVITS v5"),
    ("tts", "GPT-SoVITS v2"),
]


class ImportRoleDialog(QDialog):
    """Modal dialog for importing a voice role for any supported engine off the UI thread."""

    def __init__(self, kind: str, kind_label: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.kind = kind
        self.kind_label = kind_label
        self._worker: TaskWorker | None = None
        self.imported_name: str | None = None

        self.setWindowTitle(f"导入角色 · {kind_label}")
        self.setMinimumWidth(520)
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(10)

        form = QFormLayout()
        form.setSpacing(8)

        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("输入 1–40 字的角色名称（同类不可重名）")
        form.addRow("角色名称", self.name_edit)

        self._file_specs: list[tuple[str, str, bool]] = self._specs_for_kind(self.kind)
        self._path_edits: list[QLineEdit] = []
        for idx, (lbl, filt, optional) in enumerate(self._file_specs):
            row_w = QWidget()
            row_l = QHBoxLayout(row_w)
            row_l.setContentsMargins(0, 0, 0, 0)
            row_l.setSpacing(6)
            edit = QLineEdit()
            edit.setPlaceholderText("可选，留空跳过" if optional else f"选择 {lbl}")
            btn = QPushButton("浏览…")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _c=False, i=idx, f=filt, t=lbl: self._pick_file(i, t, f))
            row_l.addWidget(edit, 1)
            row_l.addWidget(btn)
            self._path_edits.append(edit)
            form.addRow(lbl, row_w)

        self.lang_combo: QComboBox | None = None
        self.prompt_edit: QLineEdit | None = None
        if self.kind in ("gsv5", "tts"):
            self.lang_combo = QComboBox()
            self.lang_combo.addItems(["中文", "日文", "英文"] if self.kind == "gsv5" else ["中文", "日文"])
            form.addRow("参考语种", self.lang_combo)
            self.prompt_edit = QLineEdit()
            self.prompt_edit.setPlaceholderText("填入参考录音对应的准确台词（最多 300 字）")
            form.addRow("参考台词", self.prompt_edit)

        root.addLayout(form)

        self.hint_label = QLabel(self._hint_for_kind(self.kind))
        self.hint_label.setObjectName("MutedLabel")
        self.hint_label.setWordWrap(True)
        root.addWidget(self.hint_label)

        self.status_label = QLabel("")
        self.status_label.setObjectName("ErrorLabel")
        self.status_label.setWordWrap(True)
        root.addWidget(self.status_label)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        self.cancel_btn = QPushButton("取消")
        self.cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(self.cancel_btn)

        self.submit_btn = QPushButton("验证并导入")
        self.submit_btn.setObjectName("PrimaryBtn")
        self.submit_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.submit_btn.clicked.connect(self._submit)
        btn_row.addWidget(self.submit_btn)
        root.addLayout(btn_row)

    @staticmethod
    def _specs_for_kind(kind: str) -> list[tuple[str, str, bool]]:
        if kind == "rvc":
            return [
                ("RVC 模型权重 (.pth)", "RVC 权重 (*.pth)", False),
                ("特征索引 (.index，可选)", "FAISS 索引 (*.index)", True),
            ]
        if kind == "seedvc":
            return [("参考音频 (.wav / .flac)", "音频文件 (*.wav *.flac)", False)]
        if kind in ("vc63", "vc"):
            return [
                ("DDSP 权重 (.pt)", "DDSP 模型 (*.pt)", False),
                ("配置文件 (config.yaml)", "YAML 配置 (*.yaml)", False),
            ]
        if kind == "gsv5":
            return [
                ("SoVITS v5 权重 (.pth)", "SoVITS 权重 (*.pth)", False),
                ("参考录音 (.wav)", "WAV 音频 (*.wav)", False),
                ("GPT 权重 (.ckpt，可选)", "GPT 权重 (*.ckpt)", True),
            ]
        if kind == "tts":
            return [
                ("GPT 权重 (.ckpt)", "GPT 权重 (*.ckpt)", False),
                ("SoVITS 权重 (.pth)", "SoVITS 权重 (*.pth)", False),
                ("参考录音 (.wav)", "WAV 音频 (*.wav)", False),
            ]
        # bert
        return [
            ("参考录音 (.wav，可选)", "WAV 音频 (*.wav)", True),
            ("专用权重 (.pt，可选)", "BertVITS2pp 权重 (*.pt)", True),
        ]

    @staticmethod
    def _hint_for_kind(kind: str) -> str:
        hints = {
            "rvc": "选择标准 RVC v1/v2 的 .pth 权重；如有配套 .index 特征索引可一并导入提升音色还原度。",
            "seedvc": "仅需 3–30 秒清晰干声 WAV/FLAC 即可零样本变声，无需训练模型。",
            "vc63": "配对选择 DDSP 6.3 的 .pt 与 config.yaml（含 n_aux_layers / n_aux_chans、44.1 kHz）。",
            "vc": "配对选择 DDSP 6.1 的 .pt 与 config.yaml（ContentVec 768 L12、44.1 kHz、NSF-HiFiGAN）。",
            "gsv5": "选择 GPT-SoVITS v5 (.pth) 与 3–10 秒干净 WAV；.ckpt 可留空默认复用内置底模。",
            "tts": "配对选择 GPT-SoVITS v2 的 .ckpt、.pth 与 3–10 秒干净 WAV。",
            "bert": "至少选择一个 3–10 秒 WAV 或 BertVITS2pp 专用 .pt 权重。",
        }
        return hints.get(kind, "") + " 文件将安全复制到本地 roles 目录。"

    def _pick_file(self, idx: int, title: str, filt: str) -> None:
        fn, _ = QFileDialog.getOpenFileName(self, f"选择 {title}", "", filt)
        if not fn:
            return
        self._path_edits[idx].setText(fn)
        p = Path(fn)
        if not self.name_edit.text().strip():
            self.name_edit.setText(p.stem[:32])
        # Auto-fill config.yaml next to DDSP .pt
        if self.kind in ("vc63", "vc") and idx == 0 and len(self._path_edits) > 1:
            cfg = p.parent / "config.yaml"
            if cfg.is_file() and not self._path_edits[1].text().strip():
                self._path_edits[1].setText(str(cfg))
        # Auto-fill added .index next to RVC .pth
        if self.kind == "rvc" and idx == 0 and len(self._path_edits) > 1 and not self._path_edits[1].text().strip():
            idx_files = list(p.parent.glob("*.index"))
            if len(idx_files) == 1:
                self._path_edits[1].setText(str(idx_files[0]))

    def _submit(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        name = self.name_edit.text().strip()
        if not name or len(name) > 40:
            self.status_label.setText("请输入 1 到 40 字的有效角色名。")
            return
        paths = [e.text().strip() for e in self._path_edits]
        for (lbl, _filt, optional), val in zip(self._file_specs, paths):
            if not optional and not val:
                self.status_label.setText(f"请先选择：{lbl}")
                return

        data: dict[str, Any] = {"name": name}
        if self.lang_combo is not None:
            data["language"] = self.lang_combo.currentText()
        if self.prompt_edit is not None:
            prompt = self.prompt_edit.text().strip()
            if not prompt:
                self.status_label.setText("请填写参考录音对应的准确台词。")
                return
            data["prompt"] = prompt

        self.submit_btn.setEnabled(False)
        self.cancel_btn.setEnabled(False)
        self.status_label.setObjectName("MutedLabel")
        self.status_label.style().unpolish(self.status_label)
        self.status_label.style().polish(self.status_label)
        self.status_label.setText("正在校验权重与复制文件，请稍候…")

        self._worker = TaskWorker(roles.add, self.kind, data, paths)
        self._worker.finished_ok.connect(lambda _r: self._on_import_ok(name))
        self._worker.failed.connect(self._on_import_fail)
        self._worker.finished.connect(self._worker.deleteLater)
        self._worker.start()

    def _on_import_ok(self, name: str) -> None:
        worker = self._worker
        self._worker = None
        if worker is not None and worker.isRunning():
            worker.wait(1000)
        self.imported_name = name
        self.accept()

    def _on_import_fail(self, err: str) -> None:
        worker = self._worker
        self._worker = None
        if worker is not None and worker.isRunning():
            worker.wait(1000)
        self.submit_btn.setEnabled(True)
        self.cancel_btn.setEnabled(True)
        self.status_label.setObjectName("ErrorLabel")
        self.status_label.style().unpolish(self.status_label)
        self.status_label.style().polish(self.status_label)
        self.status_label.setText(f"导入失败：{err}")

    def reject(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        super().reject()

    def closeEvent(self, event) -> None:
        if self._worker is not None and self._worker.isRunning():
            event.ignore()
            return
        super().closeEvent(event)


class RolesPage(QWidget):
    """Voice role library management + pretrained models / HF mirror downloader."""

    rolesChanged = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._bert_ok = roles.bert_available()
        self._kinds: list[tuple[str, str]] = list(KIND_SPECS)
        if self._bert_ok:
            self._kinds.append(("bert", "BertVITS2pp"))
        self._active_kind: str = "rvc"
        self._workers: list[TaskWorker] = []
        self._asset_labels: dict[str, QLabel] = {}
        self._dl_busy = False

        self._build_ui()
        self.select_kind("rvc")
        self.refresh_assets()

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

        # --- Role library card ---
        lib_card, lib_lay = self._make_card()
        head = QHBoxLayout()
        title = QLabel("音色库管理")
        title.setObjectName("SectionTitle")
        head.addWidget(title)
        head.addStretch(1)

        self.import_btn = QPushButton("+ 导入角色…")
        self.import_btn.setObjectName("PrimaryBtn")
        self.import_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.import_btn.clicked.connect(self._open_import_dialog)
        head.addWidget(self.import_btn)
        lib_lay.addLayout(head)

        # Engine filter tabs
        tabs_row = QHBoxLayout()
        tabs_row.setSpacing(6)
        self.kind_group = QButtonGroup(self)
        self.kind_group.setExclusive(True)
        self.kind_buttons: dict[str, QPushButton] = {}
        for key, label in self._kinds:
            btn = QPushButton(label)
            btn.setCheckable(True)
            btn.setProperty("segmented", True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _c=False, k=key: self.select_kind(k))
            self.kind_group.addButton(btn)
            self.kind_buttons[key] = btn
            tabs_row.addWidget(btn)
        tabs_row.addStretch(1)
        lib_lay.addLayout(tabs_row)

        self.role_list = QListWidget()
        self.role_list.setMinimumHeight(180)
        self.role_list.currentItemChanged.connect(self._on_role_selected)
        lib_lay.addWidget(self.role_list)

        role_act_row = QHBoxLayout()
        role_act_row.setSpacing(8)
        self.preview_ref_btn = QPushButton("试听参考")
        self.preview_ref_btn.setEnabled(False)
        self.preview_ref_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.preview_ref_btn.clicked.connect(self._preview_selected_ref)
        role_act_row.addWidget(self.preview_ref_btn)

        self.stop_preview_btn = QPushButton("停止试听")
        self.stop_preview_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.stop_preview_btn.clicked.connect(self._stop_preview)
        role_act_row.addWidget(self.stop_preview_btn)

        self.delete_btn = QPushButton("删除所选角色")
        self.delete_btn.setObjectName("DangerBtn")
        self.delete_btn.setEnabled(False)
        self.delete_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.delete_btn.clicked.connect(self._delete_selected)
        role_act_row.addWidget(self.delete_btn)

        role_act_row.addStretch(1)
        self.role_count_label = QLabel("0 个角色")
        self.role_count_label.setObjectName("MutedLabel")
        role_act_row.addWidget(self.role_count_label)
        lib_lay.addLayout(role_act_row)
        root.addWidget(lib_card)

        # --- Pretrained Models & HF Mirror Card ---
        asset_card, asset_lay = self._make_card("基础模型与镜像源")

        for key in ("contentvec", "rmvpe", "seedvc", "starter_rvc"):
            row = QHBoxLayout()
            spec = vc_download.ASSET_SPECS[key]
            name_lbl = QLabel(spec["label"])
            stat_lbl = QLabel("检测中…")
            stat_lbl.setObjectName("TelemetryPill")
            row.addWidget(name_lbl, 1)
            row.addWidget(stat_lbl)
            asset_lay.addLayout(row)
            self._asset_labels[key] = stat_lbl

        mirror_row = QHBoxLayout()
        mirror_row.setSpacing(8)
        mirror_row.addWidget(QLabel("HF_ENDPOINT 镜像"))
        self.mirror_edit = QLineEdit()
        self.mirror_edit.setPlaceholderText("留空自动使用官方源并在失败时回退 hf-mirror.com")
        cfg = roles.load_vc_config()
        self.mirror_edit.setText(str(cfg.get("hf_endpoint") or ""))
        self.mirror_edit.editingFinished.connect(self._save_mirror)
        mirror_row.addWidget(self.mirror_edit, 1)

        mirror_preset_btn = QPushButton("使用 hf-mirror")
        mirror_preset_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        mirror_preset_btn.clicked.connect(self._fill_hf_mirror)
        mirror_row.addWidget(mirror_preset_btn)

        self.download_btn = QPushButton("检查/补全下载")
        self.download_btn.setObjectName("PrimaryBtn")
        self.download_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.download_btn.clicked.connect(self._start_asset_download)
        mirror_row.addWidget(self.download_btn)
        asset_lay.addLayout(mirror_row)

        self.dl_progress = QProgressBar()
        self.dl_progress.setRange(0, 100)
        self.dl_progress.setValue(0)
        asset_lay.addWidget(self.dl_progress)

        self.dl_status = QLabel("提示：缺失的基础模型可一键补全，支持断点重试与镜像回退。")
        self.dl_status.setObjectName("MutedLabel")
        self.dl_status.setWordWrap(True)
        asset_lay.addWidget(self.dl_status)

        root.addWidget(asset_card)
        root.addStretch(1)

    def _imported_names(self, kind: str) -> set[str]:
        names: set[str] = set()
        base = roles.LIB / kind
        if not base.is_dir():
            return names
        for info in base.glob("*/role.json"):
            try:
                data = json.loads(info.read_text(encoding="utf8"))
                if isinstance(data, dict) and data.get("name"):
                    names.add(str(data["name"]))
            except (OSError, ValueError, TypeError):
                continue
        return names

    def select_kind(self, kind: str) -> None:
        self._active_kind = kind
        btn = self.kind_buttons.get(kind)
        if btn is not None:
            btn.setChecked(True)
        self.refresh_roles()

    def _summarize_role(self, kind: str, info: dict[str, Any], is_imported: bool) -> str:
        origin = "已导入" if is_imported else "内置/映射"
        if kind == "rvc":
            idx = "含 .index" if info.get("index") else "无索引"
            return f"{origin} · {info.get('version', 'v2')} · {info.get('sr', '48k')} · f0={info.get('f0', 1)} · {idx}"
        if kind == "seedvc":
            ref = Path(info["reference"]).name if info.get("reference") else "-"
            return f"{origin} · 零样本参考: {ref}"
        if kind in ("vc63", "vc"):
            model_name = Path(info["model"]).name if info.get("model") else "-"
            return f"{origin} · {model_name} · t_start={info.get('start', 0.0)}"
        if kind in ("gsv5", "tts"):
            lang = info.get("language", "-")
            ref = Path(info["reference"]).name if info.get("reference") else "-"
            return f"{origin} · {lang} · 参考: {ref}"
        # bert
        parts = [origin]
        if info.get("reference"):
            parts.append(f"参考: {Path(info['reference']).name}")
        if info.get("checkpoint"):
            parts.append(f"权重: {Path(info['checkpoint']).name}")
        return " · ".join(parts)

    def refresh_roles(self) -> None:
        kind = self._active_kind
        cat = roles.catalog(kind)
        imported = self._imported_names(kind)
        self.role_list.clear()
        for name, info in cat.items():
            is_imp = name in imported
            summary = self._summarize_role(kind, info, is_imp)
            item = QListWidgetItem(f"{name}\n   {summary}")
            item.setData(
                Qt.ItemDataRole.UserRole,
                {
                    "kind": kind,
                    "name": name,
                    "info": info,
                    "deletable": is_imp,
                },
            )
            self.role_list.addItem(item)
        self.role_count_label.setText(f"{len(cat)} 个角色")
        self._on_role_selected(self.role_list.currentItem(), None)

    def _on_role_selected(self, current: QListWidgetItem | None, _prev: QListWidgetItem | None) -> None:
        if current is None:
            self.preview_ref_btn.setEnabled(False)
            self.delete_btn.setEnabled(False)
            return
        meta = current.data(Qt.ItemDataRole.UserRole) or {}
        info = meta.get("info") or {}
        ref = info.get("reference")
        can_play = bool(ref and Path(ref).is_file() and Path(ref).suffix.lower() == ".wav")
        self.preview_ref_btn.setEnabled(can_play)
        self.delete_btn.setEnabled(bool(meta.get("deletable")))

    def _preview_selected_ref(self) -> None:
        cur = self.role_list.currentItem()
        if cur is None:
            return
        meta = cur.data(Qt.ItemDataRole.UserRole) or {}
        ref = (meta.get("info") or {}).get("reference")
        if ref and Path(ref).is_file():
            try:
                winsound.PlaySound(str(ref), winsound.SND_FILENAME | winsound.SND_ASYNC)
            except RuntimeError as exc:
                self.dl_status.setText(f"试听失败：{exc}")

    def _stop_preview(self) -> None:
        try:
            winsound.PlaySound(None, winsound.SND_PURGE)
        except RuntimeError:
            pass

    def _delete_selected(self) -> None:
        cur = self.role_list.currentItem()
        if cur is None:
            return
        meta = cur.data(Qt.ItemDataRole.UserRole) or {}
        if not meta.get("deletable"):
            return
        kind = meta["kind"]
        name = meta["name"]
        reply = QMessageBox.question(
            self,
            "确认删除角色",
            f"确定要永久删除已导入角色「{name}」吗？\n（仅删除本地 roles 目录副本，不影响原始文件。）",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        if roles.delete_role(kind, name):
            self.refresh_roles()
            self.rolesChanged.emit()

    def _open_import_dialog(self) -> None:
        label = dict(self._kinds).get(self._active_kind, self._active_kind)
        dlg = ImportRoleDialog(self._active_kind, label, self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self.refresh_roles()
            self.rolesChanged.emit()

    # ---------------- Pretrained Assets & Mirror ----------------

    def refresh_assets(self) -> None:
        status = vc_download.check_assets()
        for key, lbl in self._asset_labels.items():
            info = status.get(key) or {}
            if info.get("ready"):
                lbl.setText(f"已就绪 ({info.get('size_mb', 0):.1f} MB)")
                lbl.setStyleSheet("color: #4ade80;")
            else:
                lbl.setText("未下载")
                lbl.setStyleSheet("color: #f59e0b;")

    def _save_mirror(self) -> None:
        try:
            roles.save_vc_config({"hf_endpoint": self.mirror_edit.text().strip()})
        except OSError:
            pass

    def _fill_hf_mirror(self) -> None:
        self.mirror_edit.setText(vc_download.MIRROR_HF_ENDPOINT)
        self._save_mirror()

    def _track_worker(self, w: TaskWorker) -> None:
        self._workers.append(w)
        w.finished.connect(lambda worker=w: self._drop_worker(worker))

    def _drop_worker(self, w: TaskWorker) -> None:
        if w in self._workers:
            self._workers.remove(w)
        w.deleteLater()

    def _start_asset_download(self) -> None:
        if self._dl_busy:
            return
        self._save_mirror()
        endpoint = vc_download.resolve_hf_endpoint(self.mirror_edit.text().strip())
        status = vc_download.check_assets()
        missing = [k for k in ("contentvec", "rmvpe", "seedvc", "starter_rvc") if not status[k]["ready"]]
        if not missing:
            self.refresh_assets()
            imported = vc_download.ensure_starter_rvc_imported()
            if imported:
                self.refresh_roles()
                self.rolesChanged.emit()
            self.dl_status.setText("全部基础模型已就绪，无需下载。")
            self.dl_progress.setValue(100)
            return

        self._dl_busy = True
        self.download_btn.setEnabled(False)
        self.dl_progress.setRange(0, 100)
        self.dl_progress.setValue(0)
        self.dl_status.setText(f"正在通过 {endpoint} 下载缺失模型：{', '.join(missing)}…")

        def _run(on_progress=None):
            total_keys = len(missing)
            for i, key in enumerate(missing):
                def _cb(done: int, total: int, label: str, idx=i):
                    if on_progress is None:
                        return
                    file_pct = (done / total) if total > 0 else 0.0
                    overall = int(((idx + file_pct) / total_keys) * 100)
                    mb_done = done / (1024 * 1024)
                    mb_tot = total / (1024 * 1024)
                    msg = f"[{idx + 1}/{total_keys}] {label} ({mb_done:.1f}/{mb_tot:.1f} MB)" if total > 0 else f"[{idx + 1}/{total_keys}] {label}"
                    on_progress(msg, overall)

                vc_download.download_asset(key, endpoint=endpoint, on_progress=_cb)
            imported_name = vc_download.ensure_starter_rvc_imported()
            return imported_name

        worker = TaskWorker(_run, pass_progress=True)
        worker.progress.connect(self._on_dl_progress)
        worker.finished_ok.connect(self._on_dl_done)
        worker.failed.connect(self._on_dl_failed)
        self._track_worker(worker)
        worker.start()

    def _on_dl_progress(self, text: str, pct: int) -> None:
        self.dl_status.setText(text)
        if pct >= 0:
            self.dl_progress.setValue(max(0, min(100, pct)))

    def _on_dl_done(self, imported: Any) -> None:
        self._dl_busy = False
        self.download_btn.setEnabled(True)
        self.dl_progress.setValue(100)
        self.refresh_assets()
        self.refresh_roles()
        self.rolesChanged.emit()
        extra = f"（已自动导入示例音色：{imported}）" if imported else ""
        self.dl_status.setText(f"基础模型补全完成！{extra}")

    def _on_dl_failed(self, err: str) -> None:
        self._dl_busy = False
        self.download_btn.setEnabled(True)
        self.refresh_assets()
        self.dl_status.setText(f"下载失败：{err}")

    def shutdown(self) -> None:
        self._stop_preview()
        for worker in list(self._workers):
            if worker.isRunning():
                worker.wait(5000)
