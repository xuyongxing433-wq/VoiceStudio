# VoiceStudio Real-Time Multi-Engine Voice Changer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a native Windows PySide6 desktop real-time voice changer application (`VoiceStudio.exe` / `app.py`) integrating **RVC v2**, **Seed-VC (22 kHz HiFT fast speech)**, and existing **DDSP-SVC 6.3 & 6.1** over a unified SOLA streaming worker (`vc_worker.py`), while preserving existing **角色配音** (`GPT-SoVITS v5`, `GPT-SoVITS v2`, optional `BertVITS2pp`) and **AI 翻唱与离线变声** plus `coordinator.py` / `web_studio.py` coexistence.

**Architecture:** All live audio capture/playback (`sounddevice` + SOLA crossfade + noise gate + optional ear-monitor) and GPU inference run inside an isolated `vc_worker.py` subprocess per active VC engine, holding `coordinator.GpuLock` while streaming and emitting 30–60 Hz JSON telemetry to the PySide6 GUI. This eliminates `DDSP 6.1` vs `6.3` module collisions, protects the 8 GB RTX 4060 from VRAM clashes with `web_studio.py` and resident TTS workers, and keeps the desktop UI responsive at 60fps.

**Tech Stack:** Python 3.10.22 (`E:\AI\VoiceStudio\env`), PySide6 (Qt6), PyTorch 2.6.0+cu124, `sounddevice`, `soundfile`, `torchfcpe`, `faiss-cpu`, `transformers==4.44.2`, `huggingface_hub`, Win32 `RegisterHotKey` (`ctypes`), Windows `csc.exe` (native `.exe` launcher).

**Spec:** `E:\AI\VoiceStudio\docs\superpowers\specs\2026-12-25-voicestudio-realtime-vc-app-design.md`

## Global Constraints

- OS / Hardware: Windows 10/11, NVIDIA GeForce RTX 4060 Laptop GPU (8188 MiB VRAM), `VB-CABLE` already installed.
- Preserve existing `E:\AI\VoiceStudio\env` pinned versions: `torch==2.6.0+cu124`, `numpy==1.26.4`, `transformers==4.44.2` must NOT be upgraded or broken. Install new packages via `C:\Users\Administrator\.agent-reach\venv\Scripts\uv.exe pip install --python E:\AI\VoiceStudio\env\Scripts\python.exe` with explicit version constraints.
- Never break existing `GPT-SoVITS v5` (`gsv5`), `GPT-SoVITS v2` (`tts`), `DDSP-SVC 6.3` (`vc63`), `DDSP-SVC 6.1` (`vc`), `coordinator.py`, `web_studio.py`, or `studio.py`.
- `BertVITS2pp` is optional at runtime (`roles.BASE.is_file()`): gracefully hide/disable when absent instead of crashing.
- Reuse existing `DDSP-SVC-6.1/pretrain/contentvec/pytorch_model.bin` (378 MB HuggingFace ContentVec 768) for RVC v2 (no `fairseq`).
- Seed-VC ships ONLY the fast **22 kHz HiFT real-time speech** checkpoint (no 44 kHz BigVGAN singing model, no manual pitch shift in Seed-VC UI).
- Pre-download during build: `pretrain/rvc/rmvpe.pt`, Seed-VC 22 kHz HiFT weights in `pretrain/seedvc/`, and 1 starter RVC v2 voice in `roles/rvc/` (with `HF_ENDPOINT` mirror fallback `https://hf-mirror.com`).
- Single active GPU owner via `coordinator.GpuLock` (`logs/gpu.lock`) + `logs/resident.json`; never run Live VC and TTS workers concurrently on 8 GB VRAM.
- Workspace `E:\AI\VoiceStudio` is not a Git repository; verify each task with automated pytest/script checks rather than `git commit`.

## Review Focus

1. **Corrupt or mismatched model/config files**: Importing a DDSP/GPT-SoVITS `.pth` into RVC, or loading a truncated `vc_config.json` / `vc_presets.json`, must fail with a clear Chinese error message or fall back to safe defaults without corrupting existing `roles/`. *(Pinned in Task 2)*
2. **Ear-monitor stream stall / device underrun**: If the secondary headphone monitor device slows down or disconnects, the primary `CABLE Input` stream must NEVER block or drop frames. *(Pinned in Task 3)*
3. **Sample-rate mismatch between Windows audio device and VC engine**: Many Windows mics/VB-CABLE run at 48 kHz while RVC v2 runs at 40 kHz and Seed-VC runs at 22.05 kHz; the streaming pipeline must cleanly resample I/O without pitch drift or buffer length mismatch. *(Pinned in Task 3)*
4. **Cross-process VRAM contention & crash recovery**: While `vc_worker.py` holds `GpuLock`, sibling `StudioCoordinator` / `web_studio.py` calls must fail cleanly with `BusyError`; if `vc_worker.py` crashes unexpectedly, `GpuLock` must be released immediately so subsequent TTS/VC starts work. *(Pinned in Task 6)*
5. **Global hotkey registration conflicts**: If another Windows app (e.g., game overlay or QQ) already registered `Alt+S`, `HotkeyManager` must catch the Win32 `RegisterHotKey` failure gracefully and display a non-fatal status hint instead of crashing startup. *(Pinned in Task 7)*

---

## File Map

- `E:\AI\VoiceStudio\vc_download.py` — Pretrained & starter model status checker and mirror-aware downloader (`HF_ENDPOINT`).
- `E:\AI\VoiceStudio\roles.py` — Extend role catalog (`rvc`, `seedvc`), validation, deletion, `bert_available()`, and atomic `vc_config.json` / `vc_presets.json` persistence.
- `E:\AI\VoiceStudio\vc_engine\base.py` — `VCBackend` protocol, `VCParams`, `TelemetrySnapshot`, `AudioDeviceInfo`, device discovery helpers.
- `E:\AI\VoiceStudio\vc_engine\stream.py` — Unified `sounddevice` streaming engine with SOLA crossfade, RMS noise gate, Bypass/Mute, dual-output ear-monitor ring buffer, and resampling.
- `E:\AI\VoiceStudio\vc_engine\rvc_backend.py` — Pure-PyTorch RVC v2 (and v1 fallback) inference using local ContentVec 768 + `torchfcpe`/`rmvpe.pt` + optional FAISS `.index`.
- `E:\AI\VoiceStudio\vc_engine\ddsp_backend.py` — Isolated adapter for `DDSP-SVC 6.3` (`vc63`) and `DDSP-SVC 6.1` (`vc`).
- `E:\AI\VoiceStudio\vc_engine\seedvc_backend.py` — Zero-shot Seed-VC 22 kHz HiFT streaming backend with cached reference prompt embeddings.
- `E:\AI\VoiceStudio\vc_worker.py` — Dedicated JSON-lines stdio streaming worker process holding `GpuLock`.
- `E:\AI\VoiceStudio\coordinator.py` — Add `LiveVcController` integrating `vc_worker.py` with `GpuLock` and resident eviction.
- `E:\AI\VoiceStudio\engine.py` — Extend offline `convert` mode to support `rvc` and `seedvc` alongside `vc` / `vc63`.
- `E:\AI\VoiceStudio\ui\theme.py` — Dark/Light QSS themes and typography tokens.
- `E:\AI\VoiceStudio\ui\widgets.py` — `VUMeterWidget`, `SliderSpinRow`, `RoleCard`, Win32 `HotkeyManager`.
- `E:\AI\VoiceStudio\ui\live_vc_page.py` — Landing page: 4-engine real-time voice changer console.
- `E:\AI\VoiceStudio\ui\tts_page.py` — Ported `角色配音` (`gsv5`, `tts`, optional `bert`).
- `E:\AI\VoiceStudio\ui\offline_vc_page.py` — Ported `翻唱与离线变声` (MDX + DDSP 6.3/6.1, RVC v2, Seed-VC).
- `E:\AI\VoiceStudio\ui\roles_page.py` — Unified role library manager + pretrained/mirror downloader UI.
- `E:\AI\VoiceStudio\ui\main_window.py` — Sidebar shell, top telemetry bar, `QSystemTrayIcon`, global hotkey wiring.
- `E:\AI\VoiceStudio\app.py` — PySide6 entry point, `QLocalServer` single-instance guard, `--check` mode.
- `E:\AI\VoiceStudio\launcher\VoiceStudio.cs` + `VoiceStudio.exe` + Desktop shortcut `声线工作台.lnk`.

---

### Task 1: Environment Packages, Pretrained Downloader & Starter Assets

**Files:**
- Create: `E:\AI\VoiceStudio\vc_download.py`
- Create: `E:\AI\VoiceStudio\tests\test_vc_download.py`

**Interfaces:**
- Consumes: `roles.ROOT`, `roles.DDSP`, `roles.LIB`
- Produces:
  - `ASSET_SPECS: dict[str, dict]` (keys: `"contentvec"`, `"rmvpe"`, `"seedvc"`, `"starter_rvc"`)
  - `check_assets(root: Path = ROOT) -> dict[str, dict]` returning `{key: {"ready": bool, "path": str, "size_mb": float, "label": str}}`
  - `resolve_hf_endpoint(preferred: str | None = None) -> str` (honors user setting, falls back to `https://hf-mirror.com`)
  - `download_asset(key: str, endpoint: str | None = None, on_progress=None, root: Path = ROOT) -> Path`

- [ ] **Step 1: Install required Python packages into `E:\AI\VoiceStudio\env` without altering pinned ML libs**

Run:
```powershell
$uv = "C:\Users\Administrator\.agent-reach\venv\Scripts\uv.exe"
$py = "E:\AI\VoiceStudio\env\Scripts\python.exe"
& $uv pip install --python $py --no-upgrade "PySide6>=6.7,<6.10" "faiss-cpu" "munch" "huggingface-hub" "pytest"
& $py -c "import torch, numpy, transformers, PySide6, faiss, munch, huggingface_hub; assert torch.__version__.startswith('2.6.0') and numpy.__version__=='1.26.4' and transformers.__version__=='4.44.2'; print('OK', PySide6.__version__)"
```
Expected: `OK <PySide6 version>` with exit code 0 and pinned versions untouched.

- [ ] **Step 2: Write failing tests in `E:\AI\VoiceStudio\tests\test_vc_download.py`**

```python
from pathlib import Path
import vc_download

def test_check_assets_reports_missing_on_empty_root(tmp_path):
    status = vc_download.check_assets(root=tmp_path)
    assert set(status) >= {"contentvec", "rmvpe", "seedvc", "starter_rvc"}
    assert status["rmvpe"]["ready"] is False
    assert status["seedvc"]["ready"] is False

def test_resolve_hf_endpoint_prefers_mirror_fallback():
    assert vc_download.resolve_hf_endpoint("https://hf-mirror.com") == "https://hf-mirror.com"
    assert vc_download.resolve_hf_endpoint("").startswith("https://")
```

- [ ] **Step 3: Run test to verify failure**

Run: `E:\AI\VoiceStudio\env\Scripts\python.exe -m pytest E:\AI\VoiceStudio\tests\test_vc_download.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'vc_download'`).

- [ ] **Step 4: Implement `E:\AI\VoiceStudio\vc_download.py`**

Define `ASSET_SPECS` for:
- `"contentvec"`: checks `DDSP-SVC-6.1/pretrain/contentvec/pytorch_model.bin` (already present).
- `"rmvpe"`: `lj1995/VoiceConversionWebUI` -> `rmvpe.pt` saved to `pretrain/rvc/rmvpe.pt`.
- `"seedvc"`: `Plachta/Seed-VC` 22 kHz real-time DiT checkpoint + config + HiFT + CAMPPlus (`DiT_uvit_tat_xlsr_ema.pth`, `config_dit_mel_seed_uvit_xlsr_tiny.yml`, `campplus_cn_common.bin`, `hift.pt`) + semantic model cached under `pretrain/seedvc/` and `hf/`.
- `"starter_rvc"`: curated verified RVC v2 `.pth` (plus optional `.index`) saved to `pretrain/rvc/starter/` (and auto-importable into `roles/rvc/`).
Implement `check_assets`, `resolve_hf_endpoint`, and `download_asset` using `huggingface_hub.hf_hub_download` with automatic fallback from primary `huggingface.co` to `https://hf-mirror.com` on connection/timeout errors, streaming progress callbacks, and atomic file placement.

- [ ] **Step 5: Run tests and execute build-time download of `rmvpe`, `seedvc`, and `starter_rvc`**

Run:
```powershell
E:\AI\VoiceStudio\env\Scripts\python.exe -m pytest E:\AI\VoiceStudio\tests\test_vc_download.py -v
E:\AI\VoiceStudio\env\Scripts\python.exe E:\AI\VoiceStudio\vc_download.py --fetch-all
```
Expected: All tests PASS; `check_assets()` reports `ready=True` for `contentvec`, `rmvpe`, `seedvc`, and `starter_rvc`.

---

### Task 2: Extended Role Library, Validation & Config/Preset Persistence (`roles.py`)

**Files:**
- Modify: `E:\AI\VoiceStudio\roles.py`
- Create: `E:\AI\VoiceStudio\tests\test_roles_vc.py`

**Interfaces:**
- Consumes: `vc_download.check_assets` (optional starter import helper)
- Produces (in `roles.py`):
  - `FILES['rvc'] = ('model.pth', 'added.index')`, `FILES['seedvc'] = ('reference.wav',)`
  - `LIVE_ENGINES = ('rvc', 'seedvc', 'vc63', 'vc')`
  - `bert_available() -> bool`
  - `validate_rvc(folder: Path, data: dict) -> None` (validates RVC `.pth` header keys `weight` & `config`, rejects DDSP/GSV checkpoints, records `sr`, `version`, `f0`)
  - `validate_seedvc(folder: Path, data: dict) -> None` (validates 3–30s finite WAV/FLAC)
  - `delete_role(kind: str, name: str) -> bool` (deletes only user-imported roles under `LIB/kind/`, refuses built-in external paths)
  - `load_vc_config() -> dict`, `save_vc_config(cfg: dict) -> dict` (`LIB/vc_config.json`, atomic write, corrupt-JSON fallback to `VC_CONFIG_DEFAULTS`)
  - `load_vc_presets() -> dict`, `get_vc_preset(engine: str, role: str) -> dict`, `save_vc_preset(engine: str, role: str, params: dict) -> dict` (`LIB/vc_presets.json`)

- [ ] **Step 1: Write failing tests in `E:\AI\VoiceStudio\tests\test_roles_vc.py` (including Review Focus #1)**

```python
import json, torch, numpy as np, soundfile as sf
import roles

def test_validate_rvc_rejects_non_rvc_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(roles, "LIB", tmp_path)
    bad = tmp_path / "fake_ddsp.pth"
    torch.save({"model": {"a": torch.zeros(2)}}, bad)
    try:
        roles.add("rvc", {"name": "坏模型"}, [str(bad), ""])
        assert False, "Expected ValueError for non-RVC checkpoint"
    except ValueError as exc:
        assert "RVC" in str(exc)

def test_corrupt_vc_config_falls_back_cleanly(tmp_path, monkeypatch):
    monkeypatch.setattr(roles, "LIB", tmp_path)
    (tmp_path / "vc_config.json").write_text("{corrupt json", encoding="utf8")
    cfg = roles.load_vc_config()
    assert cfg["live_engine"] in roles.LIVE_ENGINES
    assert cfg["theme"] in ("dark", "light")

def test_seedvc_catalog_surfaces_existing_references_and_custom_wav(tmp_path, monkeypatch):
    monkeypatch.setattr(roles, "LIB", tmp_path)
    wav = tmp_path / "ref.wav"
    sf.write(wav, np.sin(np.linspace(0, 200, 44100 * 4)).astype("float32") * 0.2, 44100)
    roles.add("seedvc", {"name": "测试参考"}, [str(wav)])
    cat = roles.catalog("seedvc")
    assert "测试参考" in cat
    assert roles.delete_role("seedvc", "测试参考") is True
    assert "测试参考" not in roles.catalog("seedvc")

def test_vc_presets_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(roles, "LIB", tmp_path)
    roles.save_vc_preset("rvc", "猫姬", {"pitch": 6, "index_rate": 0.45})
    got = roles.get_vc_preset("rvc", "猫姬")
    assert got["pitch"] == 6 and got["index_rate"] == 0.45
```

- [ ] **Step 2: Run test to verify failure**

Run: `E:\AI\VoiceStudio\env\Scripts\python.exe -m pytest E:\AI\VoiceStudio\tests\test_roles_vc.py -v`
Expected: FAIL (`AttributeError: module 'roles' has no attribute 'LIVE_ENGINES'`).

- [ ] **Step 3: Implement `roles.py` extensions and import starter RVC model**

Extend `roles.py` cleanly while keeping all existing `gsv5`, `bert`, `tts`, `vc`, `vc63` functions and schemas untouched. In `catalog('seedvc')`, auto-include WAV references from `catalog('gsv5')`, `catalog('bert')`, and `catalog('tts')` (prefixed `参考 · `, deduplicated by resolved file path). Add `bert_available() -> bool` checking `(BERT / 'runtime/python/python.exe').is_file() and BASE.is_file()`.

- [ ] **Step 4: Run tests and register downloaded starter RVC voice into `roles/rvc/`**

Run:
```powershell
E:\AI\VoiceStudio\env\Scripts\python.exe -m pytest E:\AI\VoiceStudio\tests\test_roles_vc.py -v
E:\AI\VoiceStudio\env\Scripts\python.exe -c "import roles, vc_download; vc_download.ensure_starter_rvc_imported(); print('RVC:', list(roles.catalog('rvc'))); print('SeedVC:', list(roles.catalog('seedvc')))"
```
Expected: All tests PASS; `roles.catalog('rvc')` has >=1 starter role and `roles.catalog('seedvc')` surfaces existing references.

---

### Task 3: Unified Real-Time Streaming Engine (`vc_engine/base.py`, `vc_engine/stream.py`)

**Files:**
- Create: `E:\AI\VoiceStudio\vc_engine\__init__.py`
- Create: `E:\AI\VoiceStudio\vc_engine\base.py`
- Create: `E:\AI\VoiceStudio\vc_engine\stream.py`
- Create: `E:\AI\VoiceStudio\tests\test_vc_stream.py`

**Interfaces:**
- Consumes: `sounddevice`, `torch`, `torchaudio`, `numpy`
- Produces:
  - `VCParams` dataclass (`pitch: float = 0.0`, `threshold_db: float = -45.0`, `block_time: float = 0.16`, `crossfade_time: float = 0.04`, `extra_time: float = 1.0`, `index_rate: float = 0.5`, `rms_mix_rate: float = 0.25`, `protect: float = 0.33`, `f0_method: str = "fcpe"`, `diffusion_steps: int = 6`, `inference_cfg_rate: float = 0.7`, `formant_shift: float = 0.0`, `infer_step: int = 10`, `t_start: float = 0.0`)
  - `TelemetrySnapshot` dataclass (`input_db: float`, `output_db: float`, `infer_ms: float`, `block_ms: float`, `xruns: int`, `state: str`)
  - `VCBackend` protocol: `sample_rate: int`, `load(role: dict, device: str) -> None`, `convert_chunk(audio: np.ndarray, sr: int, params: VCParams, return_length: int) -> np.ndarray`, `unload() -> None`
  - `list_audio_devices() -> dict[str, list[dict]]` (returns `{"inputs": [...], "outputs": [...], "default_input": int|None, "default_output": int|None}`, filtering `CABLE Output` from recommended inputs and flagging `CABLE Input` outputs)
  - `SOLAStreamEngine(backend: VCBackend, params: VCParams, on_telemetry=None)` with `process_block(indata: np.ndarray, device_sr: int) -> np.ndarray`, `start(input_dev, output_dev, monitor_dev=None, monitor_gain=0.8)`, `stop()`, `set_params(params)`, `set_bypass(on: bool)`, `set_mute(on: bool)`, `set_monitor(enabled: bool, device=None, gain: float = 0.8)`

- [ ] **Step 1: Write failing tests in `E:\AI\VoiceStudio\tests\test_vc_stream.py` (including Review Focus #2 and #3)**

```python
import numpy as np
from vc_engine.base import VCParams
from vc_engine.stream import SOLAStreamEngine, MonitorRingBuffer

class EchoBackend:
    sample_rate = 40000
    calls = 0
    def load(self, role, device="cpu"): pass
    def convert_chunk(self, audio, sr, params, return_length):
        self.calls += 1
        return audio[-return_length:].astype(np.float32)
    def unload(self): pass

def test_noise_gate_skips_inference_on_silence():
    b = EchoBackend()
    eng = SOLAStreamEngine(b, VCParams(threshold_db=-30.0, block_time=0.1, crossfade_time=0.02, extra_time=0.2))
    out = eng.process_block(np.zeros(4000, dtype=np.float32), device_sr=40000)
    assert b.calls == 0 and np.allclose(out, 0.0)

def test_bypass_and_mute_behavior():
    b = EchoBackend()
    eng = SOLAStreamEngine(b, VCParams(threshold_db=-60.0, block_time=0.1, crossfade_time=0.02, extra_time=0.2))
    sig = (0.3 * np.sin(np.linspace(0, 50, 4000))).astype(np.float32)
    eng.set_bypass(True)
    out_bp = eng.process_block(sig, device_sr=40000)
    assert b.calls == 0 and np.allclose(out_bp, sig, atol=1e-4)
    eng.set_mute(True)
    out_m = eng.process_block(sig, device_sr=40000)
    assert np.allclose(out_m, 0.0)

def test_sample_rate_mismatch_resampling_preserves_length():
    # Review Focus #3: 48 kHz device with 40 kHz RVC engine
    b = EchoBackend()
    eng = SOLAStreamEngine(b, VCParams(threshold_db=-60.0, block_time=0.1, crossfade_time=0.02, extra_time=0.2))
    sig48 = (0.25 * np.sin(np.linspace(0, 60, 4800))).astype(np.float32)
    out48 = eng.process_block(sig48, device_sr=48000)
    assert out48.shape == (4800,) and np.isfinite(out48).all() and b.calls == 1

def test_monitor_ring_buffer_overflow_drops_oldest_never_blocks():
    # Review Focus #2: stalled monitor consumer must never block producer
    rb = MonitorRingBuffer(capacity_samples=4096)
    for _ in range(20):
        rb.push(np.ones(1024, dtype=np.float32))
    chunk = rb.pop(1024)
    assert chunk.shape == (1024,) and np.allclose(chunk, 1.0)
```

- [ ] **Step 2: Run test to verify failure**

Run: `E:\AI\VoiceStudio\env\Scripts\python.exe -m pytest E:\AI\VoiceStudio\tests\test_vc_stream.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'vc_engine'`).

- [ ] **Step 3: Implement `vc_engine/base.py` and `vc_engine/stream.py`**

Implement:
- `MonitorRingBuffer`: fixed-size circular numpy buffer with lightweight lock; `push()` overwrites oldest samples on overflow without blocking; `pop(n)` returns zero-padded tail on underrun.
- `SOLAStreamEngine.process_block`: resamples `indata` (`device_sr -> backend.sample_rate`) via cached linear/polyphase `scipy.signal.resample_poly` or `torchaudio.transforms.Resample`, appends to rolling input buffer, evaluates RMS dB noise gate, calls `backend.convert_chunk`, applies 10 ms SOLA cross-correlation + squared-sine crossfade, resamples back (`backend.sample_rate -> device_sr`), pushes to optional `MonitorRingBuffer`, and updates telemetry (`input_db`, `output_db`, `infer_ms`).
- `list_audio_devices`: prefers WASAPI / MME devices consistently so input and `CABLE Input` output pair cleanly.

- [ ] **Step 4: Run tests to verify pass**

Run: `E:\AI\VoiceStudio\env\Scripts\python.exe -m pytest E:\AI\VoiceStudio\tests\test_vc_stream.py -v`
Expected: All 4 tests PASS.

---

### Task 4: RVC v2 and DDSP 6.3 / 6.1 Backends (`vc_engine/rvc_backend.py`, `vc_engine/ddsp_backend.py`)

**Files:**
- Create: `E:\AI\VoiceStudio\vc_engine\rvc_backend.py`
- Create: `E:\AI\VoiceStudio\vc_engine\ddsp_backend.py`
- Create: `E:\AI\VoiceStudio\tests\test_backends_rvc_ddsp.py`

**Interfaces:**
- Consumes: `vc_engine.base.VCBackend`, `vc_engine.base.VCParams`, `roles.DDSP`, `roles.DDSP63`, `pretrain/rvc/rmvpe.pt`, `DDSP-SVC-6.1/pretrain/contentvec/pytorch_model.bin`
- Produces:
  - `RVCBackend(VCBackend)` — supports RVC v2 (768-dim) and v1 (256-dim), 32k/40k/48k, `f0=1/0`, `fcpe` & `rmvpe`, optional FAISS `.index` blending, FP16 CUDA.
  - `DDSPBackend(VCBackend)` — constructed with `variant: Literal["vc", "vc63"]`, loads `DDSP-SVC-6.1` or `DDSP-SVC-6.3` in-process (when run inside isolated `vc_worker.py`), exposes `pitch`, `formant_shift`, `infer_step`, `t_start`, `f0_method`.

- [ ] **Step 1: Write failing GPU smoke & latency tests in `E:\AI\VoiceStudio\tests\test_backends_rvc_ddsp.py`**

```python
import time, numpy as np
import roles
from vc_engine.base import VCParams
from vc_engine.rvc_backend import RVCBackend
from vc_engine.ddsp_backend import DDSPBackend

def _test_speech(sr, sec=1.2):
    t = np.linspace(0, sec, int(sr * sec), dtype=np.float32)
    return (0.2 * np.sin(2 * np.pi * 220 * t) + 0.08 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)

def test_rvc_backend_real_inference_and_latency():
    role = next(iter(roles.catalog("rvc").values()))
    b = RVCBackend()
    b.load(role, device="cuda")
    try:
        x = _test_speech(b.sample_rate)
        ret = int(b.sample_rate * 0.16)
        _ = b.convert_chunk(x, b.sample_rate, VCParams(pitch=0, f0_method="fcpe"), ret)  # warmup
        t0 = time.perf_counter()
        y = b.convert_chunk(x, b.sample_rate, VCParams(pitch=2, f0_method="fcpe"), ret)
        ms = (time.perf_counter() - t0) * 1000
        assert y.shape == (ret,) and np.isfinite(y).all() and float(np.abs(y).max()) > 1e-4
        assert ms < 250.0, f"RVC latency too high: {ms:.1f} ms"
    finally:
        b.unload()

def test_ddsp63_backend_real_inference():
    cat = roles.catalog("vc63")
    if not cat:
        cat = roles.catalog("vc")
        variant = "vc"
    else:
        variant = "vc63"
    role = next(iter(cat.values()))
    b = DDSPBackend(variant=variant)
    b.load(role, device="cuda")
    try:
        x = _test_speech(b.sample_rate, sec=1.5)
        ret = int(b.sample_rate * 0.25)
        y = b.convert_chunk(x, b.sample_rate, VCParams(pitch=0, infer_step=10, t_start=role["start"]), ret)
        assert y.shape == (ret,) and np.isfinite(y).all() and float(np.abs(y).max()) > 1e-4
    finally:
        b.unload()
```

- [ ] **Step 2: Run test to verify failure**

Run: `E:\AI\VoiceStudio\env\Scripts\python.exe -m pytest E:\AI\VoiceStudio\tests\test_backends_rvc_ddsp.py -v`
Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `vc_engine/rvc_backend.py` and `vc_engine/ddsp_backend.py`**

- In `rvc_backend.py`:
  - Load ContentVec 768 once from `DDSP-SVC-6.1/pretrain/contentvec` using HuggingFace `HubertModel` (matching RVC v2 layer-12 features without `fairseq`).
  - Implement clean PyTorch RVC `SynthesizerTrnMs768NSFsid` / `SynthesizerTrnMs256NSFsid` + non-f0 variants, matching standard RVC v2 checkpoint keys (`enc_p`, `dec`, `flow`, `emb_g`, `f0` / `version` / `sr` from `ckpt['config']`).
  - Support `torchfcpe` (default) and `rmvpe.pt` F0 extraction, optional FAISS `.index` top-k retrieval (`index_rate`), `protect` unvoiced blend, and `rms_mix_rate` volume envelope matching.
- In `ddsp_backend.py`:
  - Switch `sys.path` + `os.chdir` cleanly to `roles.DDSP63` or `roles.DDSP`, load `load_model_vocoder` + `Units_Encoder` + `F0_Extractor` + `Volume_Extractor`, and implement `convert_chunk` returning the tail `return_length` samples.

- [ ] **Step 4: Run tests to verify pass and measure RTX 4060 latency**

Run: `E:\AI\VoiceStudio\env\Scripts\python.exe -m pytest E:\AI\VoiceStudio\tests\test_backends_rvc_ddsp.py -v -s`
Expected: Both tests PASS; RVC chunk inference <250 ms on RTX 4060.

---

### Task 5: Zero-Shot Seed-VC 22 kHz HiFT Backend (`vc_engine/seedvc_backend.py`)

**Files:**
- Create: `E:\AI\VoiceStudio\vc_engine\seedvc_backend.py`
- Create: `E:\AI\VoiceStudio\tests\test_backend_seedvc.py`

**Interfaces:**
- Consumes: `vc_engine.base.VCBackend`, `vc_engine.base.VCParams`, `pretrain/seedvc/`
- Produces:
  - `SeedVCBackend(VCBackend)` — `sample_rate = 22050`, caches precomputed reference prompt (`mel`, `style` from CAMPPlus, `prompt_condition` from Whisper/XLSR) per resolved reference path; ignores `pitch` (22 kHz fast speech model); honors `diffusion_steps` (`4..12`) and `inference_cfg_rate` (`0..1`).

- [ ] **Step 1: Write failing GPU smoke test in `E:\AI\VoiceStudio\tests\test_backend_seedvc.py`**

```python
import time, numpy as np
import roles
from vc_engine.base import VCParams
from vc_engine.seedvc_backend import SeedVCBackend

def test_seedvc_backend_zero_shot_and_prompt_cache():
    role = next(iter(roles.catalog("seedvc").values()))
    b = SeedVCBackend()
    b.load(role, device="cuda")
    try:
        t = np.linspace(0, 1.5, int(b.sample_rate * 1.5), dtype=np.float32)
        x = (0.2 * np.sin(2 * np.pi * 210 * t)).astype(np.float32)
        ret = int(b.sample_rate * 0.25)
        y1 = b.convert_chunk(x, b.sample_rate, VCParams(diffusion_steps=6, inference_cfg_rate=0.7), ret)
        t0 = time.perf_counter()
        y2 = b.convert_chunk(x, b.sample_rate, VCParams(diffusion_steps=6, inference_cfg_rate=0.7), ret)
        ms = (time.perf_counter() - t0) * 1000
        assert y1.shape == (ret,) and y2.shape == (ret,)
        assert np.isfinite(y2).all() and float(np.abs(y2).max()) > 1e-4
        assert b.cached_ref_path == str(role["reference"])
        print(f"Seed-VC 22kHz chunk latency: {ms:.1f} ms")
    finally:
        b.unload()
```

- [ ] **Step 2: Run test to verify failure**

Run: `E:\AI\VoiceStudio\env\Scripts\python.exe -m pytest E:\AI\VoiceStudio\tests\test_backend_seedvc.py -v`
Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `vc_engine/seedvc_backend.py`**

Integrate the minimal `Plachtaa/seed-vc` 22 kHz real-time DiT + HiFT + CAMPPlus + semantic extractor modules (vendored cleanly under `E:\AI\VoiceStudio\vc_engine\_seedvc\` or `E:\AI\VoiceStudio\SeedVC\` so `env`'s `transformers==4.44.2` works seamlessly with zero dependency conflicts). Precompute and cache the reference audio's mel spectrogram, CAMPPlus speaker embedding, and semantic prompt condition on `load(role)` / role switch.

- [ ] **Step 4: Run test to verify pass**

Run: `E:\AI\VoiceStudio\env\Scripts\python.exe -m pytest E:\AI\VoiceStudio\tests\test_backend_seedvc.py -v -s`
Expected: PASS with finite non-silent 22.05 kHz audio output.

---

### Task 6: Isolated Streaming Worker, Coordinator Lock & Offline Multi-Engine VC (`vc_worker.py`, `coordinator.py`, `engine.py`)

**Files:**
- Create: `E:\AI\VoiceStudio\vc_worker.py`
- Modify: `E:\AI\VoiceStudio\coordinator.py`
- Modify: `E:\AI\VoiceStudio\engine.py`
- Create: `E:\AI\VoiceStudio\tests\test_vc_worker_coordinator.py`

**Interfaces:**
- Consumes: `vc_engine.stream.SOLAStreamEngine`, `vc_engine.*_backend`, `coordinator.GpuLock`, `coordinator.evict_other_residents`, `roles`
- Produces:
  - `vc_worker.py` CLI (`--engine {rvc|seedvc|vc63|vc} [--lock-path ...] [--dry-run]`): holds `GpuLock` for the session, reads JSON commands (`start`, `switch_role`, `set_params`, `set_bypass`, `set_mute`, `set_monitor`, `stop`, `quit`) on stdin, emits `ready` / `state` / `telemetry` / `error` JSON lines on stdout.
  - `coordinator.LiveVcController(coord: StudioCoordinator)`: `start(engine, role, params, audio_cfg)`, `switch_role(role)`, `update_params(params)`, `set_bypass(on)`, `set_mute(on)`, `set_monitor(enabled, dev, gain)`, `stop()`, `alive() -> bool`, `poll_events() -> list[dict]`.
  - `engine.convert(..., vc_engine=...)`: supports offline file & song conversion with `rvc` and `seedvc` in addition to existing `vc` / `vc63`.

- [ ] **Step 1: Write failing tests in `E:\AI\VoiceStudio\tests\test_vc_worker_coordinator.py` (including Review Focus #4)**

```python
import time, pytest
import coordinator

def test_live_vc_worker_holds_gpu_lock_and_blocks_sibling_tasks(tmp_path):
    lock_file = tmp_path / "gpu.lock"
    reg_file = tmp_path / "resident.json"
    coord = coordinator.StudioCoordinator(workers={}, lock_path=lock_file, out_dir=tmp_path, log_path=tmp_path / "last.log", reg_path=reg_file)
    ctrl = coordinator.LiveVcController(coord, dry_run=True)
    ctrl.start(engine="rvc", role={"model": "dummy"}, params={}, audio_cfg={})
    try:
        # Wait until worker reports active
        deadline = time.time() + 10
        while time.time() < deadline:
            events = ctrl.poll_events()
            if any(e.get("state") == "running" for e in events):
                break
            time.sleep(0.1)
        assert ctrl.alive()
        with pytest.raises(coordinator.BusyError):
            with coordinator.GpuLock(lock_file):
                pass
    finally:
        ctrl.stop()
    # After stop, lock must be released
    with coordinator.GpuLock(lock_file):
        pass
```

- [ ] **Step 2: Run test to verify failure**

Run: `E:\AI\VoiceStudio\env\Scripts\python.exe -m pytest E:\AI\VoiceStudio\tests\test_vc_worker_coordinator.py -v`
Expected: FAIL (`AttributeError: module 'coordinator' has no attribute 'LiveVcController'`).

- [ ] **Step 3: Implement `vc_worker.py`, `coordinator.LiveVcController`, and `engine.py` offline RVC/Seed-VC support**

- In `vc_worker.py`: redirect `sys.stdout` to `sys.stderr` after saving `proto_out` (same rock-solid framing pattern as `bert_voice.py`). Acquire `GpuLock(lock_path)` on `start`, release on `stop`/`quit`/process exit (`finally` + OS closes lock automatically on crash). Support `--dry-run` mode (uses synthetic silent loop without opening hardware audio device) for deterministic headless testing.
- In `coordinator.py`: `LiveVcController.start()` first stops any active TTS residents (`coord._stop_all_residents()`), spawns `vc_worker.py` with clean `sys.path`, registers its PID, and reads JSON events on a daemon thread into a thread-safe queue.
- In `engine.py`: extend `convert()` to dispatch `STUDIO_RVC` and `STUDIO_SEEDVC` cleanly (reusing existing MDX vocal separation for songs when using RVC/DDSP).

- [ ] **Step 4: Run tests to verify pass**

Run: `E:\AI\VoiceStudio\env\Scripts\python.exe -m pytest E:\AI\VoiceStudio\tests\test_vc_worker_coordinator.py -v`
Expected: PASS; lock contention raises `BusyError` while live and unlocks cleanly after `stop()`.

---

### Task 7: PySide6 Native Desktop Application (`ui/*.py`, `app.py`)

**Files:**
- Create: `E:\AI\VoiceStudio\ui\__init__.py`
- Create: `E:\AI\VoiceStudio\ui\theme.py`
- Create: `E:\AI\VoiceStudio\ui\widgets.py`
- Create: `E:\AI\VoiceStudio\ui\live_vc_page.py`
- Create: `E:\AI\VoiceStudio\ui\tts_page.py`
- Create: `E:\AI\VoiceStudio\ui\offline_vc_page.py`
- Create: `E:\AI\VoiceStudio\ui\roles_page.py`
- Create: `E:\AI\VoiceStudio\ui\main_window.py`
- Create: `E:\AI\VoiceStudio\app.py`
- Create: `E:\AI\VoiceStudio\tests\test_app_ui.py`

**Interfaces:**
- Consumes: `roles`, `coordinator.StudioCoordinator`, `coordinator.LiveVcController`, `vc_engine.base.list_audio_devices`, `vc_download`
- Produces:
  - `app.py` runnable normally or with `--check` (renders all 4 pages, checks geometry, catalog, presets, hotkey conflict safety, exits 0).
  - `ui.widgets.VUMeterWidget`, `ui.widgets.HotkeyManager` (Win32 `RegisterHotKey` returning `(registered: list[str], conflicts: list[str])`).

- [ ] **Step 1: Write failing tests in `E:\AI\VoiceStudio\tests\test_app_ui.py` (including Review Focus #5)**

```python
import subprocess, sys
from pathlib import Path

def test_hotkey_manager_handles_win32_registration_conflict(monkeypatch):
    from ui.widgets import HotkeyManager
    hm = HotkeyManager(hwnd=0)
    monkeypatch.setattr(hm, "_register_native", lambda hid, mods, vk: False)
    ok, conflicts = hm.register_defaults()
    assert ok == [] and len(conflicts) >= 3

def test_app_check_mode_passes():
    res = subprocess.run(
        [sys.executable, str(Path(r"E:\AI\VoiceStudio\app.py")), "--check"],
        capture_output=True, text=True, timeout=45,
    )
    assert res.returncode == 0, res.stderr + res.stdout
```

- [ ] **Step 2: Run test to verify failure**

Run: `E:\AI\VoiceStudio\env\Scripts\python.exe -m pytest E:\AI\VoiceStudio\tests\test_app_ui.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'ui'`).

- [ ] **Step 3: Implement `ui/*.py` and `app.py`**

- `ui/theme.py`: Clean dark-first QSS theme (`#0f131a` window, `#171d27` cards, `#3b82f6` / `#6366f1` accent, `#22c55e` live green, `#f59e0b` bypass amber, `#ef4444` mute/error red) + crisp light theme toggle.
- `ui/widgets.py`:
  - `VUMeterWidget`: custom `QPainter` smooth peak-hold horizontal dB meter (`-60..0 dB`) with green/amber/red zones at 60fps.
  - `SliderSpinRow`: synchronized slider + `QDoubleSpinBox`/`QSpinBox` with value label.
  - `HotkeyManager(QAbstractNativeEventFilter)`: registers `Alt+S` (Start/Stop), `Alt+B` (Bypass), `Alt+M` (Mute), `Alt+1..4` (Quick voice slots) via `ctypes.windll.user32.RegisterHotKey`; reports any conflicting hotkeys non-fatally in status bar.
- `ui/live_vc_page.py`:
  - 4-engine segmented switcher (`RVC v2` | `Seed-VC 零样本` | `DDSP 6.3` | `DDSP 6.1`), role combo + 4 pinned quick-slot buttons (`Alt+1..4` with right-click/pin action).
  - Dual `VUMeterWidget` (Input / Output) + latency pill (`xx ms / block xxx ms`) + large **开始变声 / 停止**, **原声直通**, **静音** buttons.
  - Audio Routing card: Mic selector (auto-excluding `CABLE Output`), Primary Output selector (auto-preferring `CABLE Input`), Refresh Devices button, `本地耳返监听` checkbox + headphone dropdown + gain slider.
  - Engine-aware Tuning card (dynamically shows only relevant parameters for active engine; hides pitch for Seed-VC 22 kHz) + Reset button + automatic `roles.save_vc_preset`.
- `ui/tts_page.py`: Full PySide6 port of `角色配音` (`GPT-SoVITS v5` with `GSV5_DEFAULTS`, `GPT-SoVITS v2`, and `BertVITS2pp v1.1` when `roles.bert_available()`), using `StudioCoordinator`, `Ctrl+Enter`, autoplay, WAV preview (`winsound`), and VRAM release button.
- `ui/offline_vc_page.py`: Full PySide6 port of `翻唱与离线变声` supporting `DDSP 6.3`, `DDSP 6.1`, `RVC v2`, and `Seed-VC (纯人声)` with progress bar and preview.
- `ui/roles_page.py`: Tabbed voice library (`RVC v2` / `Seed-VC` / `DDSP 6.3` / `DDSP 6.1` / `GPT-SoVITS v5` / `GPT-SoVITS v2` / optional `BertVITS2pp`) with Import dialog, Delete, Reference Audio Preview, and **基础模型与镜像源** panel (`HF_ENDPOINT` editor + status + one-click download via `vc_download.py`).
- `ui/main_window.py` + `app.py`: Left sidebar navigation + bottom buttons (`网页工作台 7865`, `深/浅主题`), top status bar (engine, GPU VRAM, latency), `QSystemTrayIcon` (minimize to tray on close, dynamic colored icon for idle/live/bypass/mute, full menu), `QLocalServer` single-instance restore, and `--check` verification flag.

- [ ] **Step 4: Run UI tests and `app.py --check`**

Run: `E:\AI\VoiceStudio\env\Scripts\python.exe -m pytest E:\AI\VoiceStudio\tests\test_app_ui.py -v`
Expected: All tests PASS, `app.py --check` exits 0.

---

### Task 8: Native `VoiceStudio.exe` Launcher, Icon, Desktop Shortcut & Full Verification

**Files:**
- Create: `E:\AI\VoiceStudio\launcher\VoiceStudio.cs`
- Create: `E:\AI\VoiceStudio\launcher\voicestudio.ico`
- Create: `E:\AI\VoiceStudio\VoiceStudio.exe`
- Modify: `E:\AI\VoiceStudio\启动语音工作台.cmd` (point to `VoiceStudio.exe`, keeping `studio.py` intact as legacy script)
- Create: Desktop shortcut `%USERPROFILE%\Desktop\声线工作台.lnk`

**Interfaces:**
- Consumes: `E:\AI\VoiceStudio\env\Scripts\pythonw.exe`, `E:\AI\VoiceStudio\app.py`
- Produces: `E:\AI\VoiceStudio\VoiceStudio.exe` (WinExe, no console window, forwards CLI args e.g. `--check`)

- [ ] **Step 1: Generate custom multi-resolution `voicestudio.ico` and write `launcher\VoiceStudio.cs`**

Generate a crisp vector-rendered microphone/waveform `.ico` (16/32/48/256 px) using Python (`PySide6` `QImage`/`QPainter`) and write a minimal C# launcher that resolves its own directory (`AppContext.BaseDirectory`), sets `PYTHONUTF8=1`, and starts `env\Scripts\pythonw.exe app.py` with `UseShellExecute=false`.

- [ ] **Step 2: Compile `VoiceStudio.exe` with built-in Windows `csc.exe` and create Desktop shortcut**

Run:
```powershell
& "C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe" /nologo /target:winexe /optimize+ /win32icon:"E:\AI\VoiceStudio\launcher\voicestudio.ico" /out:"E:\AI\VoiceStudio\VoiceStudio.exe" "E:\AI\VoiceStudio\launcher\VoiceStudio.cs"
```
Create `%USERPROFILE%\Desktop\声线工作台.lnk` via `WScript.Shell` COM pointing to `E:\AI\VoiceStudio\VoiceStudio.exe` with icon `E:\AI\VoiceStudio\launcher\voicestudio.ico`.

- [ ] **Step 3: Run full end-to-end verification suite**

Run:
```powershell
E:\AI\VoiceStudio\env\Scripts\python.exe -m pytest E:\AI\VoiceStudio\tests -v
& "E:\AI\VoiceStudio\VoiceStudio.exe" --check
```
Expected: All unit, backend GPU inference, coordinator lock, and UI tests PASS; `VoiceStudio.exe --check` exits 0; Desktop shortcut exists and targets `E:\AI\VoiceStudio\VoiceStudio.exe`.
