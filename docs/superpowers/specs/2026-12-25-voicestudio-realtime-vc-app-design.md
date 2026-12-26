# VoiceStudio Real-Time Multi-Engine Voice Changer Desktop App Design

Date: 2026-12-25
Workspace: `E:\AI\VoiceStudio`

## 1. Intent & Why

Upgrade the existing `E:\AI\VoiceStudio` desktop utility (`studio.py`) into a dedicated, daily-driver Windows real-time voice changer application centered on low-latency live voice conversion with unified multi-engine support—**RVC v2**, **Zero-Shot Seed-VC (22 kHz fast speech)**, and the existing **DDSP-SVC 6.3 & 6.1**—while keeping existing **角色配音** (`GPT-SoVITS v5`, `GPT-SoVITS v2`, and `BertVITS2pp v1.1` when present) and **AI 翻唱与离线变声** accessible from the sidebar.

Today, live voice changing in `VoiceStudio` only spawns DDSP-SVC's external FreeSimpleGUI window (`gui_reflow.py`), lacks device/preset persistence, has no audio level meters, no local monitor/bypass/hotkeys, no system tray residency, and cannot load mainstream community RVC v2 models or zero-shot reference voices.

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- **Native Desktop App (`PySide6` / Qt6)**: Modern dark-first desktop application (`app.py`) with optional light mode, high-DPI support, 60fps real-time VU meters, live inference latency readout (ms), system tray residency (`QSystemTrayIcon`), and global Windows hotkeys (`RegisterHotKey`).
- **Unified Real-Time Streaming Kernel (`vc_engine/` running in a dedicated `vc_worker.py` subprocess)**:
  - A single low-latency `sounddevice` + SOLA crossfade streaming pipeline driving all live VC backends without external popup windows:
    1. **RVC v2**: Ultra-low-latency (~80–150 ms on RTX 4060) community `.pth` + optional `.index` models (reusing existing local ContentVec 768 + `torchfcpe` / `rmvpe.pt`).
    2. **Seed-VC (Zero-Shot, 22 kHz HiFT fast speech)**: Instant speech voice conversion from any 3–25s clean reference WAV/FLAC clip (automatically surfacing existing reference clips from `roles/gsv5/`, `roles/bert/`, `roles/tts/`, and `roles/seedvc/`).
    3. **DDSP-SVC 6.3 (`vc63`) & DDSP-SVC 6.1 (`vc`)**: Direct integration of both already-installed DDSP-SVC engines and their existing models (`猫姬 · 经典版翻唱 6.3`, `朽木冬子`, etc.) with clean process-level module isolation so `6.1` and `6.3` never collide.
- **Audio Routing & Live Controls**:
  - Select physical microphone input (auto-excluding `CABLE Output` feedback loops) and primary output (auto-preferring `CABLE Input` for QQ/Discord/games).
  - Optional simultaneous **Local Monitor (耳返)** stream to headphones with independent toggle and gain slider.
  - Instant **Start/Stop**, **Bypass (原声直通)**, **Mute (静音)**, and **Alt+1..4** quick voice slot switching via global hotkeys.
  - Per-role saved tuning presets (`roles/vc_presets.json`).
- **Cross-Process GPU VRAM Coordination (`coordinator.py`)**: Reuse and extend the existing `coordinator.py` (`GpuLock` via `logs/gpu.lock` + `logs/resident.json` PID eviction) so Live VC (`vc_worker.py`), TTS resident workers (`gsv5_voice.py`, `bert_voice.py`), offline conversions, and the sibling `web_studio.py` (`127.0.0.1:7865`) safely share the 8 GB RTX 4060 without OOM.
- **Preserve Existing Features**:
  - **角色配音**: Full parity for `GPT-SoVITS v5` (resident `gsv5_voice.py` + `GSV5_DEFAULTS`), `GPT-SoVITS v2`, and `BertVITS2pp v1.1` (shown when `BertVITS2pp` runtime is installed, gracefully hidden/disabled if removed).
  - **AI 翻唱与离线变声**: MDX vocal separation + offline file conversion supporting **DDSP 6.3**, **DDSP 6.1**, **RVC v2** (all supporting singing + pitch shift), and **Seed-VC** (speech conversion).
  - Keep a sidebar/header shortcut to open the existing `web_studio.py` (`127.0.0.1:7865`) when desired.
- **Out-of-the-Box First Launch**: Pre-download `pretrain/rvc/rmvpe.pt`, Seed-VC 22 kHz HiFT base weights, and 1 verified starter RVC v2 voice model during setup (with HuggingFace mirror fallback `HF_ENDPOINT=https://hf-mirror.com`), plus an in-app dependency/mirror manager in `音色库管理`.
- **Local App Packaging (Personal Use)**: Native `VoiceStudio.exe` launcher (thin C# launcher compiled via Windows `csc.exe` pointing to `env\Scripts\pythonw.exe app.py`, with custom icon, single-instance restore from tray, and Windows Desktop shortcut).

### Non-Goals
- Redistributable multi-PC installer bundling Python/PyTorch/CUDA.
- Seed-VC 44 kHz BigVGAN F0 singing model (excluded by user choice to keep Seed-VC lightweight and fast for live speech; singing conversion uses DDSP 6.3 / 6.1 / RVC v2).
- In-app model training for RVC, DDSP, or Seed-VC.
- VST2/VST3 DAW plugin hosting, macOS/Linux support.

### Anti-Goals
- Breaking existing packages in `E:\AI\VoiceStudio\env` (`Python 3.10.22`, `torch==2.6.0+cu124`, `numpy==1.26.4`, `transformers==4.44.2`) or breaking existing `GPT-SoVITS v5/v2`, `DDSP-SVC 6.3/6.1`, `coordinator.py`, or `web_studio.py`.
- Running two heavy GPU models concurrently on 8 GB VRAM.
- Freezing the Qt UI thread during model loading, audio callbacks, or offline conversion.

## 3. Environment & Hardware Constraints

- **Hardware**: Windows 10/11, NVIDIA GeForce RTX 4060 Laptop GPU (8188 MiB VRAM), `VB-CABLE` installed and detected, `38.8 GB` free on `E:`.
- **Existing Venv**: `E:\AI\VoiceStudio\env` (`Python 3.10.22`, `torch==2.6.0+cu124`, `torchaudio`, `sounddevice`, `soundfile`, `librosa`, `scipy`, `einops`, `torchfcpe`, `torchcrepe`, `onnxruntime`, `transformers==4.44.2`, `numpy==1.26.4`, `psutil`, `aiohttp`). New packages (`PySide6`, `faiss-cpu`, `munch`, `huggingface_hub`, etc.) installed via `uv pip install --python E:\AI\VoiceStudio\env\Scripts\python.exe` with strict version constraints preventing upgrades to `torch`, `numpy`, or `transformers`.
- **Existing Local Assets**:
  - `DDSP-SVC-6.1/pretrain/contentvec/pytorch_model.bin` (378 MB HuggingFace ContentVec 768 — reused by RVC v2 without `fairseq`).
  - `DDSP-SVC-6.3/` and `DDSP-SVC-6.1/` (separate directories with colliding top-level package names `ddsp`, `reflow`, `nsf_hifigan`).
  - `GPT-SoVITS-V5/` + `gsv5_voice.py`, `GPT-SoVITS-20240821v2/`, `downloads/mdx.onnx`.
  - `BertVITS2pp/` (optional; detected dynamically via `roles.BASE.is_file()`).
- **Pretrained Downloads (Build-Time + In-App Mirror Support)**:
  - `E:\AI\VoiceStudio\pretrain\rvc\rmvpe.pt` (~181 MB from `lj1995/VoiceConversionWebUI`).
  - `E:\AI\VoiceStudio\pretrain\seedvc\` (~1.2–1.5 GB for `Plachta/Seed-VC` 22 kHz HiFT real-time speech checkpoint + CAMPPlus + Whisper-small/XLSR semantic encoder).
  - Starter RVC v2 voice model downloaded & validated into `E:\AI\VoiceStudio\roles\rvc\` (via HF mirror fallback if direct GitHub/HF times out).
- **Offline Operation**: Once cached, all engines run offline (`HF_HUB_OFFLINE=1` when local files exist; user can toggle online download with configurable `HF_ENDPOINT`, defaulting to `https://hf-mirror.com` fallback on timeout).

## 4. Approaches Considered

| Approach | Summary | Trade-offs | Decision |
| :--- | :--- | :--- | :--- |
| **A. PySide6 (Qt6) Native App + Dedicated Streaming Worker (`vc_worker.py`)** | Pure-Python Qt6 desktop client with 60fps VU meters, system tray, Win32 global hotkeys, and an isolated streaming audio+GPU worker coordinated by `coordinator.py`. | Requires installing `PySide6`; lowest audio jitter, clean isolation between DDSP 6.1 / 6.3 / RVC / Seed-VC, safe VRAM coexistence with `web_studio.py`. | **Selected** |
| **B. FastAPI + PyWebView Shell** | HTML/CSS/JS frontend wrapped in Edge WebView2 over HTTP/WebSocket. | High visual polish, but extra IPC bridge for 60fps VU telemetry, tray, and hotkeys. | Rejected |
| **C. Incremental Tkinter Upgrade** | Keep `studio.py` and add live VC panel on Tkinter. | Minimal churn, but poor real-time meter rendering, tray UX, and modern audio console ergonomics. | Rejected |

## 5. System Architecture

### 5.1 Module Layout (`E:\AI\VoiceStudio\`)

```text
E:\AI\VoiceStudio\
├── app.py                     # PySide6 app entry, single-instance guard (QLocalServer), tray & hotkeys
├── VoiceStudio.exe            # Thin C# native launcher -> env\Scripts\pythonw.exe app.py
├── launcher\VoiceStudio.cs    # Source for VoiceStudio.exe (compiled via Windows csc.exe)
├── roles.py                   # Extended role catalog & presets (rvc, seedvc, vc63, vc, gsv5, bert, tts)
├── coordinator.py             # Existing cross-process GpuLock + resident PID eviction (reused & extended)
├── vc_worker.py               # Dedicated real-time streaming worker subprocess (sounddevice + GPU backend)
├── vc_download.py             # Pretrained & starter model checker/downloader with HF_ENDPOINT mirror support
├── web_studio.py              # Existing aiohttp Web UI (preserved & coexists safely via coordinator.py)
├── gsv5_voice.py / bert_voice.py / engine.py / studio.py  # Existing scripts preserved
├── pretrain\
│   ├── rvc\rmvpe.pt
│   └── seedvc\                # Seed-VC 22 kHz HiFT real-time weights
├── vc_engine\
│   ├── __init__.py
│   ├── base.py                # VCBackend protocol & shared Param/Metric dataclasses
│   ├── stream.py              # Unified sounddevice I/O, SOLA crossfade, noise gate, monitor, VU metering
│   ├── rvc_backend.py         # Pure-PyTorch RVC v2 inference (ContentVec 768 + FCPE/RMVPE + FAISS)
│   ├── seedvc_backend.py      # Zero-shot Seed-VC 22 kHz HiFT streaming inference with cached reference
│   └── ddsp_backend.py        # Unified adapter for DDSP-SVC 6.3 & 6.1 (isolated per worker process)
└── ui\
    ├── __init__.py
    ├── theme.py               # Dark/Light QSS themes & typography
    ├── widgets.py             # VUMeterWidget (60fps), RoleCard, SliderSpinRow, Win32 HotkeyFilter
    ├── main_window.py         # Sidebar shell, top telemetry bar, QSystemTrayIcon, global hotkeys
    ├── live_vc_page.py        # Landing page: 4-engine live VC console, routing, presets, quick slots
    ├── tts_page.py            # Ported 角色配音 (GPT-SoVITS v5, BertVITS2pp if present, GPT-SoVITS v2)
    ├── offline_vc_page.py     # Ported AI 翻唱与离线变声 (MDX + DDSP 6.3/6.1, RVC v2, Seed-VC)
    └── roles_page.py          # Unified voice library import/delete/preview + pretrained/mirror downloader
```

### 5.2 Dedicated Real-Time Worker & Cross-Process GPU Ownership *(Builder Architectural Call)*

- **Process Boundary (`vc_worker.py`)**: Both `sounddevice` audio capture/playback and neural VC inference run together inside a single dedicated `vc_worker.py` subprocess spawned for the active engine (`rvc` / `seedvc` / `vc63` / `vc`).
  - **Zero audio IPC overhead**: Audio stays inside `vc_worker.py` (direct `sounddevice` callback -> GPU -> `sounddevice` output).
  - **Control & Telemetry over JSON-lines stdio**: `app.py` sends live control updates (`set_params`, `switch_role`, `set_bypass`, `set_mute`, `set_monitor`, `stop`) over stdin and reads lightweight 30–60 Hz telemetry packets (`input_db`, `output_db`, `infer_ms`, `block_ms`, `xruns`, `state`) from stdout on a background reader thread.
  - **Clean Isolation**: Switching between `DDSP-SVC 6.3` and `DDSP-SVC 6.1` restarts `vc_worker.py` with only the target engine's directory on `sys.path`—permanently eliminating `ddsp`/`reflow`/`nsf_hifigan` module collisions.
  - **Coexistence with `coordinator.py` & `web_studio.py`**:
    - While live VC is actively streaming, `vc_worker.py` holds `coordinator.GpuLock` (`logs/gpu.lock`) so `web_studio.py` or TTS jobs receive a clean `BusyError` instead of colliding in VRAM.
    - Before starting `vc_worker.py`, `app.py` calls `coordinator.evict_other_residents()` (stopping idle `gsv5_voice.py` / `bert_voice.py` workers to free all 8 GB VRAM).
    - When live VC is stopped (or `app.py` closes), `vc_worker.py` exits immediately and releases `gpu.lock` + all GPU VRAM.

### 5.3 Unified Real-Time Audio Pipeline (`vc_engine/stream.py`)

- **Audio Capture & Playback**:
  - Primary `sounddevice.Stream` (mono input + stereo output) matched to the active engine's native sample rate (with fast tensor resampling if the selected Windows audio device only accepts 44.1/48 kHz).
  - Optional **Local Monitor (耳返)**: secondary output-only `sounddevice.OutputStream` on the chosen headphone device fed by a non-blocking ring buffer with independent gain (`0–100%`), so monitor jitter never stalls primary `CABLE Input` output.
- **Frame Processing & SOLA**:
  - Rolling input buffer (`block_frame + extra_frame + crossfade_frame + sola_search_frame`).
  - **RMS Noise Gate**: blocks below `threshold_db` (`-60..0 dB`) skip neural inference and fade cleanly to silence.
  - **Bypass (`原声直通`)** and **Mute (`静音`)**: instant toggle without unloading the model from VRAM.
  - **SOLA Crossfade**: 10 ms normalized cross-correlation alignment + squared-sine window across all backends.
- **Warm Role Switching**: Switching roles within the same active engine (`switch_role` command) reloads only the role checkpoint/reference inside `vc_worker.py` without tearing down audio streams.

### 5.4 Live Voice Conversion Backends (`vc_engine/`)

1. **`rvc_backend.py` (RVC v2 — Default Ultra-Low-Latency Engine)**
   - **Model Format**: Community RVC v2 `.pth` checkpoints (32k / 40k / 48k, `f0=1` or `f0=0`, auto-detected from checkpoint header) + optional `.index` (`faiss-cpu`).
   - **Feature Extractor**: Reuses `DDSP-SVC-6.1/pretrain/contentvec/pytorch_model.bin` via HuggingFace `HubertModel` (768-dim layer 12, no `fairseq`).
   - **F0 Extractor**: Default `fcpe` (`torchfcpe`, ~5–10 ms), optional `rmvpe` (`pretrain/rvc/rmvpe.pt`).
   - **Generator**: Self-contained PyTorch RVC v2 `SynthesizerTrnMs768NSFsid` (plus v1 256-dim fallback) in FP16 on CUDA.
   - **Controls**: `pitch` (`-24..+24`), `index_rate` (`0..1`), `rms_mix_rate` (`0..1`), `protect` (`0..0.5`), `f0_method` (`fcpe` / `rmvpe`).
   - **Defaults**: `block_time=0.12s`, `crossfade=0.04s`, `extra_time=1.0s`, targeting ~80–150 ms end-to-end inference on RTX 4060.

2. **`seedvc_backend.py` (Zero-Shot Seed-VC — 22 kHz HiFT Fast Speech Only)**
   - **Model Format**: Any clean 3–25s WAV/FLAC reference clip. Automatically surfaces existing WAV references from `roles/gsv5/`, `roles/bert/`, `roles/tts/`, and `roles/seedvc/`.
   - **Architecture**: `Plachta/Seed-VC` 22 kHz real-time DiT + HiFT vocoder + CAMPPlus speaker encoder + Whisper-small/XLSR semantic encoder. Reference mel & speaker embedding are precomputed once per role switch. No 44 kHz BigVGAN singing checkpoint is loaded.
   - **Controls**: `diffusion_steps` (`4..12`, default `6`), `inference_cfg_rate` (`0.0..1.0`, default `0.7`). (No manual semitone pitch shift on the 22 kHz speech model; UI cleanly hides pitch slider for Seed-VC.)
   - **Defaults**: `block_time=0.25s`, `crossfade=0.06s`, `extra_time=1.5s`.

3. **`ddsp_backend.py` (DDSP-SVC 6.3 & DDSP-SVC 6.1)**
   - **Model Format**: Existing `roles/vc63/`, `roles/vc/`, and `AI朽木冬子/DDSP 6.1/` checkpoints (`.pt` + `config.yaml`).
   - **Implementation**: Adapts either `DDSP-SVC-6.3` or `DDSP-SVC-6.1` inside the isolated `vc_worker.py` process (completely replacing `gui_reflow.py` popups).
   - **Controls**: `pitch` (`-24..+24`), `formant_shift` (`-2.0..+2.0`), `infer_step` (`5..20`, default `10`), `t_start` (`0.0..1.0`, default from `role['start']`), `f0_method` (`fcpe` / `rmvpe`).

### 5.5 Role Library, Presets & Persistence (`roles.py`)

- Extend `roles.FILES` & `roles.catalog(kind)` cleanly while preserving `gsv5`, `bert`, `tts`, `vc`, `vc63`:
  - `'rvc'`: `('model.pth', 'added.index')` where `added.index` is optional. Validates PyTorch header keys (`weight`, `config`) and records `sr`, `version`, `f0`.
  - `'seedvc'`: `('reference.wav',)` (3–30s WAV/FLAC). `catalog('seedvc')` auto-includes existing references from `roles/gsv5/`, `roles/bert/`, and `roles/tts/` (prefixed `参考 · `) without duplicating files.
- Persist app state atomically under `E:\AI\VoiceStudio\roles\`:
  - `vc_config.json`: active live engine (`rvc`/`seedvc`/`vc63`/`vc`), input/output/monitor devices & gain, `hf_endpoint` mirror, theme (`dark`/`light`), minimize-to-tray flag, 4 pinned quick-slot bindings (`Alt+1..4`).
  - `vc_presets.json`: per `(engine, role_name)` saved tuning parameters.

### 5.6 Desktop UI & UX (`ui/`)

- **Window & Navigation**:
  - Left sidebar: `实时变声` (default landing), `角色配音`, `翻唱与离线变声`, `音色库管理`, plus bottom quick actions (`打开网页工作台 7865`, `切换深浅主题`).
  - Top telemetry bar: Active engine pill, GPU VRAM usage, live latency badge (`xx ms`).
  - **System Tray (`QSystemTrayIcon`)**: Minimize to tray on close (configurable); tray menu offers 显示主窗口 / 开始或停止变声 / 原声直通 / 静音 / 退出程序; tray icon color reflects state (idle / live / bypass / muted).
  - **Global Hotkeys (Win32 `RegisterHotKey`)**: `Alt+S` (Start/Stop), `Alt+B` (Bypass), `Alt+M` (Mute), `Alt+1..4` (Quick voice slots).
- **Live VC Page (`live_vc_page.py`)**:
  - Engine selector (`RVC v2` | `Seed-VC 零样本` | `DDSP 6.3` | `DDSP 6.1`) + Role dropdown + 4 pinned quick-slot cards.
  - Dual 60fps horizontal VU meters (Input Mic / Converted Output), real-time latency readout, prominent **开始变声 / 停止**, **原声直通**, **静音**.
  - Audio Routing Card: Input Mic (auto-excluding `CABLE Output`), Primary Output (highlighting `CABLE Input`), refresh devices button, `本地耳返监听` toggle + headphone dropdown + volume slider.
  - Engine-aware Tuning Card with **重置默认** and automatic per-role save.
- **Secondary Sidebar Pages**:
  - `tts_page.py`: Parity with existing `studio.py` / `web_studio.py` (`GPT-SoVITS v5` resident worker + `GSV5_DEFAULTS`, `GPT-SoVITS v2`, and `BertVITS2pp v1.1` when installed).
  - `offline_vc_page.py`: MDX vocal separation + offline file conversion supporting **DDSP 6.3**, **DDSP 6.1**, **RVC v2**, and **Seed-VC (speech)**.
  - `roles_page.py`: Unified card list across all engines (import / delete / preview reference audio) + **基础模型与镜像源管理** panel (`ContentVec`, `rmvpe.pt`, `Seed-VC 22kHz`, configurable `HF_ENDPOINT` mirror, one-click check/download).

### 5.7 Native Launcher & Desktop Shortcut

- `launcher\VoiceStudio.cs`: ~25-line C# launcher compiled with built-in Windows `csc.exe` into `E:\AI\VoiceStudio\VoiceStudio.exe` (custom icon, no console window, sets working dir to `E:\AI\VoiceStudio`, launches `env\Scripts\pythonw.exe app.py`).
- Single-instance enforcement in `app.py` via `QLocalServer` so re-launching `VoiceStudio.exe` restores the existing window from system tray.
- Create Desktop shortcut (`声线工作台.lnk`) pointing to `E:\AI\VoiceStudio\VoiceStudio.exe`.

## 6. Verification Plan

- Automated UI & integration check (`env\Scripts\python.exe app.py --check`): boots Qt app, renders all 4 pages, checks DPI/geometry, verifies role catalog across all kinds (`rvc`, `seedvc`, `vc63`, `vc`, `gsv5`, `tts`, plus optional `bert`), verifies preset persistence, and exits cleanly.
- Real inference smoke & latency checks on RTX 4060 (1-second real speech clip -> finite non-empty output + measured inference ms):
  - `rvc_backend.py` verified against the downloaded starter RVC v2 checkpoint.
  - `seedvc_backend.py` verified against an existing reference WAV from `roles/`.
  - `ddsp_backend.py` verified against existing `DDSP 6.3` (`猫姬 · 经典版翻唱 6.3`) and `DDSP 6.1` (`朽木冬子`) models.
- Cross-process GPU handoff check: verify `vc_worker.py` acquires/releases `coordinator.GpuLock`, evicts idle TTS workers on start, and prevents concurrent VRAM collision with `web_studio.py`.

## 7. Open Decisions Left to Builder

- Exact Seed-VC repository revision & whether `seedvc_backend.py` runs directly inside `vc_worker.py` under `env`'s `transformers==4.44.2` or needs a lightweight shim.
- Exact Windows audio host API preference (WASAPI vs MME) for dual-stream stability with `VB-CABLE` on this machine.
- Exact QSS color tokens, spacing, and SVG icons within the dark-first modern audio console aesthetic.
