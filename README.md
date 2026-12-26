# VoiceStudio · 声线工作台

基于 **PySide6** 打造的 Windows 桌面端低延迟实时变声与语音工作台，集成 **RVC v2 / Seed-VC 零样本 / DDSP-SVC 6.3 / DDSP-SVC 6.1** 四大实时变声引擎，采用工业战术终端（PRTS 风格）深浅双主题界面。

---

## 核心特性

- **四引擎统一实时流（SOLA 重叠相加）**
  - **RVC v2 / v1**：独立内置推理后端（免 `fairseq`），支持 FAISS 特征检索（`.index`）、`fcpe` / `rmvpe` 音高提取与 `rms_mix_rate` 能量融合。
  - **Seed-VC 零样本**：仅需一段 3~30 秒目标人声 `.wav / .flac` 参考音频即可实时克隆音色。
  - **DDSP-SVC 6.3 / 6.1**：支持 RectifiedFlow 扩散推理、共振峰偏移与实时步数微调。
- **低延迟与防断音优化**
  - 启动与热切角色前自动执行 **CUDA & F0 提取器预热**，消除首次开口卡顿。
  - **20ms 短窗峰值触发 + 400ms 释放保持**的 RMS 噪声门，避免吞字头、切尾音。
  - 独立非阻塞 **耳返监听环形缓冲（含抗抖动预缓冲）**，支持主输出推流至 `VB-CABLE` 同时本地耳机实时监听。
- **PRTS 工业战术风桌面界面**
  - 深色（PRTS 夜间终端）与浅色（冷灰档案白）双主题一键切换。
  - 自定义 28 段式 LED 战术电平表、斜纹警戒条、可折叠高级流控参数区、防滚轮误切下拉框。
  - 支持系统托盘最小化、单实例唤起、Win32 任务栏图标绑定及全局快捷键（`Alt+S / B / M / 1..4`）。
- **扩展工作流**
  - 内置角色音色库管理、离线音频变声以及可选的本地 TTS 配音与网页工作台入口。

---

## 实时变声引擎对照

| 引擎 | 模型格式 | 特点 | 典型 160ms 块推理耗时 (RTX 4060) |
| :--- | :--- | :--- | :--- |
| **RVC v2** | `.pth` (+ 可选 `.index`) | 低延迟、表现力强、社区角色最丰富 | ~48 – 115 ms |
| **Seed-VC** | 3–30s `.wav / .flac` | 零样本免训练、拿到参考音频即用 | ~150 – 250 ms |
| **DDSP 6.3** | `.pt` + `config.yaml` | 唱腔与自然度均衡、支持共振峰调节 | ~120 ms |
| **DDSP 6.1** | `.pt` + `config.yaml` | 经典轻量版 DDSP-SVC | ~90 ms |

---

## 快速开始

### 1. 环境准备

- Windows 10 / 11 (64-bit)
- Python 3.10（推荐搭配 NVIDIA 独立显卡与 CUDA 12.x）

```powershell
git clone https://github.com/xuyongxing433-wq/VoiceStudio.git
cd VoiceStudio

python -m venv env
.\env\Scripts\Activate.ps1

# 1. 安装带 CUDA 的 PyTorch（按本机 CUDA 版本选择）
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124

# 2. 安装项目依赖
pip install -r requirements.txt
```

### 2. 准备底座权重

由于模型体积较大，仓库不包含二进制权重文件，请按需下载并放置到对应目录：

- **RVC v2**：
  - `pretrain/rvc/rmvpe.pt`（RMVPE 音高模型，可选，默认 `fcpe` 开箱即用）
  - `DDSP-SVC-6.1/pretrain/contentvec/`（HuggingFace 格式 ContentVec 768 权重）
- **Seed-VC**：
  - 放入 `pretrain/seedvc/`（可通过内置 `vc_download.py` 或 HuggingFace 下载 DiT / HiFT / CampPlus / Wav2Vec2 权重）
- **DDSP-SVC 6.3 / 6.1**：
  - 将上游仓库与对应 `nsf_hifigan` / `contentvec` 预训练权重分别放入 `DDSP-SVC-6.3/` 与 `DDSP-SVC-6.1/`

### 3. 启动程序

```powershell
python app.py
```

运行无界面自动化自检：

```powershell
python app.py --check
```

### 4. 编译 Windows 启动器（可选）

使用 Windows 自带 .NET Framework `csc.exe` 即可编译绿色便携启动器 `VoiceStudio.exe`（支持自动修正移动目录后的 `env/pyvenv.cfg`）：

```powershell
C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe /nologo /target:winexe /optimize+ `
  /win32icon:launcher\voicestudio.ico /reference:System.Windows.Forms.dll `
  /out:VoiceStudio.exe launcher\VoiceStudio.cs
```

---

## 虚拟声卡与语音软件接入

如需将变声输出给 QQ / 微信 / Discord / 游戏 / OBS：

1. 安装 [VB-CABLE Virtual Audio Device](https://vb-audio.com/Cable/)。
2. 在 VoiceStudio 实时变声页中：
   - **输入麦克风**：选择你的实体麦克风
   - **主输出设备**：选择 `CABLE Input (VB-Audio Virtual Cable)`
   - **本地耳返监听**：按需勾选并选择你的耳机
3. 在语音软件或游戏中，将麦克风输入设备设为 **`CABLE Output (VB-Audio Virtual Cable)`**。

---

## 全局快捷键

| 快捷键 | 功能 |
| :--- | :--- |
| `Alt + S` | 开始 / 停止实时变声 |
| `Alt + B` | 切换原声直通（Bypass） |
| `Alt + M` | 一键静音（Mute） |
| `Alt + 1 ~ 4` | 快速切换 4 个固定音色槽位 |

---

## 项目结构

```text
VoiceStudio/
├── app.py                  # PySide6 桌面端入口（单实例锁、--check、Win32 任务栏图标绑定）
├── vc_worker.py            # 独立实时变声子进程（JSONL 协议 + GPU 锁 + 预热）
├── coordinator.py          # 进程调度与显存/会话协调器
├── roles.py                # 角色音色库管理与校验
├── vc_download.py          # 底座权重下载辅助工具
├── vc_engine/              # 统一实时变声核心
│   ├── base.py             # VCParams / TelemetrySnapshot / WASAPI 设备发现
│   ├── stream.py           # SOLAStreamEngine / MonitorRingBuffer / 噪声门
│   ├── rvc_backend.py      # 免 fairseq 的 RVC v2/v1 推理后端
│   ├── seedvc_backend.py   # Seed-VC 零样本流式后端
│   └── ddsp_backend.py     # DDSP-SVC 6.3 / 6.1 后端
├── ui/                     # PySide6 界面层
│   ├── theme.py            # PRTS 深浅双主题 QSS 与矢量托盘图标
│   ├── widgets.py          # 分段式 LED 电平表、警戒条、防滚轮下拉框、全局热键
│   ├── main_window.py      # 主窗口、导航栏、遥测栏与系统托盘
│   ├── live_vc_page.py     # 实时变声控制台
│   ├── offline_vc_page.py  # 离线音频变声页
│   ├── tts_page.py         # 角色配音页
│   └── roles_page.py       # 音色库管理页
├── launcher/               # Windows 原生启动器源码与图标资源
└── tests/                  # Pytest 自动化测试套件
```

---

## 运行测试

```powershell
pytest -q
```

---

## 致谢与声明

- 感谢 [RVC-Project](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI)、[Seed-VC](https://github.com/Plachtaa/seed-vc)、[DDSP-SVC](https://github.com/yxlllc/DDSP-SVC) 及 [torchfcpe](https://github.com/CNChTu/FCPE) 等开源项目。
- 本项目仅供学习、研究与合法娱乐使用，请严格遵守相关法律法规，切勿用于未经授权的声音冒充或侵权用途。

## License

本项目基于 [MIT License](LICENSE) 开源。
