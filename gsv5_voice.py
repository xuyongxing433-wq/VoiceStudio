"""Isolated GPT-SoVITS v5 (v5dev) resident JSONL inference worker."""
import importlib.util
import json
import os
import sys
import tempfile
import traceback
from pathlib import Path

from roles import GSV5_WORK, GSV5_ROOT, GSV5_DEPS

VALID_LANGS = {"all_zh", "all_ja", "en", "zh", "ja", "auto", "yue", "ko", "all_yue", "all_ko", "auto_yue"}


def _bootstrap_env():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("PYTHONUTF8", "1")
    for p in (GSV5_ROOT / "GPT_SoVITS", GSV5_ROOT, GSV5_DEPS):
        s = str(p)
        if s not in sys.path:
            sys.path.insert(0, s)
    os.environ["NLTK_DATA"] = str(GSV5_WORK / "nltk_data")
    os.chdir(GSV5_ROOT)
    # Windows without the jieba_fast C extension uses the same jieba API.
    if importlib.util.find_spec("jieba_fast") is None:
        import jieba.posseg
        sys.modules["jieba_fast"] = jieba
        sys.modules["jieba_fast.posseg"] = jieba.posseg


def _validate_req(req):
    text = str(req.get("text") or "").strip()
    if not text or len(text) > 2000:
        raise ValueError("请输入 1 到 2000 字的台词。")
    text_lang = str(req.get("text_lang") or "all_zh").lower()
    prompt_lang = str(req.get("prompt_lang") or "all_ja").lower()
    if text_lang not in VALID_LANGS or prompt_lang not in VALID_LANGS:
        raise ValueError(f"不支持的语种代码：{text_lang} / {prompt_lang}")
    gpt = Path(req["gpt"]).resolve()
    sovits = Path(req["sovits"]).resolve()
    ref = Path(req["reference"]).resolve()
    for label, f in (("GPT 权重", gpt), ("SoVITS v5 权重", sovits), ("参考录音", ref)):
        if not f.is_file():
            raise FileNotFoundError(f"{label}不存在：{f}")
    prompt = str(req.get("prompt") or "").strip()
    if not prompt:
        raise ValueError("参考录音台词不能为空。")
    target = Path(req["target"]).resolve()
    if target.exists():
        raise FileExistsError(target)
    speed = float(req.get("speed_factor", 1.0))
    steps = int(req.get("sample_steps", 32))
    temp = float(req.get("temperature", 1.0))
    top_k = int(req.get("top_k", 15))
    if not (0.5 <= speed <= 2.0):
        raise ValueError("语速需在 0.50 到 2.00 之间。")
    if not (4 <= steps <= 128):
        raise ValueError("CFM 采样步数需在 4 到 128 之间。")
    if not (0.05 <= temp <= 2.0):
        raise ValueError("Temperature 需在 0.05 到 2.00 之间。")
    if not (1 <= top_k <= 100):
        raise ValueError("Top-K 需在 1 到 100 之间。")
    return dict(
        text=text,
        text_lang=text_lang,
        gpt=gpt,
        sovits=sovits,
        ref=ref,
        prompt=prompt,
        prompt_lang=prompt_lang,
        target=target,
        speed_factor=speed,
        sample_steps=steps,
        temperature=temp,
        top_k=top_k,
    )


def serve():
    proto_out = sys.stdout
    sys.stdout = sys.stderr

    def send(payload):
        proto_out.write(json.dumps(payload, ensure_ascii=False) + "\n")
        proto_out.flush()

    _bootstrap_env()
    import numpy as np
    import soundfile as sf
    import torch

    pipeline = None
    loaded_gpt = None
    loaded_sovits = None

    def ensure_pipeline(gpt_path: Path, sovits_path: Path):
        nonlocal pipeline, loaded_gpt, loaded_sovits
        gpt_s, sovits_s = str(gpt_path), str(sovits_path)
        if pipeline is None:
            from GPT_SoVITS.TTS_infer_pack.TTS import TTS, TTS_Config

            class _ReadOnlyTTSConfig(TTS_Config):
                def save_configs(self, configs_path=None):
                    # Keep the installed inference config read-only.
                    return

            use_cuda = torch.cuda.is_available()
            cfg = _ReadOnlyTTSConfig({
                "custom": {
                    "device": "cuda" if use_cuda else "cpu",
                    "is_half": bool(use_cuda),
                    "version": "v5dev",
                    "t2s_weights_path": gpt_s,
                    "vits_weights_path": sovits_s,
                    "cnhuhbert_base_path": "GPT_SoVITS/pretrained_models/chinese-hubert-base",
                    "bert_base_path": "GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large",
                }
            })
            pipeline = TTS(cfg)
            loaded_gpt = gpt_s
            loaded_sovits = sovits_s
            return
        if loaded_gpt != gpt_s:
            pipeline.init_t2s_weights(gpt_s)
            loaded_gpt = gpt_s
        if loaded_sovits != sovits_s:
            pipeline.init_vits_weights(sovits_s)
            loaded_sovits = sovits_s

    send({"ok": True, "event": "ready"})
    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        try:
            req = json.loads(raw)
        except json.JSONDecodeError as exc:
            send({"ok": False, "error": f"无效请求：{exc}"})
            continue

        cmd = req.get("cmd", "synth")
        if cmd == "quit":
            send({"ok": True, "event": "bye"})
            break
        if cmd != "synth":
            send({"ok": False, "error": f"未知命令：{cmd}"})
            continue

        try:
            p = _validate_req(req)
            ensure_pipeline(p["gpt"], p["sovits"])
            inputs = {
                "text": p["text"],
                "text_lang": p["text_lang"],
                "ref_audio_path": str(p["ref"]),
                "prompt_text": p["prompt"],
                "prompt_lang": p["prompt_lang"],
                "top_k": p["top_k"],
                "top_p": 1.0,
                "temperature": p["temperature"],
                "text_split_method": "cut5",
                "batch_size": 1,
                "speed_factor": p["speed_factor"],
                "sample_steps": p["sample_steps"],
                "parallel_infer": True,
                "streaming_mode": False,
            }
            chunks = list(pipeline.run(inputs))
            if not chunks:
                raise RuntimeError("GPT-SoVITS v5 未产出任何音频数据。")
            sr, audio = chunks[-1]
            audio = np.asarray(audio)
            if audio.size == 0 or not np.isfinite(audio).all():
                raise ValueError("输出音频为空或含无效数值。")
            peak = float(np.max(np.abs(audio.astype(np.float32))))
            if audio.dtype == np.int16:
                peak /= 32768.0
            if peak < 1e-4:
                raise ValueError("输出音频为静音或幅度过低。")

            target = p["target"]
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
                tmp_wav = Path(tmp) / "out.wav"
                sf.write(str(tmp_wav), audio, int(sr), subtype="PCM_16")
                tmp_wav.replace(target)

            send({
                "ok": True,
                "duration": round(len(audio) / float(sr), 2),
                "sample_rate": int(sr),
                "device": str(pipeline.configs.device),
                "target": str(target),
            })
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            send({"ok": False, "error": str(exc) or exc.__class__.__name__})


if __name__ == "__main__":
    if "--serve" in sys.argv[1:]:
        serve()
    else:
        raise SystemExit("Use --serve for JSONL worker mode.")
