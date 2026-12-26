"""Run only with the Python distribution bundled with BertVITS2pp."""
import json
import os
import random
import sys
import tempfile
import traceback
from pathlib import Path

from runtime.launch import configure

configure()

import torch
import torchaudio
from wrappers.frontend import TextFrontend
from wrappers.inference import BertVITS2ppInference

PARAM_DEFAULTS = dict(
    noise_scale=0.6,
    noise_scale_w=0.8,
    sdp_ratio=0.5,
    length_scale=1.0,
    sentence_pause=0.2,
    clause_pause=0.1,
)


def _synth_once(voice, req):
    text = str(req.get("text") or "").strip()
    if not text or len(text) > 20000:
        raise ValueError("请输入 1 到 20000 字的台词。")
    language = req.get("language") or "chinese"
    exclude = tuple(req.get("exclude_languages") or ())
    reference = req.get("reference") or None
    speaker_id = req.get("speaker_id", 0)
    seed = req.get("seed")
    seed = random.randrange(2**31) if seed is None else int(seed)
    params = {k: float(req.get(k, v)) for k, v in PARAM_DEFAULTS.items()}
    target = Path(req["target"]).resolve()
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    kwargs = dict(reference_audio=reference) if reference else dict(speaker_id=speaker_id)
    waveform, rate = voice.synthesize(
        text,
        language=language,
        exclude_languages=exclude,
        **kwargs,
        **params,
    )
    if not waveform.numel() or not torch.isfinite(waveform).all() or float(waveform.abs().max()) < 1e-4:
        raise ValueError("输出音频为空或无效。")

    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        tmp_wav = Path(tmp) / "out.wav"
        torchaudio.save(str(tmp_wav), waveform, rate)
        tmp_wav.replace(target)

    return dict(
        ok=True,
        seed=seed,
        duration=round(waveform.size(-1) / rate, 2),
        sample_rate=int(rate),
        device=str(voice.device),
        speakers=voice.speakers,
        target=str(target),
    )


def serve():
    proto_out = sys.stdout
    sys.stdout = sys.stderr

    def send(payload):
        proto_out.write(json.dumps(payload, ensure_ascii=False) + "\n")
        proto_out.flush()

    frontend = None
    loaded_ckpt = None
    voice = None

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

        try:
            ckpt = str(Path(req["checkpoint"]).resolve())
            if loaded_ckpt != ckpt or voice is None:
                if voice is not None:
                    del voice
                    voice = None
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                if frontend is None:
                    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                    frontend = TextFrontend(None, device)
                voice = BertVITS2ppInference(ckpt, frontend=frontend)
                loaded_ckpt = ckpt

            if cmd == "inspect":
                send({"ok": True, "device": str(voice.device), "speakers": voice.speakers})
            elif cmd == "synth":
                send(_synth_once(voice, req))
            else:
                send({"ok": False, "error": f"未知命令：{cmd}"})
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            send({"ok": False, "error": str(exc) or exc.__class__.__name__})


def main():
    if "--serve" in sys.argv[1:]:
        serve()
        return

    target, language, checkpoint, reference = sys.argv[1:5]
    extra = json.loads(os.environ.get("BERT_SYNTH_PARAMS") or "{}")
    voice = BertVITS2ppInference(checkpoint)
    print("BertVITS2pp v1.1", voice.device, language, flush=True)
    req = dict(
        extra,
        target=target,
        language=language,
        checkpoint=checkpoint,
        reference=reference,
        text=sys.stdin.read().strip(),
    )
    info = _synth_once(voice, req)
    print(f"已完成 seed={info['seed']} duration={info['duration']}s", flush=True)


if __name__ == "__main__":
    main()
