"""Unit tests for extended roles.py (RVC, Seed-VC, config/preset persistence, bert_available)."""
from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np
import pytest
import soundfile as sf
import torch

import roles


def _write_wav(path: Path, duration_sec: float = 4.0, sr: int = 16000, amp: float = 0.2) -> Path:
    t = np.linspace(0.0, duration_sec, int(duration_sec * sr), endpoint=False, dtype=np.float32)
    audio = (amp * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    sf.write(path, audio, sr, subtype="PCM_16")
    return path


def _write_mock_rvc_pth(path: Path, sr: str = "48k", version: str = "v2", f0: int = 1) -> Path:
    ckpt = {
        "weight": {
            "enc_p.emb_phone.weight": torch.zeros((192, 768 if version == "v2" else 256), dtype=torch.float32),
            "dec.conv_post.weight": torch.zeros((1, 16, 7), dtype=torch.float32),
        },
        "config": [1025, 32, 192, 192, 768, 2, 6, 3, 0, "1", [3, 7, 11], [[1, 3, 5], [1, 3, 5], [1, 3, 5]], [12, 10, 2, 2], 512, [24, 20, 4, 4], 109, 256, 48000],
        "sr": sr,
        "f0": f0,
        "version": version,
    }
    torch.save(ckpt, path)
    return path


def test_validate_rvc_rejects_non_rvc_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(roles, "LIB", tmp_path / "roles")

    # 1. DDSP-style checkpoint (lacks 'config' list and 'weight' dict)
    ddsp_pth = tmp_path / "ddsp_like.pth"
    torch.save({"model": {"layer.weight": torch.zeros(4)}, "step": 2487}, ddsp_pth)
    with pytest.raises(ValueError, match="RVC"):
        roles.add("rvc", {"name": "bad-ddsp"}, [str(ddsp_pth), ""])

    # 2. GPT-SoVITS v2-style checkpoint (has enc_p.text_embedding.weight and dict config)
    gsv2_pth = tmp_path / "gsv2_like.pth"
    torch.save(
        {
            "weight": {"enc_p.text_embedding.weight": torch.zeros((732, 192))},
            "config": {"data": {"sampling_rate": 32000}},
        },
        gsv2_pth,
    )
    with pytest.raises(ValueError, match="RVC"):
        roles.add("rvc", {"name": "bad-gsv2"}, [str(gsv2_pth), ""])

    # 3. GPT-SoVITS v5-style checkpoint (version='v5dev')
    gsv5_pth = tmp_path / "gsv5_like.pth"
    torch.save(
        {
            "weight": {"enc_p.emb.weight": torch.zeros((16, 16))},
            "config": [1] * 18,
            "version": "v5dev",
        },
        gsv5_pth,
    )
    with pytest.raises(ValueError, match="RVC"):
        roles.add("rvc", {"name": "bad-gsv5"}, [str(gsv5_pth), ""])

    # Ensure failed imports did not leave any roles behind
    assert roles.catalog("rvc") == {}


def test_validate_rvc_accepts_valid_checkpoint_and_optional_index(tmp_path, monkeypatch):
    monkeypatch.setattr(roles, "LIB", tmp_path / "roles")

    pth = _write_mock_rvc_pth(tmp_path / "miku.pth", sr="48k", version="v2", f0=1)
    roles.add("rvc", {"name": "测试 RVC 无索引"}, [str(pth), ""])

    cat = roles.catalog("rvc")
    assert "测试 RVC 无索引" in cat
    entry = cat["测试 RVC 无索引"]
    assert entry["model"].is_file()
    assert "index" not in entry
    assert entry["sr"] == "48k"
    assert entry["version"] == "v2"
    assert entry["f0"] == 1

    assert roles.delete_role("rvc", "测试 RVC 无索引") is True
    assert "测试 RVC 无索引" not in roles.catalog("rvc")
    assert roles.delete_role("rvc", "测试 RVC 无索引") is False

    # With valid FAISS index
    idx_path = tmp_path / "miku.index"
    idx = faiss.IndexFlatL2(768)
    idx.add(np.zeros((4, 768), dtype=np.float32))
    faiss.write_index(idx, str(idx_path))

    roles.add("rvc", {"name": "测试 RVC 含索引"}, [str(pth), str(idx_path)])
    cat2 = roles.catalog("rvc")
    assert cat2["测试 RVC 含索引"]["index"].is_file()
    assert roles.delete_role("rvc", "测试 RVC 含索引") is True


def test_corrupt_vc_config_and_presets_fall_back_cleanly(tmp_path, monkeypatch):
    lib = tmp_path / "roles"
    lib.mkdir(parents=True)
    monkeypatch.setattr(roles, "LIB", lib)

    # Corrupt/truncated vc_config.json
    (lib / "vc_config.json").write_text("{truncated json...", encoding="utf8")
    cfg = roles.load_vc_config()
    assert cfg == roles.VC_CONFIG_DEFAULTS
    assert cfg["live_engine"] == "rvc"
    assert cfg["quick_slots"] == [None, None, None, None]

    # Non-dict JSON in vc_config.json
    (lib / "vc_config.json").write_text("[1, 2, 3]", encoding="utf8")
    assert roles.load_vc_config() == roles.VC_CONFIG_DEFAULTS

    # Corrupt/truncated vc_presets.json
    (lib / "vc_presets.json").write_text('{"rvc::foo": ', encoding="utf8")
    assert roles.load_vc_presets() == {}
    assert roles.get_vc_preset("rvc", "foo") == {}

    # Saving after corruption atomically repairs the files
    saved_cfg = roles.save_vc_config({"monitor_enabled": True, "monitor_gain": 0.65})
    assert saved_cfg["monitor_enabled"] is True
    assert saved_cfg["monitor_gain"] == 0.65
    assert roles.load_vc_config()["monitor_gain"] == 0.65


def test_seedvc_catalog_surfaces_existing_references_and_custom_wav(tmp_path, monkeypatch):
    lib = tmp_path / "roles"
    monkeypatch.setattr(roles, "LIB", lib)

    # Create a fake external reference WAV surfaced via catalog('tts')
    ext_ref = _write_wav(tmp_path / "external_ref.wav", duration_sec=4.0)
    custom_wav = _write_wav(tmp_path / "custom_ref.wav", duration_sec=5.0)
    short_wav = _write_wav(tmp_path / "too_short.wav", duration_sec=1.0)

    # Stub catalog('gsv5'), catalog('bert'), catalog('tts') so test is isolated & deterministic
    orig_catalog = roles.catalog

    def fake_catalog(kind):
        if kind == "gsv5":
            return {}
        if kind == "tts":
            return {"内置角色": {"reference": ext_ref}}
        if kind == "bert":
            # Same resolved path as tts -> should be deduplicated
            return {"参考音色 · 内置角色": {"reference": ext_ref}}
        return orig_catalog(kind)

    monkeypatch.setattr(roles, "catalog", fake_catalog)

    # Too-short WAV must be rejected
    with pytest.raises(ValueError):
        roles.add("seedvc", {"name": "太短参考"}, [str(short_wav)])

    # Add valid custom WAV
    roles.add("seedvc", {"name": "自定义参考"}, [str(custom_wav)])
    cat = orig_catalog("seedvc")
    assert "自定义参考" in cat
    assert cat["自定义参考"]["reference"].is_file()

    # Surfaced reference appears once (deduplicated)
    surfaced = [k for k in cat if k.startswith("参考 · ")]
    assert len(surfaced) == 1
    assert cat[surfaced[0]]["reference"].resolve() == ext_ref.resolve()

    # Built-in/surfaced role cannot be deleted; external file remains untouched
    assert roles.delete_role("seedvc", surfaced[0]) is False
    assert ext_ref.is_file()

    # User-imported custom role can be deleted
    assert roles.delete_role("seedvc", "自定义参考") is True
    assert "自定义参考" not in orig_catalog("seedvc")


def test_vc_presets_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(roles, "LIB", tmp_path / "roles")

    assert roles.get_vc_preset("rvc", "初音") == {}
    saved = roles.save_vc_preset("rvc", "初音", {"pitch": 12, "index_rate": 0.5, "rms_mix": 0.25})
    assert saved == {"pitch": 12, "index_rate": 0.5, "rms_mix": 0.25}

    assert roles.get_vc_preset("rvc", "初音") == {"pitch": 12, "index_rate": 0.5, "rms_mix": 0.25}
    assert roles.get_vc_preset("seedvc", "初音") == {}

    all_presets = roles.load_vc_presets()
    assert "rvc::初音" in all_presets
    assert all_presets["rvc::初音"]["pitch"] == 12


def test_bert_available_reflects_filesystem(tmp_path, monkeypatch):
    bert_dir = tmp_path / "BertVITS2pp"
    base_ckpt = bert_dir / "pretrained" / "BertVITS2pp" / "checkpoint.pt"
    monkeypatch.setattr(roles, "BERT", bert_dir)
    monkeypatch.setattr(roles, "BASE", base_ckpt)

    assert roles.bert_available() is False

    py_exe = bert_dir / "runtime" / "python" / "python.exe"
    py_exe.parent.mkdir(parents=True)
    py_exe.write_bytes(b"")
    assert roles.bert_available() is False

    base_ckpt.parent.mkdir(parents=True)
    base_ckpt.write_bytes(b"")
    assert roles.bert_available() is True


def test_validate_rvc_handles_scalar_emb_phone_and_seedvc_checks_info_before_read(tmp_path, monkeypatch):
    import soundfile as sf

    # 1. validate_rvc with 0-D scalar enc_p.emb_phone.weight must not crash with IndexError
    rvc_dir = tmp_path / "rvc_scalar"
    rvc_dir.mkdir()
    torch.save(
        {
            "weight": {"enc_p.emb_phone.weight": torch.tensor(0.0)},
            "config": [1] * 18,
            "sr": "48k",
        },
        rvc_dir / "model.pth",
    )
    meta: dict = {}
    roles.validate_rvc(rvc_dir, meta)
    assert meta["version"] == "v1"

    # 2. validate_seedvc must reject bad duration BEFORE calling sf.read()
    seed_dir = tmp_path / "seed_short"
    seed_dir.mkdir()
    _write_wav(seed_dir / "reference.wav", duration_sec=1.0)
    read_called = False

    def _forbid_read(*args, **kwargs):
        nonlocal read_called
        read_called = True
        raise AssertionError("sf.read should not be called when duration/format is invalid")

    monkeypatch.setattr(sf, "read", _forbid_read)
    with pytest.raises(ValueError):
        roles.validate_seedvc(seed_dir, {})
    assert read_called is False
