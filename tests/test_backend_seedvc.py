"""GPU smoke, prompt-cache, warm-switch, and latency tests for Zero-Shot Seed-VC 22 kHz HiFT backend."""
from __future__ import annotations

import shutil
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

import roles
from vc_engine.base import VCBackend, VCParams
from vc_engine.seedvc_backend import SeedVCBackend


def _speech_like_chunk(sr: int, duration_s: float, ref_path: Path | None = None) -> np.ndarray:
    """Return a realistic speech-like float32 mono chunk (preferring real speech if available)."""
    n = int(round(sr * duration_s))
    if ref_path is not None and ref_path.is_file():
        wav, ref_sr = sf.read(str(ref_path), dtype="float32")
        if wav.ndim > 1:
            wav = np.mean(wav, axis=1, dtype=np.float32)
        if ref_sr != sr:
            from scipy.signal import resample_poly
            import math

            g = math.gcd(int(ref_sr), int(sr))
            wav = resample_poly(wav, int(sr) // g, int(ref_sr) // g).astype(np.float32)
        if len(wav) >= n:
            return wav[:n].astype(np.float32, copy=True)
        return np.pad(wav, (0, n - len(wav)), mode="wrap").astype(np.float32)

    t = np.arange(n, dtype=np.float64) / float(sr)
    f0 = 220.0 + 30.0 * np.sin(2.0 * np.pi * 3.0 * t)
    phase = 2.0 * np.pi * np.cumsum(f0) / float(sr)
    sig = 0.6 * np.sin(phase) + 0.25 * np.sin(2.0 * phase) + 0.15 * np.sin(3.0 * phase)
    sig *= 0.35 / max(1e-6, float(np.max(np.abs(sig))))
    return sig.astype(np.float32)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_seedvc_backend_zero_shot_and_prompt_cache():
    seedvc_roles = roles.catalog("seedvc")
    assert seedvc_roles, "At least one Seed-VC reference role must exist in roles.catalog('seedvc')"
    role = next(iter(seedvc_roles.values()))
    expected_ref = str(Path(role["reference"]).resolve())

    b = SeedVCBackend()
    assert isinstance(b, VCBackend)
    try:
        b.load(role, device="cuda")
        assert b.sample_rate == 22050
        assert b.cached_ref_path == expected_ref

        sr = b.sample_rate
        params = VCParams(
            block_time=0.25,
            crossfade_time=0.04,
            extra_time=1.0,
            diffusion_steps=6,
            inference_cfg_rate=0.7,
        )
        chunk = _speech_like_chunk(sr, duration_s=1.30, ref_path=Path(role["reference"]))
        ret = int(round((0.25 + 0.04 + 0.01) * sr))

        # Chunk 1 (warmup)
        out1 = b.convert_chunk(chunk, sr, params, return_length=ret)
        assert out1.dtype == np.float32
        assert out1.shape == (ret,)
        assert np.all(np.isfinite(out1))
        assert float(np.max(np.abs(out1))) > 1e-4

        # Chunk 2 (timed)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out2 = b.convert_chunk(chunk, sr, params, return_length=ret)
        torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        print(f"\n[RTX 4060] Seed-VC 22kHz HiFT (steps=6, cfg=0.7, 0.25s chunk): {elapsed_ms:.2f} ms")

        assert out2.dtype == np.float32
        assert out2.shape == (ret,)
        assert np.all(np.isfinite(out2))
        assert float(np.max(np.abs(out2))) > 1e-4
        assert b.cached_ref_path == expected_ref
    finally:
        b.unload()
        assert b.cached_ref_path is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_seedvc_backend_warm_role_switch_reuses_base_models(tmp_path: Path):
    seedvc_roles = list(roles.catalog("seedvc").values())
    assert seedvc_roles, "At least one Seed-VC reference role must exist in roles.catalog('seedvc')"
    role1 = seedvc_roles[0]
    if len(seedvc_roles) >= 2:
        role2 = seedvc_roles[1]
    else:
        ref2 = tmp_path / "reference_copy.wav"
        shutil.copyfile(role1["reference"], ref2)
        role2 = {"reference": ref2}

    expected_ref1 = str(Path(role1["reference"]).resolve())
    expected_ref2 = str(Path(role2["reference"]).resolve())
    assert expected_ref1 != expected_ref2

    b = SeedVCBackend()
    try:
        b.load(role1, device="cuda")
        assert b.cached_ref_path == expected_ref1
        dit_id_before = id(b._dit)
        hift_id_before = id(b._hift)
        camp_id_before = id(b._campplus)
        xlsr_id_before = id(b._xlsr)

        # Warm switch to role2 without unloading base models
        t0 = time.perf_counter()
        b.load(role2, device="cuda")
        switch_ms = (time.perf_counter() - t0) * 1000.0
        print(f"\n[RTX 4060] Seed-VC warm role switch latency: {switch_ms:.2f} ms")

        assert id(b._dit) == dit_id_before
        assert id(b._hift) == hift_id_before
        assert id(b._campplus) == camp_id_before
        assert id(b._xlsr) == xlsr_id_before
        assert b.cached_ref_path == expected_ref2

        sr = b.sample_rate
        params = VCParams(diffusion_steps=6, inference_cfg_rate=0.7)
        chunk = _speech_like_chunk(sr, duration_s=1.30, ref_path=Path(role1["reference"]))
        ret = int(round((0.25 + 0.04 + 0.01) * sr))
        out = b.convert_chunk(chunk, sr, params, return_length=ret)
        assert out.dtype == np.float32
        assert out.shape == (ret,)
        assert np.all(np.isfinite(out))
        assert float(np.max(np.abs(out))) > 1e-4
    finally:
        b.unload()
        assert b.cached_ref_path is None
