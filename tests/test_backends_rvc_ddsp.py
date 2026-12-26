"""GPU smoke and latency tests for RVC v2 and DDSP 6.3 / 6.1 live VC backends."""
from __future__ import annotations

import time

import numpy as np
import pytest
import torch

import roles
from vc_engine.base import VCBackend, VCParams
from vc_engine.ddsp_backend import DDSPBackend
from vc_engine.rvc_backend import RVCBackend


def _voiced_tone(sr: int, duration_s: float, f0_hz: float = 220.0, amp: float = 0.35) -> np.ndarray:
    """Generate a harmonic voiced waveform so F0 extractors lock onto a clean pitch."""
    n = int(round(sr * duration_s))
    t = np.arange(n, dtype=np.float64) / float(sr)
    sig = (
        0.60 * np.sin(2.0 * np.pi * f0_hz * t)
        + 0.25 * np.sin(2.0 * np.pi * 2.0 * f0_hz * t)
        + 0.15 * np.sin(2.0 * np.pi * 3.0 * f0_hz * t)
    )
    sig *= amp / max(1e-6, float(np.max(np.abs(sig))))
    return sig.astype(np.float32)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_rvc_backend_real_inference_fcpe_and_latency():
    rvc_roles = roles.catalog("rvc")
    assert rvc_roles, "Starter RVC v2 role must be present in roles.catalog('rvc')"
    role = next(iter(rvc_roles.values()))

    backend = RVCBackend()
    assert isinstance(backend, VCBackend)
    try:
        backend.load(role, device="cuda")
        assert backend.sample_rate in (32000, 40000, 48000)

        sr = backend.sample_rate
        params = VCParams(
            pitch=0.0,
            block_time=0.16,
            crossfade_time=0.04,
            extra_time=1.0,
            index_rate=0.5,
            rms_mix_rate=0.25,
            protect=0.33,
            f0_method="fcpe",
        )
        chunk = _voiced_tone(sr, duration_s=1.21, f0_hz=240.0)
        ret = int(round((0.16 + 0.04 + 0.01) * sr))

        # Warmup
        warm = backend.convert_chunk(chunk, sr, params, return_length=ret)
        assert warm.shape == (ret,)
        assert warm.dtype == np.float32
        assert np.all(np.isfinite(warm))

        # Timed inference
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = backend.convert_chunk(chunk, sr, params, return_length=ret)
        torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        print(f"\n[RTX 4060] RVC v2 (FCPE, 0.16s chunk, index=0.5): {elapsed_ms:.2f} ms")

        assert out.dtype == np.float32
        assert out.shape == (ret,)
        assert np.all(np.isfinite(out))
        assert float(np.max(np.abs(out))) > 1e-4
        assert elapsed_ms < 250.0, f"RVC FCPE latency too high: {elapsed_ms:.2f} ms"
    finally:
        backend.unload()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_rvc_backend_rmvpe_and_pitch_shift():
    rvc_roles = roles.catalog("rvc")
    assert rvc_roles, "Starter RVC v2 role must be present in roles.catalog('rvc')"
    role = next(iter(rvc_roles.values()))

    backend = RVCBackend()
    try:
        backend.load(role, device="cuda")
        sr = backend.sample_rate
        params = VCParams(
            pitch=4.0,
            block_time=0.16,
            crossfade_time=0.04,
            extra_time=1.0,
            index_rate=0.5,
            rms_mix_rate=0.25,
            protect=0.33,
            f0_method="rmvpe",
        )
        chunk = _voiced_tone(sr, duration_s=1.21, f0_hz=220.0)
        ret = int(round((0.16 + 0.04 + 0.01) * sr))

        # Warmup
        _ = backend.convert_chunk(chunk, sr, params, return_length=ret)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = backend.convert_chunk(chunk, sr, params, return_length=ret)
        torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        print(f"\n[RTX 4060] RVC v2 (RMVPE, pitch=+4, 0.16s chunk, index=0.5): {elapsed_ms:.2f} ms")

        assert out.dtype == np.float32
        assert out.shape == (ret,)
        assert np.all(np.isfinite(out))
        assert float(np.max(np.abs(out))) > 1e-4
    finally:
        backend.unload()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_ddsp63_backend_real_inference():
    vc63_roles = roles.catalog("vc63")
    if not vc63_roles:
        pytest.skip("No vc63 role installed")
    role = next(iter(vc63_roles.values()))

    backend = DDSPBackend(variant="vc63")
    assert isinstance(backend, VCBackend)
    try:
        backend.load(role, device="cuda")
        assert backend.sample_rate == 44100
        sr = backend.sample_rate
        params = VCParams(
            pitch=2.0,
            formant_shift=0.0,
            infer_step=10,
            t_start=float(role.get("start", 0.0)),
            threshold_db=-45.0,
            block_time=0.25,
            crossfade_time=0.04,
            extra_time=1.0,
            f0_method="fcpe",
        )
        chunk = _voiced_tone(sr, duration_s=1.30, f0_hz=240.0)
        ret = int(round((0.25 + 0.04 + 0.01) * sr))

        # Warmup
        _ = backend.convert_chunk(chunk, sr, params, return_length=ret)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = backend.convert_chunk(chunk, sr, params, return_length=ret)
        torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        print(f"\n[RTX 4060] DDSP 6.3 (FCPE, step=10, 0.25s chunk): {elapsed_ms:.2f} ms")

        assert out.dtype == np.float32
        assert out.shape == (ret,)
        assert np.all(np.isfinite(out))
        assert float(np.max(np.abs(out))) > 1e-4
    finally:
        backend.unload()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_ddsp61_backend_real_inference():
    vc61_roles = roles.catalog("vc")
    if not vc61_roles:
        pytest.skip("No vc (DDSP 6.1) role installed")
    role = next(
        (v for k, v in vc61_roles.items() if "朽木冬子" in k),
        next(iter(vc61_roles.values())),
    )

    backend = DDSPBackend(variant="vc")
    assert isinstance(backend, VCBackend)
    try:
        backend.load(role, device="cuda")
        assert backend.sample_rate == 44100
        sr = backend.sample_rate
        params = VCParams(
            pitch=0.0,
            formant_shift=0.0,
            infer_step=10,
            t_start=float(role.get("start", 0.7)),
            threshold_db=-45.0,
            block_time=0.25,
            crossfade_time=0.04,
            extra_time=1.0,
            f0_method="fcpe",
        )
        chunk = _voiced_tone(sr, duration_s=1.30, f0_hz=240.0)
        ret = int(round((0.25 + 0.04 + 0.01) * sr))

        # Warmup
        _ = backend.convert_chunk(chunk, sr, params, return_length=ret)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = backend.convert_chunk(chunk, sr, params, return_length=ret)
        torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        print(f"\n[RTX 4060] DDSP 6.1 (FCPE, step=10, 0.25s chunk): {elapsed_ms:.2f} ms")

        assert out.dtype == np.float32
        assert out.shape == (ret,)
        assert np.all(np.isfinite(out))
        assert float(np.max(np.abs(out))) > 1e-4
    finally:
        backend.unload()


def test_rvc_frame_rms_handles_very_short_tensor_without_reflect_crash():
    from vc_engine.rvc_backend import _frame_rms

    short = torch.full((16,), 0.25, dtype=torch.float32)
    rms = _frame_rms(short, frame_len=640, hop_len=160)
    assert rms.numel() >= 1
    assert torch.isfinite(rms).all()
    assert float(rms.mean().item()) == pytest.approx(0.25, abs=1e-3)
