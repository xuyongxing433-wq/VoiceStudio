"""Tests for vc_worker.py, coordinator.LiveVcController, GPU lock lifecycle, and offline RVC/Seed-VC."""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

import coordinator
import roles
from vc_engine.base import VCParams
from vc_engine.stream import SOLAStreamEngine


def _voiced_wav(path: Path, sr: int = 44100, duration_s: float = 1.5, f0_hz: float = 220.0) -> Path:
    """Create a 1.5s voiced harmonic test WAV."""
    n = int(round(sr * duration_s))
    t = np.arange(n, dtype=np.float64) / float(sr)
    sig = (
        0.55 * np.sin(2.0 * np.pi * f0_hz * t)
        + 0.25 * np.sin(2.0 * np.pi * 2.0 * f0_hz * t)
        + 0.15 * np.sin(2.0 * np.pi * 3.0 * f0_hz * t)
    )
    # Mild amplitude envelope so it resembles natural speech energy
    env = 0.7 + 0.3 * np.sin(2.0 * np.pi * 3.0 * t)
    wav = (sig * env * 0.35).astype(np.float32)
    sf.write(path, wav, sr)
    return path


def _wait_for_events(ctrl, predicate, timeout: float = 10.0) -> list[dict]:
    """Poll ctrl.poll_events() until predicate(collected) returns True or timeout expires."""
    collected: list[dict] = []
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        collected.extend(ctrl.poll_events())
        if predicate(collected):
            return collected
        time.sleep(0.05)
    collected.extend(ctrl.poll_events())
    return collected


def _make_isolated_coord(tmp_path: Path) -> coordinator.StudioCoordinator:
    return coordinator.StudioCoordinator(
        workers={},
        lock_path=tmp_path / "gpu.lock",
        out_dir=tmp_path / "out",
        log_path=tmp_path / "vc_worker.log",
        reg_path=tmp_path / "resident.json",
    )


def test_live_vc_worker_holds_gpu_lock_and_blocks_sibling_tasks(tmp_path: Path):
    coord = _make_isolated_coord(tmp_path)
    ctrl = coordinator.LiveVcController(coord, dry_run=True)

    try:
        ctrl.start(
            engine="rvc",
            role={"name": "dummy_role"},
            params={"pitch": 0.0, "threshold_db": -60.0},
            audio_cfg={"input_device": None, "output_device": None},
            device="cpu",
        )
        assert ctrl.alive() is True
        assert ctrl.active_engine() == "rvc"

        events = _wait_for_events(
            ctrl,
            lambda evs: any(e.get("event") == "state" and e.get("state") == "running" for e in evs)
            and any(e.get("event") == "telemetry" for e in evs),
            timeout=10.0,
        )
        assert any(e.get("event") == "state" and e.get("state") == "running" for e in events), events
        tel = [e for e in events if e.get("event") == "telemetry"]
        assert tel, f"Expected telemetry events, got: {events}"
        assert {"input_db", "output_db", "infer_ms", "block_ms", "xruns", "state"} <= set(tel[-1].keys())

        # While vc_worker is running, sibling GpuLock acquisition MUST fail with BusyError
        with pytest.raises(coordinator.BusyError):
            with coordinator.GpuLock(coord.lock_path):
                pass
    finally:
        ctrl.stop()

    assert ctrl.alive() is False
    assert ctrl.active_engine() is None

    # After stop(), GpuLock MUST be cleanly released
    with coordinator.GpuLock(coord.lock_path):
        pass


def test_live_vc_start_raises_busy_without_evicting_when_lock_held(tmp_path: Path, monkeypatch):
    coord = _make_isolated_coord(tmp_path)
    evicted = False

    def _spy_stop_all():
        nonlocal evicted
        evicted = True

    monkeypatch.setattr(coord, "_stop_all_residents", _spy_stop_all)
    ctrl = coordinator.LiveVcController(coord, dry_run=True)

    with coordinator.GpuLock(coord.lock_path):
        with pytest.raises(coordinator.BusyError):
            ctrl.start(
                engine="rvc",
                role={"name": "dummy_role"},
                params={},
                audio_cfg={"input_device": None, "output_device": None},
                device="cpu",
            )

    assert evicted is False, "LiveVcController.start() must not evict residents while GpuLock is held"
    assert ctrl.alive() is False
    assert ctrl._proc is None


def test_live_vc_worker_crash_releases_gpu_lock(tmp_path: Path):
    coord = _make_isolated_coord(tmp_path)
    ctrl = coordinator.LiveVcController(coord, dry_run=True)

    try:
        ctrl.start(
            engine="seedvc",
            role={"name": "dummy_seed"},
            params={"threshold_db": -60.0},
            audio_cfg={"input_device": None, "output_device": None},
            device="cpu",
        )
        events = _wait_for_events(
            ctrl,
            lambda evs: any(e.get("event") == "state" and e.get("state") == "running" for e in evs),
            timeout=10.0,
        )
        assert any(e.get("event") == "state" and e.get("state") == "running" for e in events)

        # Confirm lock is currently held by worker process
        with pytest.raises(coordinator.BusyError):
            with coordinator.GpuLock(coord.lock_path):
                pass

        # Simulate sudden hard crash of vc_worker
        proc = ctrl._proc
        assert proc is not None
        proc.kill()
        proc.wait(timeout=5.0)

        assert ctrl.alive() is False

        # Windows venv launcher child watchdog releases lock within milliseconds
        deadline = time.monotonic() + 2.0
        acquired = False
        while time.monotonic() < deadline:
            try:
                with coordinator.GpuLock(coord.lock_path):
                    acquired = True
                    break
            except coordinator.BusyError:
                time.sleep(0.02)
        assert acquired, "GpuLock was not released after vc_worker crash"
    finally:
        ctrl.stop()


def test_live_vc_worker_handles_bypass_mute_params_and_warm_switch(tmp_path: Path):
    coord = _make_isolated_coord(tmp_path)
    ctrl = coordinator.LiveVcController(coord, dry_run=True)

    try:
        ctrl.start(
            engine="seedvc",
            role={"name": "role_a", "sample_rate": 22050},
            params={"pitch": 0.0, "threshold_db": -60.0},
            audio_cfg={"input_device": None, "output_device": None},
            device="cpu",
        )
        _wait_for_events(
            ctrl,
            lambda evs: any(e.get("event") == "state" and e.get("state") == "running" for e in evs),
            timeout=10.0,
        )

        # Bypass on
        ctrl.set_bypass(True)
        evs = _wait_for_events(
            ctrl,
            lambda es: any(e.get("state") == "bypass" for e in es),
            timeout=5.0,
        )
        assert any(e.get("state") == "bypass" for e in evs), evs

        # Mute on (overrides bypass)
        ctrl.set_mute(True)
        evs = _wait_for_events(
            ctrl,
            lambda es: any(e.get("state") == "muted" for e in es),
            timeout=5.0,
        )
        assert any(e.get("state") == "muted" for e in evs), evs

        # Restore normal running
        ctrl.set_mute(False)
        ctrl.set_bypass(False)
        ctrl.update_params({"pitch": 4.0, "threshold_db": -60.0})
        ctrl.set_monitor(False, device=None, gain=0.7)

        # Warm role switch
        ctrl.switch_role({"name": "role_b", "sample_rate": 48000}, params={"pitch": 2.0})
        evs = _wait_for_events(
            ctrl,
            lambda es: any(
                e.get("event") == "state" and e.get("state") == "running" and e.get("sample_rate") == 48000
                for e in es
            ),
            timeout=5.0,
        )
        assert any(
            e.get("event") == "state" and e.get("state") == "running" and e.get("sample_rate") == 48000
            for e in evs
        ), evs
    finally:
        ctrl.stop()


def test_swap_backend_role_preserves_warm_capable_backend():
    class WarmBackend:
        supports_warm_swap = True
        sample_rate = 22050

        def __init__(self):
            self.unloaded = 0
            self.loaded: list[dict] = []

        def load(self, role: dict, device: str = "cuda") -> None:
            self.loaded.append(role)

        def convert_chunk(self, audio: np.ndarray, sr: int, params: VCParams, return_length: int) -> np.ndarray:
            return np.zeros(return_length, dtype=np.float32)

        def unload(self) -> None:
            self.unloaded += 1

    backend = WarmBackend()
    engine = SOLAStreamEngine(backend)
    engine.swap_backend_role({"reference": "a.wav"}, device="cpu")
    engine.swap_backend_role({"reference": "b.wav"}, device="cpu")
    assert backend.unloaded == 0
    assert len(backend.loaded) == 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_engine_offline_rvc_and_seedvc_conversion(tmp_path: Path):
    rvc_roles = roles.catalog("rvc")
    seedvc_roles = roles.catalog("seedvc")
    assert rvc_roles, "Starter RVC v2 role must be present"
    assert seedvc_roles, "Starter Seed-VC role must be present"

    rvc_name = next(iter(rvc_roles.keys()))
    seedvc_name = next(iter(seedvc_roles.keys()))
    src_wav = _voiced_wav(tmp_path / "input_1p5s.wav", sr=44100, duration_s=1.5)

    coord = _make_isolated_coord(tmp_path)

    # 1. Offline RVC v2 voice conversion via coordinator.run_engine_job
    rvc_out = tmp_path / "rvc_voice.wav"
    coord.run_engine_job("voice", "rvc", rvc_name, [str(rvc_out), str(src_wav), "2"])
    assert rvc_out.is_file()
    data, sr = sf.read(rvc_out, dtype="float32")
    assert sr == 44100
    assert data.size > 0 and np.isfinite(data).all()
    assert float(np.max(np.abs(data))) > 1e-4

    # 2. Offline Seed-VC MUST reject song mode with clear Chinese message
    seedvc_song_out = tmp_path / "seedvc_song.wav"
    with pytest.raises(RuntimeError) as exc_info:
        coord.run_engine_job("song", "seedvc", seedvc_name, [str(seedvc_song_out), str(src_wav), "0"])
    err_msg = str(exc_info.value)
    assert "Seed-VC" in err_msg and ("纯人声" in err_msg or "歌曲" in err_msg), err_msg
    assert not seedvc_song_out.exists()

    # 3. Offline Seed-VC voice conversion succeeds and outputs 44.1 kHz WAV
    seedvc_voice_out = tmp_path / "seedvc_voice.wav"
    coord.run_engine_job("voice", "seedvc", seedvc_name, [str(seedvc_voice_out), str(src_wav), "0"])
    assert seedvc_voice_out.is_file()
    sdata, ssr = sf.read(seedvc_voice_out, dtype="float32")
    assert ssr == 44100
    assert sdata.size > 0 and np.isfinite(sdata).all()
    assert float(np.max(np.abs(sdata))) > 1e-4
