"""Unit tests for unified real-time streaming engine (vc_engine/base.py, vc_engine/stream.py)."""
from __future__ import annotations

import numpy as np
import pytest

from vc_engine.base import TelemetrySnapshot, VCParams, list_audio_devices
from vc_engine.stream import MonitorRingBuffer, SOLAStreamEngine


class DummyVCBackend:
    """Deterministic mock VC backend that echoes the tail of rolling_input."""

    def __init__(self, sample_rate: int = 40000, gain: float = 1.0):
        self.sample_rate = sample_rate
        self.gain = gain
        self.calls: int = 0
        self.loaded_roles: list[dict] = []
        self.unloaded: int = 0

    def load(self, role: dict, device: str = "cuda") -> None:
        self.loaded_roles.append(role)
        if "sample_rate" in role:
            self.sample_rate = int(role["sample_rate"])

    def convert_chunk(
        self, audio: np.ndarray, sr: int, params: VCParams, return_length: int
    ) -> np.ndarray:
        self.calls += 1
        assert sr == self.sample_rate
        tail = audio[-return_length:] if len(audio) >= return_length else np.pad(
            audio, (return_length - len(audio), 0)
        )
        return (tail * self.gain).astype(np.float32)

    def unload(self) -> None:
        self.unloaded += 1


def _sine(freq: float, sr: int, n_samples: int, amp: float = 0.5, phase_offset: int = 0) -> np.ndarray:
    idx = np.arange(phase_offset, phase_offset + n_samples, dtype=np.float64)
    return (amp * np.sin(2.0 * np.pi * freq * idx / sr)).astype(np.float32)


def test_noise_gate_skips_inference_on_silence():
    backend = DummyVCBackend(sample_rate=48000)
    params = VCParams(threshold_db=-45.0, block_time=0.16, crossfade_time=0.04, extra_time=0.5)
    snapshots: list[TelemetrySnapshot] = []
    engine = SOLAStreamEngine(backend, params=params, on_telemetry=snapshots.append)

    block_len = int(round(48000 * params.block_time))
    silence = np.zeros((block_len, 1), dtype=np.float32)

    out = engine.process_block(silence, device_sr=48000)

    assert backend.calls == 0
    assert out.dtype == np.float32
    assert out.shape == (block_len,)
    assert np.allclose(out, 0.0, atol=1e-6)
    assert snapshots and snapshots[-1].state == "gated"
    assert snapshots[-1].input_db <= -45.0
    snap_dict = snapshots[-1].to_dict()
    assert set(snap_dict.keys()) == {"input_db", "output_db", "infer_ms", "block_ms", "xruns", "state"}


def test_bypass_and_mute_behavior():
    backend = DummyVCBackend(sample_rate=48000, gain=0.25)
    params = VCParams.from_dict({"threshold_db": -60.0, "unknown_key": 123})
    assert params.threshold_db == -60.0

    engine = SOLAStreamEngine(backend, params=params)
    block_len = 2048
    sig = _sine(440.0, 48000, block_len, amp=0.4)

    # Bypass returns original mono input directly and skips inference
    engine.set_bypass(True)
    out_bypass = engine.process_block(sig, device_sr=48000)
    assert backend.calls == 0
    assert out_bypass.shape == (block_len,)
    assert np.allclose(out_bypass, sig, atol=1e-6)

    # Mute overrides bypass, outputs zeros, skips inference
    engine.set_mute(True)
    out_mute = engine.process_block(sig, device_sr=48000)
    assert backend.calls == 0
    assert out_mute.shape == (block_len,)
    assert np.allclose(out_mute, 0.0, atol=1e-7)

    # Disabling both resumes normal inference
    engine.set_mute(False)
    engine.set_bypass(False)
    out_active = engine.process_block(sig, device_sr=48000)
    assert backend.calls == 1
    assert out_active.shape == (block_len,)


@pytest.mark.parametrize(
    "device_sr,engine_sr,block_len",
    [
        (48000, 40000, 7680),   # RVC v2 40k on 48k Windows WASAPI
        (48000, 22050, 7680),   # Seed-VC 22.05k on 48k Windows WASAPI
        (48000, 44100, 7680),   # DDSP 44.1k on 48k Windows WASAPI
        (48000, 22050, 4097),   # Odd block length to stress off-by-1 alignment
    ],
)
def test_sample_rate_mismatch_resampling_preserves_length(device_sr, engine_sr, block_len):
    backend = DummyVCBackend(sample_rate=engine_sr)
    params = VCParams(threshold_db=-60.0, block_time=block_len / device_sr, crossfade_time=0.04, extra_time=0.5)
    engine = SOLAStreamEngine(backend, params=params)

    for block_idx in range(4):
        sig = _sine(330.0, device_sr, block_len, amp=0.5, phase_offset=block_idx * block_len)
        stereo = np.stack([sig, sig], axis=1)
        out = engine.process_block(stereo, device_sr=device_sr)
        assert out.dtype == np.float32
        assert out.shape == (block_len,)
        assert np.all(np.isfinite(out))

    assert backend.calls == 4


def test_monitor_ring_buffer_overflow_drops_oldest_never_blocks():
    buf = MonitorRingBuffer(capacity_samples=8)

    # Push 12 samples into capacity 8 -> oldest 4 dropped, keeping [4..11]
    buf.push(np.arange(12, dtype=np.float32))
    out = buf.pop(8)
    assert out.dtype == np.float32
    assert np.array_equal(out, np.arange(4, 12, dtype=np.float32))

    # Incremental overflow across multiple pushes
    buf.push(np.array([1, 2, 3, 4, 5], dtype=np.float32))
    buf.push(np.array([6, 7, 8, 9, 10], dtype=np.float32))
    # Capacity 8 -> oldest 2 ([1, 2]) dropped -> [3..10]
    assert np.array_equal(buf.pop(4), np.array([3, 4, 5, 6], dtype=np.float32))
    # Underrun pads with zeros to exact requested count
    assert np.array_equal(buf.pop(6), np.array([7, 8, 9, 10, 0, 0], dtype=np.float32))

    # Clear empties buffer
    buf.push(np.array([99, 100], dtype=np.float32))
    buf.clear()
    assert np.array_equal(buf.pop(3), np.zeros(3, dtype=np.float32))


def test_sola_continuous_sine_has_no_nan_and_bounded_amplitude():
    backend = DummyVCBackend(sample_rate=40000, gain=1.0)
    params = VCParams(threshold_db=-60.0, block_time=0.16, crossfade_time=0.04, extra_time=0.5)
    engine = SOLAStreamEngine(backend, params=params)

    device_sr = 48000
    block_len = int(round(device_sr * params.block_time))
    outputs = []
    for i in range(6):
        chunk = _sine(440.0, device_sr, block_len, amp=0.5, phase_offset=i * block_len)
        out = engine.process_block(chunk, device_sr=device_sr)
        assert out.shape == (block_len,)
        assert np.all(np.isfinite(out))
        assert float(np.max(np.abs(out))) <= 1.0
        outputs.append(out)

    # After warmup (blocks 2..5), output should carry real energy (not silence)
    steady = np.concatenate(outputs[2:])
    rms = float(np.sqrt(np.mean(steady ** 2)))
    assert rms > 0.15


def test_list_audio_devices_detects_vbcable_and_filters_loopback(monkeypatch):
    import sounddevice as sd

    fake_hostapis = [
        {"name": "MME", "devices": [0, 1, 2, 3], "default_input_device": 0, "default_output_device": 2},
        {"name": "Windows WASAPI", "devices": [4, 5, 6, 7, 8], "default_input_device": 4, "default_output_device": 6},
        {"name": "Windows WDM-KS", "devices": [9, 10], "default_input_device": 9, "default_output_device": 10},
    ]
    fake_devices = [
        {"name": "Realtek Mic", "hostapi": 0, "max_input_channels": 2, "max_output_channels": 0, "default_samplerate": 44100.0},
        {"name": "CABLE Output (VB-Audio Virtual ", "hostapi": 0, "max_input_channels": 16, "max_output_channels": 0, "default_samplerate": 44100.0},
        {"name": "Speakers", "hostapi": 0, "max_input_channels": 0, "max_output_channels": 2, "default_samplerate": 44100.0},
        {"name": "CABLE Input (VB-Audio Virtual C", "hostapi": 0, "max_input_channels": 0, "max_output_channels": 16, "default_samplerate": 44100.0},
        # WASAPI
        {"name": "外部麦克风 (Realtek(R) Audio)", "hostapi": 1, "max_input_channels": 2, "max_output_channels": 0, "default_samplerate": 48000.0},
        {"name": "CABLE Output (VB-Audio Virtual Cable)", "hostapi": 1, "max_input_channels": 2, "max_output_channels": 0, "default_samplerate": 48000.0},
        {"name": "耳机 (Realtek(R) Audio)", "hostapi": 1, "max_input_channels": 0, "max_output_channels": 2, "default_samplerate": 48000.0},
        {"name": "CABLE In 16ch (VB-Audio Virtual Cable)", "hostapi": 1, "max_input_channels": 0, "max_output_channels": 2, "default_samplerate": 48000.0},
        {"name": "CABLE Input (VB-Audio Virtual Cable)", "hostapi": 1, "max_input_channels": 0, "max_output_channels": 2, "default_samplerate": 48000.0},
        # WDM-KS
        {"name": "Mic WDM", "hostapi": 2, "max_input_channels": 2, "max_output_channels": 0, "default_samplerate": 48000.0},
        {"name": "Out WDM", "hostapi": 2, "max_input_channels": 0, "max_output_channels": 2, "default_samplerate": 48000.0},
    ]

    monkeypatch.setattr(sd, "query_hostapis", lambda: fake_hostapis)
    monkeypatch.setattr(sd, "query_devices", lambda: fake_devices)

    res = list_audio_devices()

    assert set(res.keys()) == {"inputs", "outputs", "default_input", "default_output"}
    # Should prefer WASAPI and filter out CABLE Output loopback from inputs
    input_ids = [d["id"] for d in res["inputs"]]
    assert input_ids == [4]
    assert all(not d["is_cable_output"] for d in res["inputs"])
    assert res["default_input"] == 4

    # Outputs should flag standard CABLE Input (id=8), NOT CABLE In 16ch (id=7)
    out_by_id = {d["id"]: d for d in res["outputs"]}
    assert set(out_by_id.keys()) == {6, 7, 8}
    assert out_by_id[8]["is_cable_input"] is True
    assert out_by_id[7]["is_cable_input"] is False
    assert res["default_output"] == 8


def test_warm_role_swap_and_nonfatal_monitor_failure(monkeypatch):
    import sounddevice as sd

    backend = DummyVCBackend(sample_rate=40000)
    engine = SOLAStreamEngine(backend, params=VCParams(threshold_db=-60.0))

    class FakeStream:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.started = False
            self.closed = False

        def start(self):
            self.started = True

        def stop(self):
            self.started = False

        def close(self):
            self.closed = True

    def failing_output_stream(**kwargs):
        raise RuntimeError("Headphone disconnected")

    monkeypatch.setattr(sd, "Stream", FakeStream)
    monkeypatch.setattr(sd, "OutputStream", failing_output_stream)
    monkeypatch.setattr(sd, "query_devices", lambda dev_id=None: {"default_samplerate": 48000.0})

    # Monitor open failure must NOT abort primary stream
    engine.start(input_device=24, output_device=21, monitor_enabled=True, monitor_device=17, monitor_gain=0.7)
    assert engine._primary_stream is not None
    assert engine._monitor_stream is None
    assert engine.last_monitor_error is not None

    # Warm role swap to a different sample rate (22050 Hz Seed-VC) keeps exact output length
    engine.swap_backend_role({"id": "seed_role", "sample_rate": 22050}, device="cuda")
    assert backend.unloaded == 1
    assert backend.sample_rate == 22050
    sig = _sine(440.0, 48000, 7680, amp=0.4)
    out = engine.process_block(sig, device_sr=48000)
    assert out.shape == (7680,)
    assert np.all(np.isfinite(out))

    engine.stop()


def test_start_closes_stream_on_start_failure_before_fallback(monkeypatch):
    import sounddevice as sd

    backend = DummyVCBackend(sample_rate=40000)
    engine = SOLAStreamEngine(backend, params=VCParams(threshold_db=-60.0))

    created_primary: list = []
    created_monitor: list = []

    class FakePrimaryStream:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.closed = False
            self.started = False
            created_primary.append(self)

        def start(self):
            if self.kwargs["samplerate"] == 40000:
                raise RuntimeError("WASAPI unsupported rate 40000")
            self.started = True

        def stop(self):
            self.started = False

        def close(self):
            self.closed = True

    class FakeMonitorStream:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.closed = False
            created_monitor.append(self)

        def start(self):
            raise RuntimeError("Monitor start failed")

        def stop(self):
            pass

        def close(self):
            self.closed = True

    monkeypatch.setattr(sd, "Stream", FakePrimaryStream)
    monkeypatch.setattr(sd, "OutputStream", FakeMonitorStream)
    monkeypatch.setattr(sd, "query_devices", lambda dev_id=None: {"default_samplerate": 48000.0})

    engine.start(input_device=24, output_device=21, monitor_enabled=True, monitor_device=17, monitor_gain=0.8)

    # First attempt at 40000 Hz failed in start() and MUST have been closed before fallback to 48000 Hz
    assert len(created_primary) == 2
    assert created_primary[0].kwargs["samplerate"] == 40000
    assert created_primary[0].closed is True
    assert created_primary[1].kwargs["samplerate"] == 48000
    assert created_primary[1].started is True
    assert created_primary[1].closed is False

    # Monitor buffer was already sized for 48000 Hz (~24000 samples) before stream.start()
    assert engine.monitor_buffer.capacity == 24000

    # Monitor streams that failed in start() across fallback candidates MUST all be closed cleanly
    assert [s.kwargs["samplerate"] for s in created_monitor] == [48000, 44100]
    assert all(s.closed for s in created_monitor)
    assert engine._monitor_stream is None

    engine.stop()


def test_mute_and_bypass_clear_stale_sola_buffer():
    class SwitchableBackend:
        def __init__(self, sample_rate: int = 48000):
            self.sample_rate = sample_rate
            self.value = 0.8

        def load(self, role: dict, device: str = "cuda") -> None:
            pass

        def convert_chunk(
            self, audio: np.ndarray, sr: int, params: VCParams, return_length: int
        ) -> np.ndarray:
            return np.full(return_length, self.value, dtype=np.float32)

        def unload(self) -> None:
            pass

    backend = SwitchableBackend(sample_rate=48000)
    params = VCParams(threshold_db=-60.0, block_time=0.05, crossfade_time=0.02, extra_time=0.1)
    engine = SOLAStreamEngine(backend, params=params)
    block_len = int(round(48000 * params.block_time))
    sig = _sine(440.0, 48000, block_len, amp=0.5)

    # Active block populates _sola_buffer with ~0.8 tail
    _ = engine.process_block(sig, device_sr=48000)
    assert float(np.max(np.abs(engine._sola_buffer))) > 0.5
    assert engine.current_state() == "running"

    # Mute clears stale SOLA buffer
    engine.set_mute(True)
    assert engine.current_state() == "muted"
    muted_out = engine.process_block(sig, device_sr=48000)
    assert np.allclose(muted_out, 0.0, atol=1e-7)
    assert np.allclose(engine._sola_buffer, 0.0, atol=1e-7)

    # Resuming after mute must NOT leak pre-mute 0.8 tail into zero-output block
    backend.value = 0.0
    engine.set_mute(False)
    resumed = engine.process_block(sig, device_sr=48000)
    assert np.allclose(resumed, 0.0, atol=1e-6), f"Stale SOLA tail leaked: max={np.max(np.abs(resumed))}"

    # Repeat for bypass -> active
    backend.value = 0.7
    _ = engine.process_block(sig, device_sr=48000)
    assert float(np.max(np.abs(engine._sola_buffer))) > 0.5
    engine.set_bypass(True)
    assert engine.current_state() == "bypass"
    _ = engine.process_block(sig, device_sr=48000)
    assert np.allclose(engine._sola_buffer, 0.0, atol=1e-7)

    backend.value = 0.0
    engine.set_bypass(False)
    resumed_after_bypass = engine.process_block(sig, device_sr=48000)
    assert np.allclose(resumed_after_bypass, 0.0, atol=1e-6)


def test_monitor_stream_fallback_stereo_and_resampling(monkeypatch):
    import sounddevice as sd

    backend = DummyVCBackend(sample_rate=48000)
    engine = SOLAStreamEngine(backend, params=VCParams(threshold_db=-60.0))

    created_primary: list = []
    created_monitor: list = []

    class FakePrimaryStream:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.started = False
            self.closed = False
            created_primary.append(self)

        def start(self):
            self.started = True

        def stop(self):
            self.started = False

        def close(self):
            self.closed = True

    class FakeMonitorStream:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.started = False
            self.closed = False
            created_monitor.append(self)

        def start(self):
            if self.kwargs["samplerate"] == 48000:
                raise RuntimeError("WASAPI monitor 48k rejected")
            self.started = True

        def stop(self):
            self.started = False

        def close(self):
            self.closed = True

    def fake_query_devices(dev_id=None, kind=None):
        if dev_id == 17:
            return {"default_samplerate": 44100.0, "max_output_channels": 2}
        return {"default_samplerate": 48000.0, "max_output_channels": 2}

    monkeypatch.setattr(sd, "Stream", FakePrimaryStream)
    monkeypatch.setattr(sd, "OutputStream", FakeMonitorStream)
    monkeypatch.setattr(sd, "query_devices", fake_query_devices)

    engine.start(
        input_device=24,
        output_device=21,
        monitor_enabled=True,
        monitor_device=17,
        monitor_gain=0.5,
    )

    assert len(created_primary) == 1
    assert created_primary[0].kwargs["channels"] == (1, 2)
    assert engine._active_sr == 48000

    # Monitor rejected 48000 Hz, closed failed stream, and fell back to device default 44100 Hz stereo
    assert [s.kwargs["samplerate"] for s in created_monitor] == [48000, 44100]
    assert created_monitor[0].closed is True
    assert created_monitor[1].started is True
    assert created_monitor[1].kwargs["channels"] == 2
    assert engine._monitor_sr == 44100
    assert engine._monitor_channels == 2
    assert engine.last_monitor_error is None

    # Primary callback broadcasts mono output cleanly to stereo (frames, 2)
    prim_cb = created_primary[0].kwargs["callback"]
    sig = _sine(440.0, 48000, 4800, amp=0.5)
    prim_out = np.zeros((4800, 2), dtype=np.float32)
    prim_cb(sig[:, None], prim_out, 4800, None, None)
    assert np.allclose(prim_out[:, 0], prim_out[:, 1])

    # Monitor buffer received resampled 48000 -> 44100 audio (~4410 samples) and broadcasts to stereo
    expected_mon_len = int(round(4800 * 44100 / 48000))
    assert engine.monitor_buffer._size == expected_mon_len
    mon_cb = created_monitor[1].kwargs["callback"]
    mon_out = np.zeros((expected_mon_len, 2), dtype=np.float32)
    mon_cb(mon_out, expected_mon_len, None, None)
    assert np.all(np.isfinite(mon_out))
    assert np.allclose(mon_out[:, 0], mon_out[:, 1])
    assert float(np.max(np.abs(mon_out))) > 0.05

    engine.stop()


def test_noise_gate_hangover_prevents_tail_clipping():
    backend = DummyVCBackend(sample_rate=48000)
    params = VCParams(threshold_db=-45.0, block_time=0.16, crossfade_time=0.04, extra_time=0.5)
    snapshots: list[TelemetrySnapshot] = []
    engine = SOLAStreamEngine(backend, params=params, on_telemetry=snapshots.append)

    block_len = int(round(48000 * params.block_time))
    voice = _sine(300.0, 48000, block_len, amp=0.3)
    silence = np.zeros(block_len, dtype=np.float32)

    # Voice opens gate and arms 400ms hangover
    engine.process_block(voice, device_sr=48000)
    assert backend.calls == 1
    assert snapshots[-1].state == "running"

    # Brief silences stay active while 400ms hangover drains (400 -> 240 -> 80 -> 0ms)
    for expected_calls in (2, 3, 4):
        engine.process_block(silence, device_sr=48000)
        assert backend.calls == expected_calls
        assert snapshots[-1].state == "running"

    # Subsequent silence cleanly gates and skips inference
    engine.process_block(silence, device_sr=48000)
    assert backend.calls == 4
    assert snapshots[-1].state == "gated"


def test_monitor_ring_buffer_prefill_waits_before_draining():
    buf = MonitorRingBuffer(capacity_samples=16, prefill_samples=4)
    buf.push(np.array([1.0, 2.0, 3.0], dtype=np.float32))
    # Below prefill threshold: returns silence without draining
    assert np.array_equal(buf.pop(2), np.zeros(2, dtype=np.float32))
    # Reaching prefill threshold primes playback
    buf.push(np.array([4.0], dtype=np.float32))
    assert np.array_equal(buf.pop(4), np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32))
    # Underrun re-arms prefill
    assert np.array_equal(buf.pop(2), np.zeros(2, dtype=np.float32))
    buf.push(np.array([5.0, 6.0], dtype=np.float32))
    assert np.array_equal(buf.pop(2), np.zeros(2, dtype=np.float32))


def test_noise_gate_opens_on_late_block_onset():
    backend = DummyVCBackend(sample_rate=48000)
    params = VCParams(threshold_db=-35.0, block_time=0.20, crossfade_time=0.04, extra_time=0.5)
    snapshots: list[TelemetrySnapshot] = []
    engine = SOLAStreamEngine(backend, params=params, on_telemetry=snapshots.append)

    # 175ms silence followed by a 25ms onset at -31 dB (whole-block RMS ~ -40 dB < -35 dB)
    sr = 48000
    block_len = int(round(sr * params.block_time))
    onset_len = int(round(sr * 0.025))
    block = np.zeros(block_len, dtype=np.float32)
    block[-onset_len:] = _sine(300.0, sr, onset_len, amp=0.04)

    engine.process_block(block, device_sr=sr)
    assert backend.calls == 1
    assert snapshots[-1].state == "running"




