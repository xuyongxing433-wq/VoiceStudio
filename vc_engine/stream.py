"""Unified real-time SOLA streaming engine and non-blocking monitor ring buffer."""
from __future__ import annotations

import logging
import math
import threading
import time
from typing import Callable

import numpy as np
import sounddevice as sd
from scipy.signal import resample_poly

from .base import TelemetrySnapshot, VCBackend, VCParams

logger = logging.getLogger(__name__)


def _rms_db(audio: np.ndarray) -> float:
    if audio.size == 0:
        return -90.0
    rms = float(np.sqrt(np.mean(audio.astype(np.float64, copy=False) ** 2)))
    if rms <= 1e-9:
        return -90.0
    return max(-90.0, min(0.0, 20.0 * math.log10(rms)))


def _gate_trigger_db(audio: np.ndarray, sr: int) -> float:
    """Max 20ms-frame RMS in dB so a speech onset late in a block still opens the gate."""
    n = audio.size
    if n == 0:
        return -90.0
    frame = max(1, int(round(0.020 * sr)))
    if n <= frame:
        return _rms_db(audio)
    usable = (n // frame) * frame
    frames = audio[:usable].astype(np.float64, copy=False).reshape(-1, frame)
    peak_power = float(np.max(np.mean(frames * frames, axis=1)))
    if usable < n:
        tail = audio[usable:].astype(np.float64, copy=False)
        peak_power = max(peak_power, float(np.mean(tail * tail)))
    if peak_power <= 1e-18:
        return -90.0
    return max(-90.0, min(0.0, 10.0 * math.log10(peak_power)))


def _resample_exact(
    audio: np.ndarray, src_sr: int, dst_sr: int, target_len: int
) -> np.ndarray:
    """Resample 1D float32 audio from src_sr to dst_sr with exact target_len."""
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if target_len <= 0:
        return np.zeros(0, dtype=np.float32)
    if src_sr == dst_sr:
        out = arr
    elif arr.size == 0:
        out = np.zeros(target_len, dtype=np.float32)
    else:
        g = math.gcd(int(src_sr), int(dst_sr))
        up = int(dst_sr) // g
        down = int(src_sr) // g
        out = resample_poly(arr, up, down, padtype="line").astype(np.float32, copy=False)

    if len(out) > target_len:
        out = out[:target_len]
    elif len(out) < target_len:
        out = np.pad(out, (0, target_len - len(out)), mode="constant")

    if not np.all(np.isfinite(out)):
        out = np.nan_to_num(out, copy=True, nan=0.0, posinf=0.0, neginf=0.0)
    return out.astype(np.float32, copy=False)


class MonitorRingBuffer:
    """Thread-safe circular float32 buffer that never blocks; drops oldest on overflow."""

    def __init__(self, capacity_samples: int, prefill_samples: int = 0):
        self.capacity = max(1, int(capacity_samples))
        self.prefill = max(0, min(self.capacity // 2, int(prefill_samples)))
        self._buf = np.zeros(self.capacity, dtype=np.float32)
        self._read_idx = 0
        self._write_idx = 0
        self._size = 0
        self._primed = self.prefill == 0
        self._lock = threading.Lock()

    def push(self, samples: np.ndarray) -> None:
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        n = len(arr)
        if n == 0:
            return
        with self._lock:
            cap = self.capacity
            if n >= cap:
                self._buf[:] = arr[-cap:]
                self._read_idx = 0
                self._write_idx = 0
                self._size = cap
                self._primed = True
                return

            overflow = self._size + n - cap
            if overflow > 0:
                self._read_idx = (self._read_idx + overflow) % cap
                self._size -= overflow

            first = min(n, cap - self._write_idx)
            self._buf[self._write_idx : self._write_idx + first] = arr[:first]
            rem = n - first
            if rem > 0:
                self._buf[:rem] = arr[first:]
            self._write_idx = (self._write_idx + n) % cap
            self._size += n
            if not self._primed and self._size >= self.prefill:
                self._primed = True

    def pop(self, count: int) -> np.ndarray:
        n = max(0, int(count))
        out = np.zeros(n, dtype=np.float32)
        if n == 0:
            return out
        with self._lock:
            if not self._primed:
                return out
            take = min(n, self._size)
            if take == 0:
                if self.prefill > 0:
                    self._primed = False
                return out
            cap = self.capacity
            first = min(take, cap - self._read_idx)
            out[:first] = self._buf[self._read_idx : self._read_idx + first]
            rem = take - first
            if rem > 0:
                out[first:take] = self._buf[:rem]
            self._read_idx = (self._read_idx + take) % cap
            self._size -= take
            if take < n and self.prefill > 0:
                self._primed = False
        return out

    def clear(self) -> None:
        with self._lock:
            self._read_idx = 0
            self._write_idx = 0
            self._size = 0
            self._primed = self.prefill == 0


def _query_output_device_caps(device: int | None) -> tuple[int | None, int]:
    """Return (default_samplerate_or_none, clamped_output_channels in 1..2)."""
    dev_sr: int | None = None
    out_ch = 1
    try:
        info = sd.query_devices(device) if device is not None else sd.query_devices(kind="output")
        if isinstance(info, dict):
            raw_sr = info.get("default_samplerate")
            if raw_sr:
                dev_sr = int(round(float(raw_sr)))
            raw_ch = info.get("max_output_channels")
            if raw_ch is not None:
                out_ch = max(1, min(2, int(raw_ch)))
    except Exception:
        pass
    return dev_sr, out_ch


class SOLAStreamEngine:
    """Unified real-time VC streaming engine with SOLA overlap-add and async monitor."""

    def __init__(
        self,
        backend: VCBackend,
        params: VCParams | None = None,
        on_telemetry: Callable[[TelemetrySnapshot], None] | None = None,
    ):
        self.backend = backend
        self.params = params if params is not None else VCParams()
        self.on_telemetry = on_telemetry

        self._state_lock = threading.Lock()
        self._backend_lock = threading.Lock()

        self._bypass = False
        self._muted = False
        self._swapping = False
        self._running = False
        self._clear_sola = False

        self._monitor_enabled = False
        self._monitor_device: int | None = None
        self._monitor_gain = 0.8
        # ~0.5s buffer at 48kHz; drops oldest if monitor output lags
        self.monitor_buffer = MonitorRingBuffer(capacity_samples=24000)
        self.last_monitor_error: str | None = None

        self._xruns = 0
        self.telemetry = TelemetrySnapshot()

        self._primary_stream: sd.Stream | None = None
        self._monitor_stream: sd.OutputStream | None = None
        self._monitor_stream_device: int | None = None
        self._active_sr: int = int(backend.sample_rate)
        self._monitor_sr: int = self._active_sr
        self._monitor_channels: int = 1

        # SOLA & rolling buffers (lazily sized to engine_sr & block_frame)
        self._buf_cfg: tuple[int, int, int, int] | None = None
        self._rolling_input = np.zeros(0, dtype=np.float32)
        self._sola_buffer = np.zeros(0, dtype=np.float32)
        self._fade_in = np.zeros(0, dtype=np.float32)
        self._fade_out = np.zeros(0, dtype=np.float32)
        self._gate_hold_s: float = 0.0
        self._was_gated: bool = True

    def _reset_buffers(self) -> None:
        self._buf_cfg = None
        self._rolling_input = np.zeros(0, dtype=np.float32)
        self._sola_buffer = np.zeros(0, dtype=np.float32)
        self._fade_in = np.zeros(0, dtype=np.float32)
        self._fade_out = np.zeros(0, dtype=np.float32)
        self._gate_hold_s = 0.0
        self._was_gated = True

    def _ensure_buffers(
        self, engine_sr: int, block_frame: int, params: VCParams
    ) -> tuple[int, int]:
        crossfade_frame = max(
            1, min(block_frame, int(round(max(0.005, params.crossfade_time) * engine_sr)))
        )
        sola_search_frame = max(1, int(round(0.010 * engine_sr)))
        extra_frame = max(0, int(round(max(0.0, params.extra_time) * engine_sr)))
        cfg = (engine_sr, block_frame, crossfade_frame, extra_frame)

        if self._buf_cfg != cfg:
            rolling_len = extra_frame + crossfade_frame + sola_search_frame + block_frame
            new_rolling = np.zeros(rolling_len, dtype=np.float32)
            if self._rolling_input.size > 0:
                keep = min(len(self._rolling_input), rolling_len)
                new_rolling[-keep:] = self._rolling_input[-keep:]
            self._rolling_input = new_rolling
            self._sola_buffer = np.zeros(crossfade_frame, dtype=np.float32)
            t = np.linspace(0.0, math.pi / 2.0, crossfade_frame, dtype=np.float32)
            self._fade_in = (np.sin(t) ** 2).astype(np.float32)
            self._fade_out = (1.0 - self._fade_in).astype(np.float32)
            self._buf_cfg = cfg

        return crossfade_frame, sola_search_frame

    def _emit_telemetry(
        self,
        input_db: float,
        output_db: float,
        infer_ms: float,
        block_ms: float,
        state: str,
    ) -> None:
        snap = TelemetrySnapshot(
            input_db=round(float(input_db), 2),
            output_db=round(float(output_db), 2),
            infer_ms=round(float(infer_ms), 2),
            block_ms=round(float(block_ms), 2),
            xruns=int(self._xruns),
            state=state,
        )
        self.telemetry = snap
        cb = self.on_telemetry
        if cb is not None:
            try:
                cb(snap)
            except Exception:
                logger.exception("on_telemetry callback failed")

    def current_state(self) -> str:
        """Return the current logical engine state under _state_lock."""
        with self._state_lock:
            if self._muted:
                return "muted"
            if self._bypass:
                return "bypass"
            return "running"

    def _push_monitor(
        self,
        audio: np.ndarray,
        enabled: bool,
        gain: float,
        src_sr: int | None = None,
    ) -> None:
        if not enabled:
            return
        samples = (audio * float(gain)).astype(np.float32, copy=False)
        active_sr = int(src_sr) if src_sr is not None else int(self._active_sr)
        mon_sr = int(self._monitor_sr)
        if mon_sr > 0 and active_sr > 0 and mon_sr != active_sr and samples.size > 0:
            target_len = max(1, int(round(len(samples) * mon_sr / float(active_sr))))
            samples = _resample_exact(samples, active_sr, mon_sr, target_len)
        self.monitor_buffer.push(samples)

    def process_block(self, indata: np.ndarray, device_sr: int) -> np.ndarray:
        """Process one audio block at device_sr and return exact same length 1D float32."""
        arr = np.asarray(indata, dtype=np.float32)
        if arr.ndim == 2:
            mono = arr[:, 0] if arr.shape[1] == 1 else np.mean(arr, axis=1, dtype=np.float32)
        else:
            mono = arr.reshape(-1)

        n_in = len(mono)
        if n_in == 0:
            return np.zeros(0, dtype=np.float32)

        block_ms = (n_in / float(device_sr)) * 1000.0
        input_db = _rms_db(mono)

        with self._state_lock:
            params = self.params
            muted = self._muted
            bypass = self._bypass
            swapping = self._swapping
            mon_enabled = self._monitor_enabled
            mon_gain = self._monitor_gain

        if muted or swapping:
            if muted and self._backend_lock.acquire(blocking=False):
                try:
                    if self._sola_buffer.size > 0:
                        self._sola_buffer.fill(0.0)
                finally:
                    self._backend_lock.release()
            out = np.zeros(n_in, dtype=np.float32)
            self._push_monitor(out, mon_enabled, mon_gain, src_sr=device_sr)
            self._emit_telemetry(
                input_db, -90.0, 0.0, block_ms, "muted" if muted else "swapping"
            )
            return out

        if bypass:
            if self._backend_lock.acquire(blocking=False):
                try:
                    if self._sola_buffer.size > 0:
                        self._sola_buffer.fill(0.0)
                finally:
                    self._backend_lock.release()
            out = np.clip(mono.copy(), -1.0, 1.0)
            self._push_monitor(out, mon_enabled, mon_gain, src_sr=device_sr)
            self._emit_telemetry(input_db, _rms_db(out), 0.0, block_ms, "bypass")
            return out

        # Acquire backend lock without blocking real-time callback during warm swaps
        if not self._backend_lock.acquire(blocking=False):
            out = np.zeros(n_in, dtype=np.float32)
            self._push_monitor(out, mon_enabled, mon_gain, src_sr=device_sr)
            self._emit_telemetry(input_db, -90.0, 0.0, block_ms, "swapping")
            return out

        try:
            engine_sr = int(self.backend.sample_rate)
            block_frame = max(1, int(round(n_in * engine_sr / float(device_sr))))
            crossfade_frame, sola_search_frame = self._ensure_buffers(
                engine_sr, block_frame, params
            )
            with self._state_lock:
                clear_sola = self._clear_sola
                self._clear_sola = False
            if clear_sola and self._sola_buffer.size > 0:
                self._sola_buffer.fill(0.0)

            eng_in = _resample_exact(mono, device_sr, engine_sr, block_frame)
            self._rolling_input[:-block_frame] = self._rolling_input[block_frame:]
            self._rolling_input[-block_frame:] = eng_in

            # RMS Noise Gate with 20ms onset trigger + 400ms hangover so leading syllables/tails are not clipped
            block_sec = n_in / float(device_sr)
            gate_db = _gate_trigger_db(mono, device_sr)
            if gate_db >= params.threshold_db:
                self._gate_hold_s = 0.40
            elif self._gate_hold_s > 0.0:
                self._gate_hold_s = max(0.0, self._gate_hold_s - block_sec)
            else:
                self._was_gated = True
                eng_out = np.zeros(block_frame, dtype=np.float32)
                eng_out[:crossfade_frame] = self._sola_buffer * self._fade_out
                self._sola_buffer.fill(0.0)
                out = np.clip(
                    _resample_exact(eng_out, engine_sr, device_sr, n_in), -1.0, 1.0
                )
                self._push_monitor(out, mon_enabled, mon_gain, src_sr=device_sr)
                self._emit_telemetry(input_db, _rms_db(out), 0.0, block_ms, "gated")
                return out

            return_length = block_frame + crossfade_frame + sola_search_frame
            t0 = time.perf_counter()
            raw = self.backend.convert_chunk(
                self._rolling_input.copy(), engine_sr, params, return_length
            )
            infer_ms = (time.perf_counter() - t0) * 1000.0

            raw_arr = np.asarray(raw, dtype=np.float32).reshape(-1)
            if not np.all(np.isfinite(raw_arr)):
                raw_arr = np.nan_to_num(raw_arr, copy=True, nan=0.0, posinf=0.0, neginf=0.0)
            if len(raw_arr) > return_length:
                raw_arr = raw_arr[-return_length:]
            elif len(raw_arr) < return_length:
                raw_arr = np.pad(raw_arr, (0, return_length - len(raw_arr)), mode="constant")

            if self._was_gated:
                # Fresh onset after silence: preserve exact SOLA timeline, use 4ms ramp instead of 40ms fade-in
                self._was_gated = False
                eng_out = raw_arr[:block_frame].copy()
                ramp_n = min(len(eng_out), max(1, int(round(0.004 * engine_sr))))
                eng_out[:ramp_n] *= np.linspace(0.0, 1.0, ramp_n, dtype=np.float32)
                self._sola_buffer[:] = raw_arr[block_frame : block_frame + crossfade_frame]
            else:
                # 10 ms SOLA cross-correlation alignment
                search_region = raw_arr[: crossfade_frame + sola_search_frame]
                cor_nom = np.correlate(search_region, self._sola_buffer, mode="valid")
                sq = search_region.astype(np.float64, copy=False) ** 2
                csum = np.concatenate(([0.0], np.cumsum(sq)))
                win_energy = csum[crossfade_frame:] - csum[:-crossfade_frame]
                cor_den = np.sqrt(np.maximum(win_energy, 0.0) + 1e-8)
                sola_offset = int(np.argmax(cor_nom / cor_den))

                aligned = raw_arr[sola_offset:]
                eng_out = aligned[:block_frame].copy()
                eng_out[:crossfade_frame] = (
                    aligned[:crossfade_frame] * self._fade_in
                    + self._sola_buffer * self._fade_out
                )
                self._sola_buffer[:] = aligned[block_frame : block_frame + crossfade_frame]

            out = np.clip(
                _resample_exact(eng_out, engine_sr, device_sr, n_in), -1.0, 1.0
            )
            self._push_monitor(out, mon_enabled, mon_gain, src_sr=device_sr)
            self._emit_telemetry(input_db, _rms_db(out), infer_ms, block_ms, "running")
            return out
        finally:
            self._backend_lock.release()

    def _close_monitor_stream(self) -> None:
        stream = self._monitor_stream
        self._monitor_stream = None
        self._monitor_stream_device = None
        if stream is not None:
            try:
                stream.stop()
            except Exception:
                pass
            try:
                stream.close()
            except Exception:
                pass

    def _open_monitor_stream(self, device: int | None, sr: int) -> None:
        self._close_monitor_stream()
        if device is None:
            self.last_monitor_error = None
            return
        self.monitor_buffer.clear()

        dev_sr, out_ch = _query_output_device_caps(device)
        candidate_rates: list[int] = []
        for rate in (sr, dev_sr, 48000, 44100):
            if rate is not None and int(rate) > 0 and int(rate) not in candidate_rates:
                candidate_rates.append(int(rate))

        def _monitor_cb(outdata, frames, time_info, status):
            samples = self.monitor_buffer.pop(frames)
            outdata[:] = samples[:, None]

        last_err: Exception | None = None
        for mon_sr in candidate_rates:
            stream: sd.OutputStream | None = None
            try:
                stream = sd.OutputStream(
                    device=device,
                    samplerate=mon_sr,
                    channels=out_ch,
                    dtype="float32",
                    callback=_monitor_cb,
                )
                stream.start()
                with self._state_lock:
                    self._monitor_sr = mon_sr
                    self._monitor_channels = out_ch
                self._monitor_stream = stream
                self._monitor_stream_device = device
                self.last_monitor_error = None
                return
            except Exception as exc:
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass
                last_err = exc
                logger.info(
                    "Monitor stream failed at %d Hz (device=%s, ch=%d): %s",
                    mon_sr,
                    device,
                    out_ch,
                    exc,
                )

        # Non-fatal: primary CABLE Input stream must keep running
        with self._state_lock:
            self._monitor_sr = int(sr)
            self._monitor_channels = out_ch
        self.last_monitor_error = str(last_err) if last_err is not None else "Unknown monitor stream error"
        logger.warning("Failed to open monitor output stream (device=%s): %s", device, last_err)
        self._monitor_stream = None

    def start(
        self,
        input_device: int | None,
        output_device: int | None,
        monitor_enabled: bool = False,
        monitor_device: int | None = None,
        monitor_gain: float = 0.8,
    ) -> None:
        """Start primary audio stream (with SR fallback) and optional monitor stream."""
        self.stop()
        self._reset_buffers()
        self._xruns = 0
        self.monitor_buffer.clear()

        with self._state_lock:
            self._monitor_enabled = bool(monitor_enabled)
            self._monitor_device = monitor_device
            self._monitor_gain = float(monitor_gain)
            params = self.params

        candidate_rates: list[int] = [int(self.backend.sample_rate)]
        for dev_id in (output_device, input_device):
            if dev_id is not None:
                try:
                    info = sd.query_devices(dev_id)
                    dev_sr = int(round(float(info["default_samplerate"])))
                    if dev_sr not in candidate_rates:
                        candidate_rates.append(dev_sr)
                except Exception:
                    pass
        if 48000 not in candidate_rates:
            candidate_rates.append(48000)

        _, primary_out_ch = _query_output_device_caps(output_device)
        last_err: Exception | None = None
        opened_stream: sd.Stream | None = None
        active_sr = candidate_rates[0]

        for sr in candidate_rates:
            blocksize = max(1, int(round(params.block_time * sr)))

            def _make_cb(sample_rate: int):
                def _primary_cb(indata, outdata, frames, time_info, status):
                    if status:
                        self._xruns += 1
                    try:
                        out = self.process_block(indata, sample_rate)
                        if len(out) != frames:
                            fixed = np.zeros(frames, dtype=np.float32)
                            n = min(frames, len(out))
                            fixed[:n] = out[:n]
                            out = fixed
                        outdata[:] = out[:, None]
                    except Exception:
                        logger.exception("Primary audio callback error")
                        outdata.fill(0.0)

                return _primary_cb

            stream: sd.Stream | None = None
            try:
                # Size monitor ring buffer with jitter prefill so async monitor output does not underrun between blocks
                mon_cap = max(4096, sr // 2)
                mon_prefill = min(mon_cap // 3, max(1024, int(round(max(0.06, params.block_time * 0.5) * sr))))
                self.monitor_buffer = MonitorRingBuffer(capacity_samples=mon_cap, prefill_samples=mon_prefill)
                stream = sd.Stream(
                    device=(input_device, output_device),
                    samplerate=sr,
                    blocksize=blocksize,
                    channels=(1, primary_out_ch),
                    dtype="float32",
                    callback=_make_cb(sr),
                )
                stream.start()
                opened_stream = stream
                active_sr = sr
                break
            except Exception as exc:
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass
                last_err = exc
                logger.info("Primary stream failed at %d Hz (%s), trying fallback", sr, exc)

        if opened_stream is None:
            raise RuntimeError(f"Failed to open primary audio stream: {last_err}")

        self._primary_stream = opened_stream
        self._active_sr = active_sr
        with self._state_lock:
            self._monitor_sr = active_sr
        self._running = True
        self.last_monitor_error = None

        if monitor_enabled and monitor_device is not None:
            self._open_monitor_stream(monitor_device, active_sr)

    def stop(self) -> None:
        self._running = False
        self._close_monitor_stream()
        stream = self._primary_stream
        self._primary_stream = None
        if stream is not None:
            try:
                stream.stop()
            except Exception:
                pass
            try:
                stream.close()
            except Exception:
                pass
        self.monitor_buffer.clear()
        self.telemetry = TelemetrySnapshot(state="idle", xruns=self._xruns)

    def set_params(self, params: VCParams) -> None:
        with self._state_lock:
            self.params = params

    def set_bypass(self, on: bool) -> None:
        with self._state_lock:
            self._bypass = bool(on)
            if self._bypass:
                self._clear_sola = True

    def set_mute(self, on: bool) -> None:
        with self._state_lock:
            self._muted = bool(on)
            if self._muted:
                self._clear_sola = True

    def set_monitor(
        self, enabled: bool, device: int | None = None, gain: float = 0.8
    ) -> None:
        with self._state_lock:
            self._monitor_enabled = bool(enabled)
            if device is not None or not enabled:
                self._monitor_device = device
            self._monitor_gain = float(gain)
            target_dev = self._monitor_device
            is_running = self._running
            sr = self._active_sr

        if not is_running:
            return
        if enabled and target_dev is not None:
            if self._monitor_stream is None or self._monitor_stream_device != target_dev:
                self._open_monitor_stream(target_dev, sr)
        else:
            self._close_monitor_stream()
            self.monitor_buffer.clear()
            self.last_monitor_error = None

    def swap_backend_role(self, role: dict, device: str = "cuda") -> None:
        """Thread-safe warm role swap: outputs silence briefly without tearing down streams."""
        with self._state_lock:
            self._swapping = True
        try:
            with self._backend_lock:
                # Warm-capable backends (e.g. SeedVCBackend) keep base models resident on GPU
                if not (
                    getattr(self.backend, "supports_warm_swap", False)
                    or getattr(self.backend, "_base_loaded", False)
                ):
                    try:
                        self.backend.unload()
                    except Exception:
                        logger.exception("backend.unload() failed during warm swap")
                self.backend.load(role, device=device)
                # Warm up pitch extractor & CUDA kernels before releasing swap lock
                try:
                    w_sr = int(self.backend.sample_rate)
                    with self._state_lock:
                        p = self.params
                    w_ret = max(1, int(round((p.block_time + p.crossfade_time + 0.01) * w_sr)))
                    w_len = max(w_ret, int(round((p.extra_time + p.block_time + p.crossfade_time + 0.01) * w_sr)))
                    self.backend.convert_chunk(np.zeros(w_len, dtype=np.float32), w_sr, p, w_ret)
                except Exception:
                    logger.debug("Warmup after role swap skipped", exc_info=True)
                self._reset_buffers()
        finally:
            with self._state_lock:
                self._swapping = False
