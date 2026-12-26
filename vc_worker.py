"""Isolated real-time voice conversion worker (sounddevice + GPU inference in one process).

CLI:
    python vc_worker.py --engine {rvc|seedvc|vc63|vc} [--lock-path PATH] [--dry-run]

All protocol frames are JSON lines written to the original stdout (redirected immediately
so library prints go to stderr and never corrupt JSON framing).
"""
from __future__ import annotations

import argparse
import ctypes
import dataclasses
import json
import math
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

# Save protocol stdout and redirect sys.stdout -> sys.stderr before heavy imports
_PROTO_OUT = sys.stdout
sys.stdout = sys.stderr

import numpy as np

import coordinator
from vc_engine.base import TelemetrySnapshot, VCParams
from vc_engine.stream import SOLAStreamEngine


class _DryRunBackend:
    """Lightweight echo backend for --dry-run tests without GPU or audio hardware."""

    supports_warm_swap: bool = True

    def __init__(self, sample_rate: int = 48000) -> None:
        self.sample_rate: int = int(sample_rate)
        self.role: dict[str, Any] = {}

    def load(self, role: dict, device: str = "cuda") -> None:
        self.role = dict(role or {})
        if "sample_rate" in self.role and self.role["sample_rate"]:
            self.sample_rate = int(self.role["sample_rate"])

    def convert_chunk(
        self, audio: np.ndarray, sr: int, params: VCParams, return_length: int
    ) -> np.ndarray:
        tail = (
            audio[-return_length:]
            if len(audio) >= return_length
            else np.pad(audio, (return_length - len(audio), 0))
        )
        return tail.astype(np.float32, copy=False)

    def unload(self) -> None:
        self.role = {}


def _create_backend(engine: str, dry_run: bool):
    if dry_run:
        return _DryRunBackend()
    if engine == "rvc":
        from vc_engine.rvc_backend import RVCBackend

        return RVCBackend()
    if engine == "seedvc":
        from vc_engine.seedvc_backend import SeedVCBackend

        return SeedVCBackend()
    if engine in ("vc63", "vc"):
        from vc_engine.ddsp_backend import DDSPBackend

        return DDSPBackend(variant=engine)
    raise ValueError(f"不支持的实时变声引擎：{engine}")


class _WorkerSession:
    def __init__(self, engine_name: str, lock_path: Path, dry_run: bool) -> None:
        self.engine_name = engine_name
        self.lock_path = Path(lock_path)
        self.dry_run = bool(dry_run)

        self._out_lock = threading.Lock()
        self._gpu_lock: coordinator.GpuLock | None = None
        self._backend: Any = None
        self._stream_engine: SOLAStreamEngine | None = None
        self._device: str = "cuda"

        self._dry_stop = threading.Event()
        self._dry_thread: threading.Thread | None = None

        self._last_tel_ts: float = 0.0
        self._last_tel_state: str = ""
        self._tel_interval: float = 1.0 / 28.0  # ~28 Hz

    def emit(self, payload: dict[str, Any]) -> None:
        line = json.dumps(payload, ensure_ascii=False) + "\n"
        with self._out_lock:
            try:
                _PROTO_OUT.write(line)
                _PROTO_OUT.flush()
            except OSError:
                pass

    def _on_telemetry(self, snap: TelemetrySnapshot) -> None:
        now = time.monotonic()
        if snap.state == self._last_tel_state and (now - self._last_tel_ts) < self._tel_interval:
            return
        self._last_tel_ts = now
        self._last_tel_state = snap.state
        data = snap.to_dict()
        data["ok"] = True
        data["event"] = "telemetry"
        self.emit(data)

    def _acquire_lock(self) -> None:
        if self._gpu_lock is None:
            lock = coordinator.GpuLock(self.lock_path)
            lock.acquire()
            self._gpu_lock = lock

    def _release_lock(self) -> None:
        lock = self._gpu_lock
        self._gpu_lock = None
        if lock is not None:
            lock.release()

    def _stop_dry_loop(self) -> None:
        self._dry_stop.set()
        t = self._dry_thread
        self._dry_thread = None
        if t is not None and t.is_alive():
            t.join(timeout=1.5)

    def _start_dry_loop(self, stream_engine: SOLAStreamEngine) -> None:
        self._dry_stop.clear()
        sr = 48000
        block_len = 1920  # 40 ms @ 48 kHz (~25 Hz)
        phase = 0

        def _loop() -> None:
            nonlocal phase
            while not self._dry_stop.is_set():
                idx = np.arange(phase, phase + block_len, dtype=np.float64)
                phase += block_len
                sig = (0.25 * np.sin(2.0 * math.pi * 220.0 * idx / sr)).astype(np.float32)
                try:
                    stream_engine.process_block(sig, device_sr=sr)
                except Exception as exc:
                    print(f"[vc_worker dry-run] process_block error: {exc}", file=sys.stderr, flush=True)
                self._dry_stop.wait(0.04)

        self._dry_thread = threading.Thread(target=_loop, daemon=True)
        self._dry_thread.start()

    def stop_session(self, emit_state: bool = True) -> None:
        self._stop_dry_loop()
        eng = self._stream_engine
        self._stream_engine = None
        if eng is not None:
            try:
                eng.stop()
            except Exception as exc:
                print(f"[vc_worker] stream stop error: {exc}", file=sys.stderr, flush=True)
        backend = self._backend
        self._backend = None
        if backend is not None:
            try:
                backend.unload()
            except Exception as exc:
                print(f"[vc_worker] backend unload error: {exc}", file=sys.stderr, flush=True)
        self._release_lock()
        if emit_state:
            self.emit({"ok": True, "event": "state", "state": "idle"})

    def _effective_state(self) -> str:
        eng = self._stream_engine
        return "idle" if eng is None else eng.current_state()

    def handle_command(self, msg: dict[str, Any]) -> bool:
        """Handle one JSON command. Returns False when worker should exit."""
        cmd = msg.get("cmd")
        if cmd == "start":
            self.stop_session(emit_state=False)
            try:
                self._acquire_lock()
                role = msg.get("role") or {}
                params = VCParams.from_dict(msg.get("params"))
                audio_cfg = msg.get("audio") or {}
                device = str(msg.get("device") or "cuda")
                self._device = device

                backend = _create_backend(self.engine_name, self.dry_run)
                backend.load(role, device=device)
                # Warm up pitch extractor + CUDA kernels before opening the audio stream
                # so the first spoken phrase never stalls the real-time callback.
                if not self.dry_run:
                    try:
                        w_sr = int(backend.sample_rate)
                        w_ret = max(1, int(round((params.block_time + params.crossfade_time + 0.01) * w_sr)))
                        w_len = max(w_ret, int(round((params.extra_time + params.block_time + params.crossfade_time + 0.01) * w_sr)))
                        backend.convert_chunk(np.zeros(w_len, dtype=np.float32), w_sr, params, w_ret)
                    except Exception as exc:
                        print(f"[vc_worker] warmup warning: {exc}", file=sys.stderr, flush=True)
                stream_engine = SOLAStreamEngine(
                    backend,
                    params=params,
                    on_telemetry=self._on_telemetry,
                )
                self._backend = backend
                self._stream_engine = stream_engine
                self._last_tel_ts = 0.0
                self._last_tel_state = ""

                if self.dry_run:
                    self._start_dry_loop(stream_engine)
                else:
                    stream_engine.start(
                        input_device=audio_cfg.get("input_device"),
                        output_device=audio_cfg.get("output_device"),
                        monitor_enabled=bool(audio_cfg.get("monitor_enabled", False)),
                        monitor_device=audio_cfg.get("monitor_device"),
                        monitor_gain=float(audio_cfg.get("monitor_gain", 0.8)),
                    )

                start_ev: dict[str, Any] = {
                    "ok": True,
                    "event": "state",
                    "state": "running",
                    "sample_rate": int(backend.sample_rate),
                }
                if stream_engine.last_monitor_error:
                    start_ev["monitor_error"] = stream_engine.last_monitor_error
                self.emit(start_ev)
            except Exception as exc:
                self.stop_session(emit_state=False)
                self.emit({"ok": False, "event": "error", "error": str(exc)})
            return True

        if cmd == "switch_role":
            if self._stream_engine is None or self._backend is None:
                self.emit({"ok": False, "event": "error", "error": "实时变声尚未启动。"})
                return True
            try:
                role = msg.get("role") or {}
                raw_params = msg.get("params")
                if isinstance(raw_params, dict):
                    merged = dataclasses.asdict(self._stream_engine.params)
                    merged.update(raw_params)
                    self._stream_engine.set_params(VCParams.from_dict(merged))
                self._stream_engine.swap_backend_role(role, device=self._device)
                self.emit(
                    {
                        "ok": True,
                        "event": "state",
                        "state": self._effective_state(),
                        "sample_rate": int(self._backend.sample_rate),
                    }
                )
            except Exception as exc:
                self.emit({"ok": False, "event": "error", "error": str(exc)})
            return True

        if cmd == "set_params":
            if self._stream_engine is None:
                self.emit({"ok": False, "event": "error", "error": "实时变声尚未启动。"})
                return True
            try:
                raw_params = msg.get("params") or {}
                merged = dataclasses.asdict(self._stream_engine.params)
                if isinstance(raw_params, dict):
                    merged.update(raw_params)
                self._stream_engine.set_params(VCParams.from_dict(merged))
                self.emit({"ok": True, "event": "params_updated"})
            except Exception as exc:
                self.emit({"ok": False, "event": "error", "error": str(exc)})
            return True

        if cmd == "set_bypass":
            if self._stream_engine is None:
                self.emit({"ok": False, "event": "error", "error": "实时变声尚未启动。"})
                return True
            self._stream_engine.set_bypass(bool(msg.get("enabled", False)))
            self.emit({"ok": True, "event": "state", "state": self._effective_state()})
            return True

        if cmd == "set_mute":
            if self._stream_engine is None:
                self.emit({"ok": False, "event": "error", "error": "实时变声尚未启动。"})
                return True
            self._stream_engine.set_mute(bool(msg.get("enabled", False)))
            self.emit({"ok": True, "event": "state", "state": self._effective_state()})
            return True

        if cmd == "set_monitor":
            if self._stream_engine is None:
                self.emit({"ok": False, "event": "error", "error": "实时变声尚未启动。"})
                return True
            self._stream_engine.set_monitor(
                bool(msg.get("enabled", False)),
                device=msg.get("device"),
                gain=float(msg.get("gain", 0.8)),
            )
            mon_ev: dict[str, Any] = {"ok": True, "event": "monitor_updated"}
            if self._stream_engine.last_monitor_error:
                mon_ev["monitor_error"] = self._stream_engine.last_monitor_error
            self.emit(mon_ev)
            return True

        if cmd == "stop":
            self.stop_session(emit_state=True)
            return True

        if cmd == "quit":
            self.stop_session(emit_state=False)
            self.emit({"ok": True, "event": "bye"})
            return False

        self.emit({"ok": False, "event": "error", "error": f"未知命令：{cmd}"})
        return True


def _start_parent_watchdog(session: _WorkerSession) -> None:
    """Exit immediately and release GpuLock if the parent/launcher process dies (Windows)."""
    if sys.platform != "win32":
        return
    ppid = os.getppid()
    if not ppid or ppid <= 0:
        return
    from ctypes import wintypes

    SYNCHRONIZE = 0x00100000
    INFINITE = 0xFFFFFFFF
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel32.WaitForSingleObject.restype = wintypes.DWORD
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL

    handle = kernel32.OpenProcess(SYNCHRONIZE, False, int(ppid))
    if not handle:
        return

    def _watch() -> None:
        try:
            kernel32.WaitForSingleObject(handle, INFINITE)
        finally:
            kernel32.CloseHandle(handle)
        try:
            session._release_lock()
        except Exception:
            pass
        finally:
            os._exit(1)

    threading.Thread(target=_watch, daemon=True).start()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="VoiceStudio isolated live VC worker")
    parser.add_argument(
        "--engine",
        required=True,
        choices=("rvc", "seedvc", "vc63", "vc"),
        help="Voice conversion backend engine",
    )
    parser.add_argument(
        "--lock-path",
        default=str(coordinator.LOCK_FILE),
        help="Path to shared GPU lock file",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run with dummy echo backend and synthetic telemetry loop (no GPU/audio hardware)",
    )
    args = parser.parse_args(argv)

    session = _WorkerSession(
        engine_name=args.engine,
        lock_path=Path(args.lock_path),
        dry_run=bool(args.dry_run),
    )
    _start_parent_watchdog(session)
    session.emit({"ok": True, "event": "ready", "engine": args.engine, "pid": os.getpid()})

    try:
        for raw in sys.stdin:
            line = raw.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError as exc:
                session.emit({"ok": False, "event": "error", "error": f"无效 JSON：{exc}"})
                continue
            if not isinstance(msg, dict):
                session.emit({"ok": False, "event": "error", "error": "命令必须为 JSON 对象。"})
                continue
            if not session.handle_command(msg):
                break
    except KeyboardInterrupt:
        pass
    finally:
        session.stop_session(emit_state=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
