"""Shared GPU mutex, cross-process resident PID eviction, and output catalog for Desktop & Web UIs."""
import json
import msvcrt
import os
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
import psutil
import soundfile as sf

import roles

ROOT = roles.ROOT
OUT = ROOT / "output"
LOG = ROOT / "logs/last.log"
LOCK_FILE = ROOT / "logs/gpu.lock"
RESIDENT_FILE = ROOT / "logs/resident.json"
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

_LOCAL_GUARD = threading.Lock()
_LOCAL_LOCKS: dict[str, threading.Lock] = {}


class BusyError(RuntimeError):
    """Raised when another voice synthesis/conversion task already holds the GPU lock."""


def _thread_lock_for(path: Path) -> threading.Lock:
    key = str(path.resolve()).lower()
    with _LOCAL_GUARD:
        lock = _LOCAL_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _LOCAL_LOCKS[key] = lock
        return lock


class GpuLock:
    """Non-blocking atomic intra-process and cross-process file lock on Windows."""
    def __init__(self, path: Path = LOCK_FILE):
        self.path = Path(path)
        self._tlock = _thread_lock_for(self.path)
        self._fh = None
        self._held_thread = False

    def acquire(self):
        if not self._tlock.acquire(blocking=False):
            raise BusyError("已有语音任务正在运行，请等待当前任务完成后再试。")
        self._held_thread = True
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(str(self.path), os.O_RDWR | os.O_CREAT, 0o666)
            fh = os.fdopen(fd, "r+b")
            fh.seek(0)
            try:
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                fh.close()
                raise BusyError("已有语音任务正在运行，请等待当前任务完成后再试。")
            self._fh = fh
            return self
        except BaseException:
            self._held_thread = False
            self._tlock.release()
            raise

    def release(self):
        fh = self._fh
        self._fh = None
        if fh is not None:
            try:
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
            except OSError:
                pass
            try:
                fh.close()
            except OSError:
                pass
        if self._held_thread:
            self._held_thread = False
            self._tlock.release()

    def __enter__(self):
        return self.acquire()

    def __exit__(self, exc_type, exc, tb):
        self.release()
        return False


def register_resident_pid(pid: int, slot: str, reg_path: Path = RESIDENT_FILE) -> None:
    """Record the active resident inference worker PID + create_time so sibling UIs can evict it cleanly."""
    try:
        ctime = psutil.Process(pid).create_time()
    except psutil.Error:
        return
    reg_path = Path(reg_path)
    reg_path.parent.mkdir(parents=True, exist_ok=True)
    entries = []
    try:
        raw = json.loads(reg_path.read_text(encoding="utf8"))
        if isinstance(raw, list):
            entries = [e for e in raw if isinstance(e, dict) and e.get("pid") != pid]
    except (OSError, ValueError, TypeError):
        pass
    entries.append({"pid": int(pid), "create_time": float(ctime), "slot": str(slot)})
    with tempfile.NamedTemporaryFile("w", dir=reg_path.parent, delete=False, encoding="utf8") as f:
        json.dump(entries[-8:], f)
    Path(f.name).replace(reg_path)


def evict_other_residents(keep_pids: set[int] | None = None, reg_path: Path = RESIDENT_FILE) -> None:
    """Terminate any idle resident inference worker processes not in keep_pids (call under GpuLock)."""
    keep = set(keep_pids or ())
    reg_path = Path(reg_path)
    try:
        entries = json.loads(reg_path.read_text(encoding="utf8"))
    except (OSError, ValueError, TypeError):
        return
    if not isinstance(entries, list):
        return
    remaining = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        pid = entry.get("pid")
        ctime = entry.get("create_time")
        if not isinstance(pid, int) or not isinstance(ctime, (int, float)):
            continue
        if pid in keep:
            remaining.append(entry)
            continue
        try:
            proc = psutil.Process(pid)
            if abs(proc.create_time() - float(ctime)) < 2.0 and proc.is_running():
                proc.terminate()
                try:
                    proc.wait(timeout=2.5)
                except psutil.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=1.0)
        except psutil.Error:
            pass
    try:
        with tempfile.NamedTemporaryFile("w", dir=reg_path.parent, delete=False, encoding="utf8") as f:
            json.dump(remaining, f)
        Path(f.name).replace(reg_path)
    except OSError:
        pass


def build_bert_env() -> dict:
    return dict(os.environ, PYTHONNOUSERSITE="1", PYTHONPATH="", PYTHONHOME="", PYTHONUTF8="1")


def build_gsv5_env() -> dict:
    py_path = os.pathsep.join([
        str(roles.GSV5_DEPS),
        str(roles.GSV5_ROOT),
        str(roles.GSV5_ROOT / "GPT_SoVITS"),
    ])
    return dict(
        os.environ,
        PYTHONNOUSERSITE="1",
        PYTHONUTF8="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        PYTHONPATH=py_path,
    )


class JsonlWorker:
    """Resident JSON-lines stdin/stdout subprocess worker with background reader and timeouts."""
    def __init__(
        self,
        cmd: list[str],
        cwd: Path,
        env: dict | None = None,
        log_path: Path = LOG,
        slot: str = "worker",
        reg_path: Path = RESIDENT_FILE,
        startup_timeout: float = 60.0,
        request_timeout: float = 180.0,
    ):
        self.cmd = [str(c) for c in cmd]
        self.cwd = Path(cwd)
        self.env = env
        self.log_path = Path(log_path)
        self.slot = slot
        self.reg_path = Path(reg_path)
        self.startup_timeout = startup_timeout
        self.request_timeout = request_timeout
        self.proc: subprocess.Popen | None = None
        self._log_fh = None
        self._inbox: queue.Queue = queue.Queue()
        self._io_lock = threading.Lock()

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def _reader_loop(self, proc: subprocess.Popen, inbox: queue.Queue) -> None:
        try:
            assert proc.stdout is not None
            for raw in proc.stdout:
                line = raw.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(msg, dict):
                    inbox.put(msg)
        finally:
            inbox.put({"ok": False, "event": "eof", "error": "常驻推理进程已退出，请查看日志详情。"})

    def start(self) -> bool:
        if self.alive():
            return False
        self.stop()
        self._inbox = queue.Queue()
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_fh = self.log_path.open("wb")
        try:
            self.proc = subprocess.Popen(
                self.cmd,
                cwd=self.cwd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self._log_fh,
                text=True,
                encoding="utf8",
                bufsize=1,
                creationflags=CREATE_NO_WINDOW,
                env=self.env,
            )
            threading.Thread(target=self._reader_loop, args=(self.proc, self._inbox), daemon=True).start()
            msg = self._inbox.get(timeout=self.startup_timeout)
            if not msg.get("ok"):
                self.stop()
                raise RuntimeError(msg.get("error") or "常驻推理进程启动失败，请点击「日志」查看详情。")
            register_resident_pid(self.proc.pid, self.slot, self.reg_path)
            return True
        except queue.Empty:
            self.stop()
            raise RuntimeError("常驻推理进程启动超时，请查看运行日志。")
        except BaseException:
            self.stop()
            raise

    def request(self, payload: dict) -> dict:
        with self._io_lock:
            self.start()
            assert self.proc is not None and self.proc.stdin is not None
            try:
                self.proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
                self.proc.stdin.flush()
            except OSError as exc:
                self.stop()
                return {"ok": False, "error": f"推理管道写入失败：{exc}"}
            while True:
                try:
                    msg = self._inbox.get(timeout=self.request_timeout)
                except queue.Empty:
                    self.stop()
                    return {"ok": False, "error": "推理任务超时，已自动终止并回收进程。"}
                if msg.get("event") == "ready":
                    continue
                if msg.get("event") == "eof":
                    self.stop()
                return msg

    def stop(self) -> None:
        proc = self.proc
        self.proc = None
        if proc is not None:
            try:
                if proc.poll() is None and proc.stdin is not None:
                    proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                    proc.stdin.flush()
                    proc.wait(timeout=1.5)
            except Exception:
                pass
            if proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=2.0)
                except Exception:
                    try:
                        proc.kill()
                        proc.wait(timeout=1.0)
                    except OSError:
                        pass
        if self._log_fh is not None:
            try:
                self._log_fh.close()
            except OSError:
                pass
            self._log_fh = None


class StudioCoordinator:
    """Coordinates mutually exclusive GPU workers, one-shot engine jobs, and output history."""
    def __init__(
        self,
        workers: dict[str, JsonlWorker] | None = None,
        lock_path: Path = LOCK_FILE,
        out_dir: Path = OUT,
        log_path: Path = LOG,
        reg_path: Path | None = None,
    ):
        self.lock_path = Path(lock_path)
        self.out_dir = Path(out_dir)
        self.log_path = Path(log_path)
        self.reg_path = Path(reg_path) if reg_path is not None else (self.lock_path.parent / "resident.json")
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        if workers is None:
            workers = {
                "bert": JsonlWorker(
                    [str(roles.BERT / "runtime/python/python.exe"), "-X", "utf8", "-u", str(ROOT / "bert_voice.py"), "--serve"],
                    cwd=roles.BERT,
                    env=build_bert_env(),
                    log_path=self.log_path,
                    slot="bert",
                    reg_path=self.reg_path,
                ),
                "gsv5": JsonlWorker(
                    [sys.executable, "-X", "utf8", "-u", str(ROOT / "gsv5_voice.py"), "--serve"],
                    cwd=roles.GSV5_ROOT,
                    env=build_gsv5_env(),
                    log_path=self.log_path,
                    slot="gsv5",
                    reg_path=self.reg_path,
                ),
            }
        self.workers = workers

    def active_resident(self) -> str | None:
        for name, worker in self.workers.items():
            if worker.alive():
                return name
        return None

    def activate_slot(self, slot: str) -> JsonlWorker:
        for name, worker in self.workers.items():
            if name != slot and worker.alive():
                worker.stop()
        worker = self.workers[slot]
        proc = getattr(worker, "proc", None)
        keep = {proc.pid} if (worker.alive() and proc is not None) else set()
        evict_other_residents(keep_pids=keep, reg_path=self.reg_path)
        worker.start()
        proc = getattr(worker, "proc", None)
        if proc is not None:
            register_resident_pid(proc.pid, slot, self.reg_path)
        return worker

    def _stop_all_residents(self) -> None:
        for worker in self.workers.values():
            if worker.alive():
                worker.stop()
        evict_other_residents(keep_pids=set(), reg_path=self.reg_path)

    def release_vram(self) -> None:
        with GpuLock(self.lock_path):
            self._stop_all_residents()

    def synth_bert(self, role: dict, text: str, lang_label: str, params: dict, target: Path) -> dict:
        with GpuLock(self.lock_path):
            worker = self.activate_slot("bert")
            payload = {
                "cmd": "synth",
                "target": str(target),
                "text": text,
                "language": roles.LANGS[lang_label],
                "checkpoint": str(role["checkpoint"]),
                "reference": str(role.get("reference", "")),
                "speaker_id": int(params.get("speaker_id", 0)),
                "exclude_languages": list(params.get("exclude_languages") or []) if lang_label == "自动混读" else [],
                "length_scale": float(params.get("length_scale", 1.0)),
                "noise_scale": float(params.get("noise_scale", 0.6)),
                "noise_scale_w": float(params.get("noise_scale_w", 0.8)),
                "sdp_ratio": float(params.get("sdp_ratio", 0.5)),
                "sentence_pause": float(params.get("sentence_pause", 0.2)),
                "clause_pause": float(params.get("clause_pause", 0.1)),
                "seed": params.get("seed"),
            }
            res = worker.request(payload)
            if not res.get("ok"):
                raise RuntimeError(res.get("error") or "BertVITS2pp 生成失败，请查看运行日志。")
            if params.get("quality_b"):
                from quality_b import enhance
                enhance(target)
            return res

    def synth_gsv5(self, role: dict, text: str, lang_label: str, params: dict, target: Path) -> dict:
        with GpuLock(self.lock_path):
            worker = self.activate_slot("gsv5")
            payload = {
                "cmd": "synth",
                "target": str(target),
                "text": text,
                "text_lang": roles.GSV5_LANGS[lang_label],
                "gpt": str(role["gpt"]),
                "sovits": str(role["sovits"]),
                "reference": str(role["reference"]),
                "prompt": role["prompt"],
                "prompt_lang": roles.GSV5_REF_LANGS[role["language"]],
                "speed_factor": float(params.get("speed_factor", 1.0)),
                "sample_steps": int(params.get("sample_steps", 32)),
                "temperature": float(params.get("temperature", 1.0)),
                "top_k": int(params.get("top_k", 15)),
            }
            res = worker.request(payload)
            if not res.get("ok"):
                raise RuntimeError(res.get("error") or "GPT-SoVITS v5 生成失败，请查看运行日志。")
            return res

    def run_engine_job(
        self,
        mode: str,
        role_kind: str,
        role_name: str,
        extra_args: list[str],
        stdin_text: str = "",
        on_progress=None,
    ) -> None:
        with GpuLock(self.lock_path):
            self._stop_all_residents()
            cmd = [sys.executable, "-X", "utf8", "-u", str(ROOT / "engine.py"), mode, *[str(a) for a in extra_args]]
            env = dict(os.environ, PYTHONUTF8="1", STUDIO_ROLES_LIB=str(roles.LIB), **{f"STUDIO_{role_kind.upper()}": role_name})
            if role_kind == "tts":
                env.pop("STUDIO_BERT", None)
            elif role_kind in ("vc", "vc63", "rvc", "seedvc"):
                target_key = f"STUDIO_{role_kind.upper()}"
                for other in ("STUDIO_VC", "STUDIO_VC63", "STUDIO_RVC", "STUDIO_SEEDVC"):
                    if other != target_key:
                        env.pop(other, None)
            with self.log_path.open("wb") as log_fh:
                proc = subprocess.Popen(
                    cmd,
                    cwd=ROOT,
                    stdin=subprocess.PIPE,
                    stdout=log_fh,
                    stderr=log_fh,
                    creationflags=CREATE_NO_WINDOW,
                    env=env,
                )
                assert proc.stdin is not None
                if stdin_text:
                    proc.stdin.write(stdin_text.encode("utf-8"))
                proc.stdin.close()

                while proc.poll() is None:
                    if on_progress is not None:
                        try:
                            tail = self.log_path.read_bytes()[-1000:].decode("utf8", "ignore")
                        except OSError:
                            tail = ""
                        if "正在转换音色" in tail:
                            on_progress("正在转换音色，请稍候…", None)
                        elif "分离伴奏" in tail:
                            seg = tail.rsplit("分离伴奏", 1)[1].splitlines()[0].strip()
                            m = re.search(r"(\d+)\s*%", seg)
                            pct = int(m.group(1)) if m else None
                            on_progress(f"正在分离伴奏 {pct}%" if pct is not None else f"正在分离伴奏 {seg}", pct)
                    time.sleep(0.4)

            if proc.returncode != 0:
                try:
                    err_tail = self.log_path.read_text("utf8", "replace").strip().splitlines()
                    hint = err_tail[-1][:180] if err_tail else "请查看运行日志。"
                except OSError:
                    hint = "请查看运行日志。"
                raise RuntimeError(f"任务执行失败：{hint}")

    def list_outputs(self, limit: int = 40) -> list[dict]:
        if not self.out_dir.is_dir():
            return []
        files = []
        for p in self.out_dir.glob("*.wav"):
            try:
                st = p.stat()
                files.append((st.st_mtime, st.st_size, p))
            except OSError:
                continue
        files.sort(key=lambda item: item[0], reverse=True)
        result = []
        for mtime, size, p in files[:limit]:
            try:
                info = sf.info(p)
                dur = round(float(info.duration), 2)
                sr = int(info.samplerate)
            except Exception:
                dur = 0.0
                sr = 0
            result.append({
                "name": p.name,
                "size": size,
                "mtime": round(mtime, 2),
                "duration": dur,
                "sample_rate": sr,
            })
        return result


def _serialize_role(role: dict) -> dict:
    """Convert Path values in role dicts to strings for JSON-lines IPC."""
    return {str(k): (str(v) if isinstance(v, Path) else v) for k, v in (role or {}).items()}


class LiveVcController:
    """Manages an isolated vc_worker.py subprocess for live real-time voice conversion."""

    def __init__(self, coord: StudioCoordinator, *, dry_run: bool = False):
        self.coord = coord
        self.dry_run = bool(dry_run)
        self._proc: subprocess.Popen | None = None
        self._worker_pid: int | None = None
        self._engine: str | None = None
        self._events: queue.Queue = queue.Queue()
        self._log_fh = None
        self._io_lock = threading.Lock()
        self._ready_event = threading.Event()
        self._ready_error: str | None = None

    def alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def active_engine(self) -> str | None:
        return self._engine if self.alive() else None

    def poll_events(self) -> list[dict]:
        items: list[dict] = []
        while True:
            try:
                items.append(self._events.get_nowait())
            except queue.Empty:
                break
        return items

    def _reader_loop(
        self,
        proc: subprocess.Popen,
        events: queue.Queue,
        ready_ev: threading.Event,
    ) -> None:
        try:
            assert proc.stdout is not None
            for raw in proc.stdout:
                line = raw.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(msg, dict):
                    events.put(msg)
                    if msg.get("event") == "ready" and not ready_ev.is_set():
                        pid = msg.get("pid")
                        if isinstance(pid, int):
                            self._worker_pid = pid
                        if not msg.get("ok", True):
                            self._ready_error = msg.get("error") or "实时变声进程启动失败。"
                        ready_ev.set()
        finally:
            if not ready_ev.is_set():
                self._ready_error = "实时变声进程意外退出，请查看运行日志。"
                ready_ev.set()
            events.put({"ok": False, "event": "eof", "state": "stopped"})

    def _send(self, payload: dict) -> None:
        with self._io_lock:
            proc = self._proc
            if proc is None or proc.poll() is not None or proc.stdin is None:
                raise RuntimeError("实时变声进程未运行。")
            try:
                proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
                proc.stdin.flush()
            except OSError as exc:
                raise RuntimeError(f"实时变声控制管道写入失败：{exc}") from exc

    def start(
        self,
        engine: str,
        role: dict,
        params: dict,
        audio_cfg: dict,
        device: str = "cuda",
    ) -> None:
        self.stop()
        # Acquire GpuLock briefly to evict only idle residents; fails fast with BusyError if a sibling job is active
        with GpuLock(self.coord.lock_path):
            self.coord._stop_all_residents()

        self._events = queue.Queue()
        self._ready_event = threading.Event()
        self._ready_error = None

        cmd = [
            sys.executable,
            "-X",
            "utf8",
            "-u",
            str(ROOT / "vc_worker.py"),
            "--engine",
            str(engine),
            "--lock-path",
            str(self.coord.lock_path),
        ]
        if self.dry_run:
            cmd.append("--dry-run")

        env = dict(os.environ, PYTHONUTF8="1", STUDIO_ROLES_LIB=str(roles.LIB))
        self.coord.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_fh = self.coord.log_path.open("wb")
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=ROOT,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self._log_fh,
                text=True,
                encoding="utf8",
                bufsize=1,
                creationflags=CREATE_NO_WINDOW,
                env=env,
            )
            self._proc = proc
            self._engine = str(engine)
            threading.Thread(
                target=self._reader_loop,
                args=(proc, self._events, self._ready_event),
                daemon=True,
            ).start()

            if not self._ready_event.wait(timeout=15.0):
                self.stop()
                raise RuntimeError("实时变声进程启动超时，请查看运行日志。")
            if self._ready_error:
                err = self._ready_error
                self.stop()
                raise RuntimeError(err)

            self._send(
                {
                    "cmd": "start",
                    "role": _serialize_role(role),
                    "params": dict(params or {}),
                    "audio": dict(audio_cfg or {}),
                    "device": str(device),
                }
            )
        except BaseException:
            self.stop()
            raise

    def switch_role(self, role: dict, params: dict | None = None) -> None:
        payload: dict = {"cmd": "switch_role", "role": _serialize_role(role)}
        if params is not None:
            payload["params"] = dict(params)
        self._send(payload)

    def update_params(self, params: dict) -> None:
        self._send({"cmd": "set_params", "params": dict(params or {})})

    def set_bypass(self, enabled: bool) -> None:
        self._send({"cmd": "set_bypass", "enabled": bool(enabled)})

    def set_mute(self, enabled: bool) -> None:
        self._send({"cmd": "set_mute", "enabled": bool(enabled)})

    def set_monitor(self, enabled: bool, device=None, gain: float = 0.8) -> None:
        self._send(
            {
                "cmd": "set_monitor",
                "enabled": bool(enabled),
                "device": device,
                "gain": float(gain),
            }
        )

    def stop(self) -> None:
        proc = self._proc
        worker_pid = self._worker_pid
        self._proc = None
        self._worker_pid = None
        self._engine = None
        if proc is not None:
            children: list[psutil.Process] = []
            try:
                children = psutil.Process(proc.pid).children(recursive=True)
            except psutil.Error:
                pass
            try:
                if proc.poll() is None and proc.stdin is not None:
                    proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                    proc.stdin.flush()
                    proc.stdin.close()
                    proc.wait(timeout=2.5)
            except Exception:
                pass
            if proc.poll() is None:
                for p in children:
                    try:
                        p.terminate()
                    except psutil.Error:
                        pass
                try:
                    proc.terminate()
                    proc.wait(timeout=1.5)
                except Exception:
                    for p in children:
                        try:
                            p.kill()
                        except psutil.Error:
                            pass
                    try:
                        proc.kill()
                        proc.wait(timeout=1.0)
                    except OSError:
                        pass
        if worker_pid is not None:
            try:
                wp = psutil.Process(worker_pid)
                if wp.is_running():
                    wp.terminate()
                    try:
                        wp.wait(timeout=1.5)
                    except psutil.TimeoutExpired:
                        wp.kill()
                        wp.wait(timeout=1.0)
            except psutil.Error:
                pass
        if self._log_fh is not None:
            try:
                self._log_fh.close()
            except OSError:
                pass
            self._log_fh = None
