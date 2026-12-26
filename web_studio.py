"""Local aiohttp Web Studio server for VoiceStudio (127.0.0.1:7865)."""
import argparse
import asyncio
from datetime import datetime
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time
from urllib.parse import urlparse
import uuid
import webbrowser

from aiohttp import web

import roles
from coordinator import BusyError, CREATE_NO_WINDOW, ROOT, StudioCoordinator

WEB_DIR = ROOT / "web"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 7865
MAX_AUDIO_BYTES = 250 * 1024 * 1024
MAX_MODEL_BYTES = 2048 * 1024 * 1024

ENGINE_LIST = [
    {"id": "gsv5", "label": "GPT-SoVITS v5", "badge": "新增", "languages": list(roles.GSV5_LANGS)},
    {"id": "bert", "label": "BertVITS2pp v1.1", "badge": "", "languages": list(roles.LANGS)},
    {"id": "tts", "label": "GPT-SoVITS v2", "badge": "", "languages": ["中文", "日文"]},
]


def _summarize_role(kind: str, r: dict) -> str:
    if kind == "gsv5":
        s_name = Path(r["sovits"]).name
        g_name = Path(r["gpt"]).name
        return f"GSV v5 · {s_name} + {g_name}"
    if kind == "bert":
        has_custom_ckpt = Path(r["checkpoint"]).resolve() != roles.BASE.resolve()
        if has_custom_ckpt and r.get("reference"):
            return f"BertVITS2pp · {Path(r['checkpoint']).name} + 参考音"
        if has_custom_ckpt:
            return f"BertVITS2pp · 专用权重 ({Path(r['checkpoint']).name})"
        return f"BertVITS2pp · 零样本参考 ({Path(r['reference']).name})"
    if kind == "tts":
        return f"GSV v2 · {r.get('language', '')}参考 · {Path(r['sovits']).name}"
    if kind == "vc63":
        return f"DDSP 6.3 · {Path(r['model']).name} (t={r.get('start', 0.0)})"
    return f"DDSP 6.1 · {Path(r['model']).name} (t={r.get('start', 0.7)})"


def _resolve_output_wav(out_dir: Path, name: str) -> Path | None:
    if not name or "/" in name or "\\" in name or ".." in name or not name.lower().endswith(".wav"):
        return None
    base = out_dir.resolve()
    candidate = (base / name).resolve()
    if candidate.parent != base or not candidate.is_file():
        return None
    return candidate


def _unique_output_path(out_dir: Path, prefix: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dest = out_dir / f"{prefix}_{stamp}.wav"
    idx = 2
    while dest.exists():
        dest = out_dir / f"{prefix}_{stamp}_{idx}.wav"
        idx += 1
    return dest


@web.middleware
async def _security_middleware(request: web.Request, handler):
    host_hdr = request.headers.get("Host", "")
    hostname = host_hdr.split(":", 1)[0].strip().lower()
    if hostname not in ("127.0.0.1", "localhost"):
        return web.json_response({"ok": False, "error": "仅允许本机回环地址访问。"}, status=403)

    if request.method not in ("GET", "HEAD", "OPTIONS"):
        if request.headers.get("Sec-Fetch-Site", "").lower() == "cross-site":
            return web.json_response({"ok": False, "error": "拒绝跨站请求。"}, status=403)
        origin = request.headers.get("Origin")
        if origin:
            parsed = urlparse(origin)
            req_port = request.url.port or 80
            orig_port = parsed.port or (443 if parsed.scheme == "https" else 80)
            if parsed.scheme != "http" or (parsed.hostname or "").lower() not in ("127.0.0.1", "localhost") or orig_port != req_port:
                return web.json_response({"ok": False, "error": "拒绝非本机源的跨站请求。"}, status=403)

    return await handler(request)


class TaskTracker:
    def __init__(self):
        self._lock = threading.Lock()
        self.state = {
            "busy": False,
            "job_id": "",
            "stage": "准备就绪",
            "progress": None,
            "ok": None,
            "error": None,
            "output": None,
        }

    def snapshot(self) -> dict:
        with self._lock:
            return dict(self.state)

    def start(self, stage: str) -> str:
        with self._lock:
            if self.state["busy"]:
                raise BusyError("已有语音任务正在运行，请等待当前任务完成后再试。")
            jid = uuid.uuid4().hex[:10]
            self.state = {
                "busy": True,
                "job_id": jid,
                "stage": stage,
                "progress": None,
                "ok": None,
                "error": None,
                "output": None,
            }
            return jid

    def update(self, jid: str, stage: str, progress: int | None = None) -> None:
        with self._lock:
            if self.state["job_id"] == jid:
                self.state["stage"] = stage
                self.state["progress"] = progress

    def finish(self, jid: str, ok: bool, stage: str, error: str | None = None, output: dict | None = None) -> None:
        with self._lock:
            if self.state["job_id"] == jid:
                self.state["busy"] = False
                self.state["ok"] = ok
                self.state["stage"] = stage
                self.state["progress"] = None
                self.state["error"] = error
                self.state["output"] = output


def create_app(coord: StudioCoordinator | None = None) -> web.Application:
    coordinator = coord if coord is not None else StudioCoordinator()
    tracker = TaskTracker()
    app = web.Application(middlewares=[_security_middleware], client_max_size=16 * 1024 * 1024)
    app["coordinator"] = coordinator
    app["tracker"] = tracker

    def build_catalogs() -> dict:
        cats = {}
        for kind in ("gsv5", "bert", "tts", "vc", "vc63"):
            items = []
            for name, r in roles.catalog(kind).items():
                ref = r.get("reference")
                items.append({
                    "name": name,
                    "avatar": name.removeprefix("参考音色 · ").strip()[:1] or "声",
                    "has_ref": bool(ref and Path(ref).is_file()),
                    "language": r.get("language", ""),
                    "summary": _summarize_role(kind, r),
                })
            cats[kind] = items
        return cats

    def build_selected(cats: dict) -> dict:
        sel = {"engine": roles.selected("engine"), "vc_engine": roles.selected("vc_engine")}
        if sel["engine"] not in ("gsv5", "bert", "tts"):
            sel["engine"] = "gsv5" if cats.get("gsv5") else "tts"
        if sel["vc_engine"] not in ("vc", "vc63"):
            sel["vc_engine"] = "vc"
        for kind in ("gsv5", "bert", "tts", "vc", "vc63"):
            names = [it["name"] for it in cats[kind]]
            cur = roles.selected(kind)
            sel[kind] = cur if cur in names else (names[0] if names else "")
        return sel

    async def handle_index(_request: web.Request) -> web.StreamResponse:
        return web.FileResponse(WEB_DIR / "index.html")

    async def handle_state(_request: web.Request) -> web.Response:
        cats = build_catalogs()
        return web.json_response({
            "ok": True,
            "engines": ENGINE_LIST,
            "catalogs": cats,
            "selected": build_selected(cats),
            "bert_params": roles.load_bert_params(),
            "gsv5_params": roles.load_gsv5_params(),
            "outputs": coordinator.list_outputs(40),
            "resident": coordinator.active_resident(),
            "task": tracker.snapshot(),
        })

    async def handle_task(_request: web.Request) -> web.Response:
        snap = tracker.snapshot()
        payload = {"ok": True, "task": snap, "resident": coordinator.active_resident()}
        if not snap["busy"]:
            payload["outputs"] = coordinator.list_outputs(40)
        return web.json_response(payload)

    async def handle_select(request: web.Request) -> web.Response:
        body = await request.json()
        kind = str(body.get("kind") or "")
        name = str(body.get("name") or "").strip()
        if kind == "engine":
            if name not in ("gsv5", "bert", "tts"):
                return web.json_response({"ok": False, "error": "未知配音引擎。"}, status=400)
        elif kind == "vc_engine":
            if name not in ("vc", "vc63"):
                return web.json_response({"ok": False, "error": "未知翻唱/变声引擎。"}, status=400)
        elif kind in ("gsv5", "bert", "tts", "vc", "vc63"):
            if name not in roles.catalog(kind):
                return web.json_response({"ok": False, "error": "角色不存在。"}, status=400)
        else:
            return web.json_response({"ok": False, "error": "无效的选择类型。"}, status=400)
        roles.remember(kind, name)
        return web.json_response({"ok": True})

    async def handle_params(request: web.Request) -> web.Response:
        body = await request.json()
        kind = body.get("kind")
        params = body.get("params")
        if not isinstance(params, dict):
            return web.json_response({"ok": False, "error": "参数格式错误。"}, status=400)
        try:
            if kind == "bert":
                roles.save_bert_params(params, strict=True)
            elif kind == "gsv5":
                roles.save_gsv5_params(params, strict=True)
            else:
                return web.json_response({"ok": False, "error": "未知引擎参数类型。"}, status=400)
        except ValueError as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)
        return web.json_response({"ok": True})

    async def handle_tts(request: web.Request) -> web.Response:
        import re
        body = await request.json()
        engine = str(body.get("engine") or "")
        role_name = str(body.get("role") or "").strip()
        language = str(body.get("language") or "中文").strip()
        text = str(body.get("text") or "").strip()
        params = body.get("params") if isinstance(body.get("params"), dict) else {}

        if engine not in ("gsv5", "bert", "tts"):
            return web.json_response({"ok": False, "error": "不支持的配音引擎。"}, status=400)
        role = roles.catalog(engine).get(role_name)
        if not role or any(isinstance(p, Path) and not p.is_file() for p in role.values()):
            return web.json_response({"ok": False, "error": "角色模型文件不完整，请重新选择或导入。"}, status=400)

        limit = 20000 if engine == "bert" else (2000 if engine == "gsv5" else 600)
        if not text or len(text) > limit:
            return web.json_response({"ok": False, "error": f"请输入 1 到 {limit} 字的台词。"}, status=400)
        if engine == "tts":
            if language not in ("中文", "日文"):
                return web.json_response({"ok": False, "error": "GPT-SoVITS v2 仅支持中文或日文。"}, status=400)
            if language == "中文" and re.search(r"[A-Za-z]", text):
                return web.json_response({"ok": False, "error": "GPT-SoVITS v2 中文模式请把英文字母改写为中文读音（或改用 v5 / Bert）。"}, status=400)
        elif engine == "gsv5" and language not in roles.GSV5_LANGS:
            return web.json_response({"ok": False, "error": "不支持的合成语种。"}, status=400)
        elif engine == "bert" and language not in roles.LANGS:
            return web.json_response({"ok": False, "error": "不支持的合成语种。"}, status=400)

        try:
            if engine == "gsv5":
                clean_params = roles.sanitize_gsv5_params(params, base=roles.load_gsv5_params(), strict=True)
            elif engine == "bert":
                save_candidate = dict(params)
                if "seed_text" in save_candidate:
                    save_candidate["seed"] = save_candidate["seed_text"]
                clean_params = roles.sanitize_bert_params(save_candidate, base=roles.load_bert_params(), strict=True)
                clean_params["seed"] = params.get("seed")
            else:
                clean_params = {}
        except ValueError as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)

        try:
            cold_msg = {
                "gsv5": "正在合成配音（首次加载 GPT-SoVITS v5 约需 20 秒，后续秒出）…",
                "bert": "正在合成配音（BertVITS2pp 常驻显存推理）…",
                "tts": "正在启动 GPT-SoVITS v2 生成配音…",
            }[engine]
            jid = tracker.start(cold_msg if coordinator.active_resident() != engine else "正在合成配音…")
        except BusyError as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=409)

        dest = _unique_output_path(coordinator.out_dir, "配音")

        def worker_fn():
            try:
                roles.remember("engine", engine)
                roles.remember(engine, role_name)
                if engine == "gsv5":
                    if params:
                        roles.save_gsv5_params(clean_params)
                    res = coordinator.synth_gsv5(role, text, language, clean_params, dest)
                elif engine == "bert":
                    if params:
                        save_p = dict(clean_params)
                        save_p["seed"] = params.get("seed_text", "")
                        roles.save_bert_params(save_p)
                    res = coordinator.synth_bert(role, text, language, clean_params, dest)
                else:
                    coordinator.run_engine_job("tts", "tts", role_name, [str(dest), language], stdin_text=text)
                    res = {}
                items = coordinator.list_outputs(5)
                out_meta = next((it for it in items if it["name"] == dest.name), {"name": dest.name})
                if res.get("seed") is not None:
                    out_meta["seed"] = res["seed"]
                if res.get("speakers"):
                    out_meta["speakers"] = res["speakers"]
                tracker.finish(jid, True, f"已生成 {dest.name}", output=out_meta)
            except BaseException as exc:
                tracker.finish(jid, False, "配音生成失败", error=str(exc))

        threading.Thread(target=worker_fn, daemon=True).start()
        return web.json_response({"ok": True, "job_id": jid})

    async def handle_vc(request: web.Request) -> web.Response:
        if not request.content_type.startswith("multipart/"):
            return web.json_response({"ok": False, "error": "请通过表单上传待转换音频。"}, status=400)

        tmp_dir = Path(tempfile.mkdtemp(dir=ROOT / "test"))
        fields: dict[str, str] = {}
        upload_path: Path | None = None
        try:
            reader = await request.multipart()
            while True:
                part = await reader.next()
                if part is None:
                    break
                if part.name == "audio" and part.filename:
                    ext = Path(part.filename).suffix.lower() or ".wav"
                    if ext not in (".wav", ".flac", ".mp3", ".ogg", ".m4a", ".aac"):
                        raise ValueError("仅支持 WAV / FLAC / MP3 / OGG / M4A / AAC 音频格式。")
                    upload_path = tmp_dir / ("upload" + ext)
                    total = 0
                    with upload_path.open("wb") as fh:
                        while True:
                            chunk = await part.read_chunk(65536)
                            if not chunk:
                                break
                            total += len(chunk)
                            if total > MAX_AUDIO_BYTES:
                                raise ValueError("上传音频超过 250MB 上限。")
                            fh.write(chunk)
                elif part.name:
                    fields[part.name] = (await part.text()).strip()

            if upload_path is None or not upload_path.is_file() or upload_path.stat().st_size == 0:
                raise ValueError("请先选择有效的源音频文件。")
            vc_engine = fields.get("vc_engine", "vc")
            if vc_engine not in ("vc", "vc63"):
                raise ValueError("不支持的翻唱/变声引擎。")
            role_name = fields.get("role", "")
            mode = fields.get("mode", "song")
            pitch = int(fields.get("pitch", "0"))
            if mode not in ("song", "voice") or not (-24 <= pitch <= 24):
                raise ValueError("转换模式或移调参数超出范围（-24 ~ +24）。")
            role = roles.catalog(vc_engine).get(role_name)
            if not role or any(isinstance(p, Path) and not p.is_file() for p in role.values()):
                raise ValueError("当前所选引擎下没有可用角色模型，请先选择或导入对应版本角色。")

            jid = tracker.start("正在读取并预处理音频…")
        except BusyError as exc:
            import shutil
            shutil.rmtree(tmp_dir, ignore_errors=True)
            return web.json_response({"ok": False, "error": str(exc)}, status=409)
        except Exception as exc:
            import shutil
            shutil.rmtree(tmp_dir, ignore_errors=True)
            return web.json_response({"ok": False, "error": str(exc)}, status=400)

        dest = _unique_output_path(coordinator.out_dir, "翻唱" if mode == "song" else "变声")

        def vc_worker():
            import shutil
            try:
                roles.remember("vc_engine", vc_engine)
                roles.remember(vc_engine, role_name)
                coordinator.run_engine_job(
                    mode,
                    vc_engine,
                    role_name,
                    [str(dest), str(upload_path), str(pitch)],
                    on_progress=lambda stg, pct: tracker.update(jid, stg, pct),
                )
                items = coordinator.list_outputs(5)
                out_meta = next((it for it in items if it["name"] == dest.name), {"name": dest.name})
                tracker.finish(jid, True, f"已完成转换 {dest.name}", output=out_meta)
            except BaseException as exc:
                tracker.finish(jid, False, "音频转换失败", error=str(exc))
            finally:
                shutil.rmtree(tmp_dir, ignore_errors=True)

        threading.Thread(target=vc_worker, daemon=True).start()
        return web.json_response({"ok": True, "job_id": jid})

    async def handle_live(request: web.Request) -> web.Response:
        body = await request.json()
        vc_engine = str(body.get("vc_engine") or "vc")
        if vc_engine not in ("vc", "vc63"):
            return web.json_response({"ok": False, "error": "不支持的实时变声引擎。"}, status=400)
        role_name = str(body.get("role") or "").strip()
        role = roles.catalog(vc_engine).get(role_name)
        if not role or any(isinstance(p, Path) and not p.is_file() for p in role.values()):
            return web.json_response({"ok": False, "error": "当前所选引擎下没有可用角色模型，请先选择或导入对应版本角色。"}, status=400)
        try:
            jid = tracker.start("本机实时变声面板运行中，关闭面板即可恢复就绪…")
        except BusyError as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=409)

        def live_worker():
            try:
                roles.remember("vc_engine", vc_engine)
                roles.remember(vc_engine, role_name)
                coordinator.run_engine_job("live", vc_engine, role_name, [])
                tracker.finish(jid, True, "实时变声面板已关闭，准备就绪")
            except BaseException as exc:
                tracker.finish(jid, False, "实时变声面板异常退出", error=str(exc))

        threading.Thread(target=live_worker, daemon=True).start()
        return web.json_response({"ok": True, "job_id": jid})

    async def handle_import_role(request: web.Request) -> web.Response:
        import shutil
        if not request.content_type.startswith("multipart/"):
            return web.json_response({"ok": False, "error": "请使用表单提交角色模型文件。"}, status=400)

        tmp_dir = Path(tempfile.mkdtemp(dir=ROOT / "test"))
        fields: dict[str, str] = {}
        uploaded: dict[str, str] = {}
        try:
            reader = await request.multipart()
            while True:
                part = await reader.next()
                if part is None:
                    break
                if part.name in ("file0", "file1", "file2") and part.filename:
                    suffix = Path(part.filename).suffix.lower()
                    if suffix not in (".pth", ".ckpt", ".pt", ".wav", ".yaml"):
                        raise ValueError(f"不支持的模型或音频文件后缀：{suffix or '无后缀'}")
                    dst = tmp_dir / f"{part.name}{suffix}"
                    limit = 1024 * 1024 if suffix == ".yaml" else MAX_MODEL_BYTES
                    total = 0
                    with dst.open("wb") as fh:
                        while True:
                            chunk = await part.read_chunk(131072)
                            if not chunk:
                                break
                            total += len(chunk)
                            if total > limit:
                                raise ValueError("上传模型或配置文件超出大小限制。")
                            fh.write(chunk)
                    if total > 0:
                        uploaded[part.name] = str(dst)
                elif part.name in ("kind", "name", "language", "prompt"):
                    fields[part.name] = (await part.text()).strip()
                else:
                    raise ValueError("包含未知或非法的上传表单字段。")

            kind = fields.get("kind", "")
            if kind not in roles.FILES:
                raise ValueError("未知的角色引擎类型。")
            title = fields.get("name", "")
            expected = roles.FILES[kind]
            paths = [uploaded.get(f"file{i}", "") for i in range(len(expected))]

            data = {"name": title}
            if kind in ("gsv5", "tts"):
                data["language"] = fields.get("language", "中文")
                data["prompt"] = fields.get("prompt", "")

            req_payload = json.dumps({"kind": kind, "data": data, "paths": paths}, ensure_ascii=False).encode("utf-8")
            env = dict(os.environ, PYTHONUTF8="1", STUDIO_ROLES_LIB=str(roles.LIB))

            def _run_validate():
                return subprocess.run(
                    [sys.executable, "-X", "utf8", str(ROOT / "roles.py")],
                    cwd=ROOT,
                    input=req_payload,
                    capture_output=True,
                    creationflags=CREATE_NO_WINDOW,
                    env=env,
                )

            proc = await asyncio.to_thread(_run_validate)
            if proc.returncode != 0:
                out_txt = (proc.stdout + proc.stderr).decode("utf-8", "replace")
                msg = out_txt.rsplit("导入失败：", 1)[-1].strip()[:220] if "导入失败：" in out_txt else "模型文件校验未通过，请检查文件格式与版本。"
                return web.json_response({"ok": False, "error": msg}, status=400)

            roles.remember(kind, title)
            return web.json_response({"ok": True, "name": title})
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    async def handle_output_audio(request: web.Request) -> web.StreamResponse:
        name = request.match_info.get("name", "")
        target = _resolve_output_wav(coordinator.out_dir, name)
        if target is None:
            return web.json_response({"ok": False, "error": "音频文件不存在或路径非法。"}, status=404)
        return web.FileResponse(target)

    async def handle_ref_audio(request: web.Request) -> web.StreamResponse:
        kind = request.match_info.get("kind", "")
        role_name = request.match_info.get("role", "")
        if kind not in ("gsv5", "bert", "tts"):
            return web.json_response({"ok": False, "error": "不支持的角色类别。"}, status=404)
        role = roles.catalog(kind).get(role_name)
        ref = role.get("reference") if role else None
        if not ref or not Path(ref).is_file():
            return web.json_response({"ok": False, "error": "该角色无参考音频。"}, status=404)
        return web.FileResponse(Path(ref).resolve())

    async def handle_release_vram(_request: web.Request) -> web.Response:
        try:
            await asyncio.to_thread(coordinator.release_vram)
        except BusyError as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=409)
        return web.json_response({"ok": True, "resident": coordinator.active_resident()})

    async def handle_open_output(_request: web.Request) -> web.Response:
        coordinator.out_dir.mkdir(parents=True, exist_ok=True)
        os.startfile(str(coordinator.out_dir))
        return web.json_response({"ok": True})

    async def handle_locate(request: web.Request) -> web.Response:
        body = await request.json()
        name = str(body.get("name") or "")
        target = _resolve_output_wav(coordinator.out_dir, name)
        if target is None:
            return web.json_response({"ok": False, "error": "目标音频文件不存在或路径非法。"}, status=404)
        subprocess.Popen(["explorer.exe", f"/select,{target}"])
        return web.json_response({"ok": True})

    async def handle_open_log(_request: web.Request) -> web.Response:
        if not coordinator.log_path.is_file():
            return web.json_response({"ok": False, "error": "目前还没有生成运行日志。"}, status=404)
        os.startfile(str(coordinator.log_path))
        return web.json_response({"ok": True})

    async def _on_cleanup(_app: web.Application):
        for w in coordinator.workers.values():
            w.stop()

    app.on_cleanup.append(_on_cleanup)
    app.router.add_get("/", handle_index)
    app.router.add_get("/api/state", handle_state)
    app.router.add_get("/api/task", handle_task)
    app.router.add_post("/api/select", handle_select)
    app.router.add_post("/api/params", handle_params)
    app.router.add_post("/api/tts", handle_tts)
    app.router.add_post("/api/vc", handle_vc)
    app.router.add_post("/api/live", handle_live)
    app.router.add_post("/api/roles/import", handle_import_role)
    app.router.add_get("/api/audio/output/{name}", handle_output_audio)
    app.router.add_get("/api/audio/ref/{kind}/{role}", handle_ref_audio)
    app.router.add_post("/api/vram/release", handle_release_vram)
    app.router.add_post("/api/local/open-output", handle_open_output)
    app.router.add_post("/api/local/locate", handle_locate)
    app.router.add_post("/api/local/open-log", handle_open_log)
    return app


def _port_open(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=0.35):
            return True
    except OSError:
        return False


def main():
    parser = argparse.ArgumentParser(description="VoiceStudio Web UI Server")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--open-browser", action="store_true")
    args = parser.parse_args()

    url = f"http://{args.host}:{args.port}/"
    if _port_open(args.host, args.port):
        if args.open_browser:
            webbrowser.open(url)
        return

    app = create_app()
    if args.open_browser:
        def _delayed_open():
            for _ in range(30):
                if _port_open(args.host, args.port):
                    webbrowser.open(url)
                    return
                time.sleep(0.15)
        threading.Thread(target=_delayed_open, daemon=True).start()

    web.run_app(app, host=args.host, port=args.port, print=None)


if __name__ == "__main__":
    main()
