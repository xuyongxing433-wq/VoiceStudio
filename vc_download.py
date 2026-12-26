"""Pretrained model and starter asset downloader for VoiceStudio real-time VC."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Callable
from urllib.parse import quote

import requests

import roles
from roles import DDSP, ROOT

PRIMARY_HF_ENDPOINT = "https://huggingface.co"
MIRROR_HF_ENDPOINT = "https://hf-mirror.com"
STARTER_RVC_ROLE_NAME = "示例音色 · 初音未来 (RVC v2)"

ProgressCallback = Callable[[int, int, str], None]

ASSET_SPECS: dict[str, dict] = {
    "contentvec": {
        "label": "ContentVec 768 声学编码器 (复用 DDSP-SVC 6.1)",
        "kind": "file",
        "rel_path": Path("DDSP-SVC-6.1/pretrain/contentvec/pytorch_model.bin"),
        "target_dir": Path("DDSP-SVC-6.1/pretrain/contentvec"),
        "files": [
            ("lengyue233/content-vec-best", "pytorch_model.bin", "pytorch_model.bin"),
            ("lengyue233/content-vec-best", "config.json", "config.json"),
        ],
    },
    "rmvpe": {
        "label": "RMVPE 音高提取器",
        "kind": "file",
        "rel_path": Path("pretrain/rvc/rmvpe.pt"),
        "target_dir": Path("pretrain/rvc"),
        "files": [
            ("lj1995/VoiceConversionWebUI", "rmvpe.pt", "rmvpe.pt"),
        ],
    },
    "seedvc": {
        "label": "Seed-VC 22kHz HiFT 实时模型",
        "kind": "dir",
        "rel_path": Path("pretrain/seedvc"),
        "target_dir": Path("pretrain/seedvc"),
        "files": [
            ("Plachta/Seed-VC", "DiT_uvit_tat_xlsr_ema.pth", "DiT_uvit_tat_xlsr_ema.pth"),
            ("Plachta/Seed-VC", "config_dit_mel_seed_uvit_xlsr_tiny.yml", "config_dit_mel_seed_uvit_xlsr_tiny.yml"),
            ("Plachta/Seed-VC", "hift.pt", "hift.pt"),
            ("Plachta/Seed-VC", "hifigan.yml", "hifigan.yml"),
            ("funasr/campplus", "campplus_cn_common.bin", "campplus_cn_common.bin"),
            ("facebook/wav2vec2-xls-r-300m", "config.json", "wav2vec2-xls-r-300m/config.json"),
            ("facebook/wav2vec2-xls-r-300m", "preprocessor_config.json", "wav2vec2-xls-r-300m/preprocessor_config.json"),
            ("facebook/wav2vec2-xls-r-300m", "pytorch_model.bin", "wav2vec2-xls-r-300m/pytorch_model.bin"),
        ],
    },
    "starter_rvc": {
        "label": "内置示例 RVC v2 音色 (初音未来)",
        "kind": "file",
        "rel_path": Path("pretrain/rvc/starter/starter_rvc.pth"),
        "target_dir": Path("pretrain/rvc/starter"),
        "files": [
            ("binant/Hatsune_Miku__RVC_v2_", "model.pth", "starter_rvc.pth"),
            ("binant/Hatsune_Miku__RVC_v2_", "model.index", "starter_rvc.index"),
        ],
    },
}


def resolve_hf_endpoint(preferred: str | None = None) -> str:
    """Resolve HuggingFace endpoint, honoring explicit setting or HF_ENDPOINT env."""
    if preferred and preferred.strip():
        return preferred.strip().rstrip("/")
    env_ep = os.environ.get("HF_ENDPOINT", "").strip()
    if env_ep:
        return env_ep.rstrip("/")
    return PRIMARY_HF_ENDPOINT


def _endpoint_candidates(preferred: str | None = None) -> list[str]:
    primary = resolve_hf_endpoint(preferred)
    candidates = [primary]
    for fallback in (MIRROR_HF_ENDPOINT, PRIMARY_HF_ENDPOINT):
        if fallback not in candidates:
            candidates.append(fallback)
    return candidates


def _asset_primary_path(key: str, root: Path) -> Path:
    spec = ASSET_SPECS[key]
    if key == "contentvec" and Path(root).resolve() == ROOT.resolve():
        return DDSP / "pretrain" / "contentvec" / "pytorch_model.bin"
    return Path(root) / spec["rel_path"]


def _asset_target_dir(key: str, root: Path) -> Path:
    spec = ASSET_SPECS[key]
    if key == "contentvec" and Path(root).resolve() == ROOT.resolve():
        return DDSP / "pretrain" / "contentvec"
    return Path(root) / spec["target_dir"]


def _file_nonempty(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def check_assets(root: Path = ROOT) -> dict[str, dict]:
    """Check readiness and on-disk size for all required pretrained assets."""
    root = Path(root)
    result: dict[str, dict] = {}
    for key, spec in ASSET_SPECS.items():
        target_dir = _asset_target_dir(key, root)
        primary_path = _asset_primary_path(key, root)
        expected_paths = [target_dir / local_rel for _, _, local_rel in spec["files"]]

        if key == "contentvec":
            ready = _file_nonempty(primary_path)
            size_bytes = primary_path.stat().st_size if ready else 0
        elif key == "starter_rvc":
            ready = _file_nonempty(primary_path)
            size_bytes = sum(p.stat().st_size for p in expected_paths if _file_nonempty(p))
        else:
            ready = all(_file_nonempty(p) for p in expected_paths)
            size_bytes = sum(p.stat().st_size for p in expected_paths if _file_nonempty(p))

        result[key] = {
            "ready": bool(ready),
            "path": str(primary_path),
            "size_mb": round(size_bytes / (1024 * 1024), 2),
            "label": spec["label"],
        }
    return result


def _hf_download_file(
    repo_id: str,
    filename: str,
    local_dir: Path,
    endpoint: str,
    *,
    local_name: str | None = None,
    on_progress: ProgressCallback | None = None,
) -> str:
    """Download a single file from a HuggingFace repo using streaming HTTP with atomic rename."""
    dest = Path(local_dir) / (local_name or Path(filename).name)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")

    encoded_file = "/".join(quote(seg, safe="") for seg in filename.split("/"))
    url = f"{endpoint.rstrip('/')}/{repo_id}/resolve/main/{encoded_file}"

    with requests.get(
        url,
        stream=True,
        allow_redirects=True,
        timeout=(15, 120),
        headers={"User-Agent": "VoiceStudio-Downloader/1.0"},
    ) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("Content-Length") or 0)
        downloaded = 0
        try:
            with part.open("wb") as fh:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if not chunk:
                        continue
                    fh.write(chunk)
                    downloaded += len(chunk)
                    if on_progress is not None:
                        on_progress(downloaded, total, f"{repo_id}/{filename}")
            if downloaded == 0:
                raise IOError(f"Empty download for {filename}: 0 bytes received")
            if total > 0 and downloaded < total:
                raise IOError(f"Incomplete download for {filename}: {downloaded}/{total} bytes")
            part.replace(dest)
        except Exception:
            try:
                if part.exists():
                    part.unlink()
            except OSError:
                pass
            raise

    return str(dest)


def _download_with_fallback(
    repo_id: str,
    filename: str,
    local_dir: Path,
    local_name: str,
    endpoints: list[str],
    on_progress: ProgressCallback | None = None,
) -> Path:
    dest = local_dir / local_name
    if _file_nonempty(dest):
        if on_progress is not None:
            size = dest.stat().st_size
            on_progress(size, size, f"{repo_id}/{filename} (cached)")
        return dest

    last_exc: Exception | None = None
    for ep in endpoints:
        try:
            out = _hf_download_file(
                repo_id,
                filename,
                local_dir,
                ep,
                local_name=local_name,
                on_progress=on_progress,
            )
            out_path = Path(out)
            if out_path != dest and out_path.is_file():
                dest.parent.mkdir(parents=True, exist_ok=True)
                out_path.replace(dest)
            return dest
        except Exception as exc:
            last_exc = exc
            continue
    raise RuntimeError(
        f"Failed to download {repo_id}/{filename} from endpoints {endpoints}: {last_exc}"
    ) from last_exc


def download_asset(
    key: str,
    endpoint: str | None = None,
    on_progress: ProgressCallback | None = None,
    root: Path = ROOT,
) -> Path:
    """Download all files for the specified asset key, falling back to mirror on error."""
    if key not in ASSET_SPECS:
        raise KeyError(f"Unknown asset key: {key!r}. Expected one of {sorted(ASSET_SPECS)}")

    root = Path(root)
    spec = ASSET_SPECS[key]
    target_dir = _asset_target_dir(key, root)
    target_dir.mkdir(parents=True, exist_ok=True)
    endpoints = _endpoint_candidates(endpoint)

    for repo_id, filename, local_rel in spec["files"]:
        _download_with_fallback(
            repo_id=repo_id,
            filename=filename,
            local_dir=target_dir,
            local_name=local_rel,
            endpoints=endpoints,
            on_progress=on_progress,
        )

    return _asset_primary_path(key, root)


def ensure_starter_rvc_imported(root: Path = ROOT) -> str | None:
    """Import the downloaded starter RVC v2 checkpoint into roles if 'rvc' is registered."""
    if "rvc" not in roles.FILES:
        return None
    root = Path(root)
    starter_pth = _asset_primary_path("starter_rvc", root)
    if not _file_nonempty(starter_pth):
        return None

    existing = roles.catalog("rvc")
    if STARTER_RVC_ROLE_NAME in existing:
        return STARTER_RVC_ROLE_NAME

    starter_idx = starter_pth.with_suffix(".index")
    paths: list[str] = []
    for filename in roles.FILES["rvc"]:
        suffix = Path(filename).suffix.lower()
        if suffix == ".pth":
            paths.append(str(starter_pth))
        elif suffix == ".index":
            paths.append(str(starter_idx) if _file_nonempty(starter_idx) else "")
        else:
            paths.append("")

    roles.add("rvc", {"name": STARTER_RVC_ROLE_NAME}, paths)
    return STARTER_RVC_ROLE_NAME


def _cli_progress(downloaded: int, total: int, label: str) -> None:
    if total > 0:
        pct = downloaded * 100.0 / total
        if downloaded == total or downloaded % (20 * 1024 * 1024) < 1024 * 1024:
            print(f"  [{pct:5.1f}%] {label} ({downloaded / (1024 * 1024):.1f}/{total / (1024 * 1024):.1f} MB)", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="VoiceStudio pretrained asset manager")
    parser.add_argument("--check", action="store_true", help="Print JSON readiness status for all assets")
    parser.add_argument("--fetch-all", action="store_true", help="Download all missing assets")
    parser.add_argument("--asset", choices=sorted(ASSET_SPECS), help="Download a single asset by key")
    parser.add_argument("--endpoint", default=None, help="Preferred HuggingFace endpoint URL")
    args = parser.parse_args(argv)

    if args.asset:
        path = download_asset(args.asset, endpoint=args.endpoint, on_progress=_cli_progress)
        print(f"Downloaded {args.asset} -> {path}")

    if args.fetch_all:
        status = check_assets()
        for key in ("contentvec", "rmvpe", "seedvc", "starter_rvc"):
            if status[key]["ready"]:
                print(f"[SKIP] {key}: already ready ({status[key]['size_mb']} MB)")
                continue
            print(f"[FETCH] {key}: {status[key]['label']}", flush=True)
            path = download_asset(key, endpoint=args.endpoint, on_progress=_cli_progress)
            print(f"[DONE] {key} -> {path}", flush=True)
        imported = ensure_starter_rvc_imported()
        if imported:
            print(f"[IMPORT] Starter RVC imported as role: {imported}")

    if args.check or not (args.fetch_all or args.asset):
        print(json.dumps(check_assets(), ensure_ascii=False, indent=2))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
