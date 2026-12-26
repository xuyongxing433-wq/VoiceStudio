"""Unit tests for vc_download asset management and HuggingFace mirror fallback."""
from pathlib import Path
import pytest

import vc_download


def test_check_assets_reports_missing_on_empty_root(tmp_path):
    status = vc_download.check_assets(root=tmp_path)
    assert set(status) >= {"contentvec", "rmvpe", "seedvc", "starter_rvc"}
    for key in ("contentvec", "rmvpe", "seedvc", "starter_rvc"):
        entry = status[key]
        assert set(entry) >= {"ready", "path", "size_mb", "label"}
        assert isinstance(entry["ready"], bool)
        assert isinstance(entry["path"], str)
        assert isinstance(entry["size_mb"], (int, float))
        assert isinstance(entry["label"], str) and entry["label"]
    assert status["rmvpe"]["ready"] is False
    assert status["seedvc"]["ready"] is False
    assert status["contentvec"]["ready"] is False
    assert status["starter_rvc"]["ready"] is False


def test_resolve_hf_endpoint_prefers_mirror_fallback(monkeypatch):
    monkeypatch.delenv("HF_ENDPOINT", raising=False)
    default_ep = vc_download.resolve_hf_endpoint()
    assert isinstance(default_ep, str) and default_ep.startswith("https://")

    explicit = vc_download.resolve_hf_endpoint("https://hf-mirror.com")
    assert explicit == "https://hf-mirror.com"

    explicit_slash = vc_download.resolve_hf_endpoint("https://hf-mirror.com/")
    assert explicit_slash == "https://hf-mirror.com"

    monkeypatch.setenv("HF_ENDPOINT", "https://custom-mirror.example.com/")
    assert vc_download.resolve_hf_endpoint() == "https://custom-mirror.example.com"


def test_download_asset_falls_back_to_mirror_on_connection_error(tmp_path, monkeypatch):
    calls = []

    def fake_hf_download(repo_id, filename, local_dir, endpoint, **kwargs):
        calls.append((repo_id, filename, endpoint))
        if len(calls) == 1:
            raise ConnectionError("Primary HF endpoint unreachable")
        dest = Path(local_dir) / Path(filename).name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"fake-rmvpe-weights")
        return str(dest)

    monkeypatch.setattr(vc_download, "_hf_download_file", fake_hf_download)
    monkeypatch.delenv("HF_ENDPOINT", raising=False)

    out_path = vc_download.download_asset(
        "rmvpe",
        endpoint="https://huggingface.co",
        root=tmp_path,
    )

    assert out_path.is_file()
    assert out_path.read_bytes() == b"fake-rmvpe-weights"
    assert len(calls) == 2
    assert calls[0][2] == "https://huggingface.co"
    assert calls[1][2] == "https://hf-mirror.com"


def test_ensure_starter_rvc_imported_noop_when_rvc_not_registered(tmp_path, monkeypatch):
    import roles

    monkeypatch.setattr(roles, "FILES", {k: v for k, v in roles.FILES.items() if k != "rvc"})
    assert vc_download.ensure_starter_rvc_imported(root=tmp_path) is None


def test_hf_download_file_raises_on_zero_byte_response(tmp_path, monkeypatch):
    class _EmptyResp:
        headers = {}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def raise_for_status(self):
            pass

        def iter_content(self, chunk_size=1024):
            return iter(())

    monkeypatch.setattr(vc_download.requests, "get", lambda *a, **kw: _EmptyResp())
    with pytest.raises(IOError, match="Empty download"):
        vc_download._hf_download_file(
            "repo/id", "file.bin", tmp_path, "https://huggingface.co"
        )
    assert not (tmp_path / "file.bin").exists()
    assert not (tmp_path / "file.bin.part").exists()
