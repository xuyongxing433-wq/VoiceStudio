import os
import struct
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXE_PATH = ROOT / "VoiceStudio.exe"
ICO_PATH = ROOT / "launcher" / "voicestudio.ico"
SHORTCUT_PATH = Path(os.environ["USERPROFILE"]) / "Desktop" / "声线工作台.lnk"


def test_launcher_artifacts_exist():
    assert EXE_PATH.is_file() and EXE_PATH.stat().st_size > 0
    assert ICO_PATH.is_file() and ICO_PATH.stat().st_size > 0
    assert SHORTCUT_PATH.is_file() and SHORTCUT_PATH.stat().st_size > 0


def test_ico_contains_expected_sizes():
    data = ICO_PATH.read_bytes()
    reserved, icon_type, count = struct.unpack_from("<HHH", data, 0)
    assert (reserved, icon_type) == (0, 1)
    assert count == 4
    sizes = set()
    for i in range(count):
        width, height = struct.unpack_from("<BB", data, 6 + i * 16)
        sizes.add((width or 256, height or 256))
    assert sizes == {(16, 16), (32, 32), (48, 48), (256, 256)}


def test_launcher_check_exits_zero():
    result = subprocess.run(
        [str(EXE_PATH), "--check"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf8",
        timeout=60,
    )
    assert result.returncode == 0, f"stderr={result.stderr!r} stdout={result.stdout!r}"
    assert "CHECK OK" in result.stdout, f"Expected CHECK OK in stdout, got stdout={result.stdout!r} stderr={result.stderr!r}"
