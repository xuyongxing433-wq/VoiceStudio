"""VoiceStudio PySide6 desktop application entrypoint with single-instance guard and --check mode."""
from __future__ import annotations

import argparse
import ctypes
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QIcon
from PySide6.QtNetwork import QLocalServer, QLocalSocket
from PySide6.QtWidgets import QApplication

import roles
from ui.main_window import MainWindow

SINGLE_INSTANCE_KEY = "VoiceStudioSingleInstanceV2"


def _notify_existing_instance() -> bool:
    """If an existing VoiceStudio instance is running, ask it to restore and return True."""
    sock = QLocalSocket()
    sock.connectToServer(SINGLE_INSTANCE_KEY)
    if sock.waitForConnected(250):
        sock.write(b"SHOW\n")
        sock.flush()
        sock.waitForBytesWritten(250)
        sock.disconnectFromServer()
        return True
    return False


def _start_instance_server(win: MainWindow) -> QLocalServer:
    QLocalServer.removeServer(SINGLE_INSTANCE_KEY)
    server = QLocalServer(win)

    def _on_conn() -> None:
        while server.hasPendingConnections():
            client = server.nextPendingConnection()
            if client is None:
                continue
            client.waitForReadyRead(100)
            _ = client.readAll()
            client.disconnectFromServer()
            client.deleteLater()
            win.restore_and_activate()

    server.newConnection.connect(_on_conn)
    server.listen(SINGLE_INSTANCE_KEY)
    return server


def _run_check(app: QApplication) -> int:
    """Headless/non-interactive self-check covering all pages, engines, presets, roles, and viewport."""
    win = MainWindow(check_mode=True)
    win.show()
    app.processEvents()

    # 1. Switch through all 4 sidebar pages
    assert win.stack.count() == 4, f"Expected 4 pages, got {win.stack.count()}"
    for idx in range(4):
        win.switch_page(idx)
        app.processEvents()
        assert win.stack.currentIndex() == idx

    # 2. Switch back to Live VC and cycle all 4 live VC engines; verify Seed-VC hides pitch control
    win.switch_page(0)
    app.processEvents()
    for eng in ("rvc", "seedvc", "vc63", "vc"):
        win.live_page.select_engine(eng, persist=False)
        app.processEvents()
        assert win.live_page.active_engine == eng
        if eng == "seedvc":
            assert win.live_page.pitch_row.isHidden(), "Seed-VC must hide pitch control"
            assert not win.live_page.seedvc_group.isHidden()
        else:
            assert not win.live_page.pitch_row.isHidden(), f"{eng} must show pitch control"

    # 3. Verify roles.catalog across all kinds (bert optional)
    kinds = ["rvc", "seedvc", "vc63", "vc", "gsv5", "tts"]
    if roles.bert_available():
        kinds.append("bert")
    catalog_counts = {k: len(roles.catalog(k)) for k in kinds}

    # 4. Verify vc_config & vc_presets load cleanly
    cfg = roles.load_vc_config()
    presets = roles.load_vc_presets()
    assert isinstance(cfg, dict) and "live_engine" in cfg
    assert isinstance(presets, dict)

    # 5. Verify window fits available screen height
    screen = QApplication.primaryScreen()
    screen_note = "no-screen"
    if screen is not None:
        avail = screen.availableGeometry()
        assert (
            win.height() <= avail.height()
        ), f"Window height {win.height()} exceeds available screen height {avail.height()}"
        screen_note = f"{win.width()}x{win.height()} <= {avail.width()}x{avail.height()}"

    win.shutdown()
    win.close()
    app.processEvents()

    print(
        f"CHECK OK | pages=4 | engines=4 | bert_available={roles.bert_available()} "
        f"| roles={catalog_counts} | viewport={screen_note}"
    )
    return 0


def _set_win32_window_app_properties(hwnd: int, app_id: str, exe_path: Path, ico_path: Path) -> None:
    """Bind Win32 IPropertyStore (AppUserModel ID + RelaunchCommand/Icon/DisplayName) to the HWND."""
    from ctypes import wintypes

    class _GUID(ctypes.Structure):
        _fields_ = [
            ("Data1", wintypes.DWORD),
            ("Data2", wintypes.WORD),
            ("Data3", wintypes.WORD),
            ("Data4", ctypes.c_ubyte * 8),
        ]

    class _PROPERTYKEY(ctypes.Structure):
        _fields_ = [("fmtid", _GUID), ("pid", wintypes.DWORD)]

    class _PROPVARIANT(ctypes.Structure):
        _fields_ = [
            ("vt", wintypes.USHORT),
            ("r1", wintypes.WORD),
            ("r2", wintypes.WORD),
            ("r3", wintypes.WORD),
            ("pwszVal", ctypes.c_wchar_p),
            ("pad", ctypes.c_void_p),
        ]

    iid_store = _GUID(
        0x886D8EEB, 0x8CF2, 0x4446, (ctypes.c_ubyte * 8)(0x8D, 0x02, 0xCD, 0xBA, 0x1D, 0xBD, 0xCF, 0x99)
    )
    fmtid_aumid = _GUID(
        0x9F4C2855, 0x9F79, 0x4B39, (ctypes.c_ubyte * 8)(0xA8, 0xD0, 0xE1, 0xD4, 0x2D, 0xE1, 0xD5, 0xF3)
    )
    shell32 = ctypes.windll.shell32
    shell32.SHGetPropertyStoreForWindow.argtypes = [
        wintypes.HWND, ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p),
    ]
    shell32.SHGetPropertyStoreForWindow.restype = ctypes.c_long

    store = ctypes.c_void_p()
    if shell32.SHGetPropertyStoreForWindow(hwnd, ctypes.byref(iid_store), ctypes.byref(store)) != 0 or not store.value:
        return
    try:
        vtbl = ctypes.cast(ctypes.cast(store, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
        set_value = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(_PROPERTYKEY), ctypes.POINTER(_PROPVARIANT))(vtbl[6])
        commit = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p)(vtbl[7])
        release = ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(vtbl[2])

        props = [
            (5, app_id),                      # PKEY_AppUserModel_ID
            (2, str(exe_path)),               # PKEY_AppUserModel_RelaunchCommand
            (3, f"{ico_path},0"),             # PKEY_AppUserModel_RelaunchIconResource
            (4, "声线工作台 · VoiceStudio"),    # PKEY_AppUserModel_RelaunchDisplayNameResource
        ]
        for pid, val in props:
            pk = _PROPERTYKEY(fmtid_aumid, pid)
            pv = _PROPVARIANT(vt=31, pwszVal=val)  # VT_LPWSTR
            set_value(store, ctypes.byref(pk), ctypes.byref(pv))
        commit(store)
    finally:
        release(store)


def _apply_win32_taskbar_icon(win: MainWindow, ico_path: Path, app_id: str) -> list[int]:
    """Force Win32 HWND IPropertyStore + HICON so Windows taskbar never falls back to pythonw.exe."""
    if sys.platform != "win32" or not ico_path.is_file():
        return []
    handles: list[int] = []
    try:
        user32 = ctypes.windll.user32
        user32.LoadImageW.argtypes = [
            ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint,
            ctypes.c_int, ctypes.c_int, ctypes.c_uint,
        ]
        user32.LoadImageW.restype = ctypes.c_void_p
        user32.SendMessageW.argtypes = [
            ctypes.c_void_p, ctypes.c_uint, ctypes.c_size_t, ctypes.c_void_p,
        ]
        user32.SendMessageW.restype = ctypes.c_ssize_t
        set_class_long = getattr(user32, "SetClassLongPtrW", user32.SetClassLongW)
        set_class_long.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
        set_class_long.restype = ctypes.c_void_p

        hwnd = int(win.winId())
        exe_path = ROOT / "VoiceStudio.exe"
        _set_win32_window_app_properties(hwnd, app_id, exe_path, ico_path)

        path_str = str(ico_path)
        h_big = user32.LoadImageW(None, path_str, 1, 256, 256, 0x0010)
        h_small = user32.LoadImageW(None, path_str, 1, 32, 32, 0x0010)

        def _send_icons() -> None:
            if h_big:
                user32.SendMessageW(hwnd, 0x0080, 1, h_big)  # WM_SETICON / ICON_BIG
                set_class_long(hwnd, -14, h_big)             # GCLP_HICON
            if h_small:
                user32.SendMessageW(hwnd, 0x0080, 0, h_small)  # WM_SETICON / ICON_SMALL
                set_class_long(hwnd, -34, h_small)             # GCLP_HICONSM

        if h_big:
            handles.append(int(h_big))
        if h_small:
            handles.append(int(h_small))
        _send_icons()
        # Re-apply once after first Qt show/event loop pass in case QWindowsWindow overwrote WM_SETICON
        QTimer.singleShot(0, _send_icons)
    except Exception:
        pass
    return handles


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="VoiceStudio PySide6 Native Desktop App")
    parser.add_argument("--check", action="store_true", help="Run automated UI & config self-check and exit")
    args = parser.parse_args(argv)

    app_id = "VoiceStudio.App.v3"
    # Set explicit Windows AppUserModelID before QApplication so taskbar uses VoiceStudio icon instead of pythonw.exe
    if sys.platform == "win32" and not args.check:
        try:
            shell32 = ctypes.windll.shell32
            shell32.SetCurrentProcessExplicitAppUserModelID.argtypes = [ctypes.c_wchar_p]
            shell32.SetCurrentProcessExplicitAppUserModelID(app_id)
        except Exception:
            pass

    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QApplication([sys.argv[0]])
    app.setApplicationName("VoiceStudio")
    app.setQuitOnLastWindowClosed(False)
    ico_path = ROOT / "launcher" / "voicestudio.ico"
    if ico_path.is_file():
        app.setWindowIcon(QIcon(str(ico_path)))

    if args.check:
        return _run_check(app)

    if _notify_existing_instance():
        return 0

    win = MainWindow(check_mode=False)
    server = _start_instance_server(win)
    app.aboutToQuit.connect(server.close)
    # Bind Win32 IPropertyStore + HICON before show() so Explorer taskbar never falls back to pythonw.exe
    win32_icons = _apply_win32_taskbar_icon(win, ico_path, app_id)
    if win32_icons:
        app.aboutToQuit.connect(
            lambda: [ctypes.windll.user32.DestroyIcon(ctypes.c_void_p(h)) for h in win32_icons]
        )
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
