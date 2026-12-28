"""Current-user startup shortcuts for a locally provisioned Windows profile."""

import os
import tempfile
import threading
from pathlib import Path

NAME = "QALT Glimmer.lnk"
LOCK = threading.Lock()


def profile():
    if os.name != "nt":
        return None
    import ctypes

    folder = Path(os.environ["LOCALAPPDATA"]) / "QALT"
    files = (folder / "standby.lnk", folder / "preload.lnk")
    if not (folder / "login.pyw").is_file() or not all(p.is_file() for p in files):
        return None
    startup = ctypes.create_unicode_buffer(260)
    # CSIDL_STARTUP respects redirected per-user Start Menu folders.
    if ctypes.windll.shell32.SHGetFolderPathW(None, 7, None, 0, startup) != 0:
        raise OSError("Startup folder unavailable")
    return Path(startup.value) / NAME, tuple(p.read_bytes() for p in files)


def disabled_by_windows():
    import winreg

    key = r"Software\Microsoft\Windows\CurrentVersion\Explorer\StartupApproved\StartupFolder"
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key) as handle:
            data, kind = winreg.QueryValueEx(handle, NAME)
            return kind == winreg.REG_BINARY and data[:1] in (b"\x03", b"\x07")
    except FileNotFoundError:
        return False


def configure(payload=None):
    if payload is not None and (
        set(payload) != {"enabled", "preload"}
        or not all(type(v) is bool for v in payload.values())
        or (payload["preload"] and not payload["enabled"])
    ):
        raise ValueError("Invalid startup options")
    with LOCK:
        installed = profile()
        if installed is None:
            if payload is not None:
                raise OSError("Login profile unavailable")
            return {"available": False}
        shortcut, options = installed
        current = shortcut.read_bytes() if shortcut.exists() else None
        if current is not None and current not in options:
            raise OSError("Another startup shortcut has this name")
        if payload is not None:
            desired = options[int(payload["preload"])] if payload["enabled"] else None
            if desired is None:
                shortcut.unlink(missing_ok=True)
            elif desired != current:
                with tempfile.NamedTemporaryFile(
                    dir=shortcut.parent, delete=False
                ) as f:
                    tmp = Path(f.name)
                try:
                    tmp.write_bytes(desired)
                    tmp.replace(shortcut)
                finally:
                    tmp.unlink(missing_ok=True)
            current = shortcut.read_bytes() if shortcut.exists() else None
        return {
            "available": True,
            "enabled": current is not None,
            "preload": current == options[1],
            "disabledByWindows": disabled_by_windows(),
        }
