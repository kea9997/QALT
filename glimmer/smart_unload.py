"""Smart auto-unload and warm-sleep monitoring for the local server."""

import ctypes as C
import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field

from .warm_sleep import available_ram_mib

DEFAULT_WHITELIST = frozenset(
    {
        "dwm.exe",
        "csrss.exe",
        "explorer.exe",
        "searchhost.exe",
        "startmenuexperiencehost.exe",
        "shellexperiencehost.exe",
        "textinputhost.exe",
        "lockapp.exe",
        "applicationframehost.exe",
        "widgets.exe",
        "systemsettings.exe",
        "taskmgr.exe",
        "chrome.exe",
        "msedge.exe",
        "msedgewebview2.exe",
        "firefox.exe",
        "brave.exe",
        "opera.exe",
        "discord.exe",
        "slack.exe",
        "code.exe",
        "antigravity.exe",
        "windowsterminal.exe",
        "nvidia overlay.exe",
        "nvcontainer.exe",
        "nvdisplay.container.exe",
        "qalt.exe",
    }
)

NVML_VALUE_NOT_AVAILABLE = 0xFFFFFFFFFFFFFFFF
GRAPHICS_MEM_THRESHOLD_MIB = 256
POLL_INTERVAL_S = 0.5
CONFIRM_POLLS = 2
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
QUNS_BUSY = 2
QUNS_RUNNING_D3D_FULL_SCREEN = 3


def parse_preempt_apps(raw):
    if not raw:
        return frozenset()
    if isinstance(raw, (list, tuple, set, frozenset)):
        items = raw
    else:
        items = str(raw).split(",")
    return frozenset(
        str(item).strip().replace("\\", "/").rsplit("/", 1)[-1].lower()
        for item in items
        if str(item).strip()
    )


def default_smart_unload_enabled():
    if sys.platform != "win32":
        return False
    raw = os.environ.get("QALT_SMART_UNLOAD")
    if raw is not None and raw.strip():
        val = raw.strip().lower()
        if val in ("0", "false", "off", "no"):
            return False
        if val in ("1", "true", "on", "yes"):
            return True
    return True


@dataclass
class SmartUnloadConfig:
    enabled: bool = True
    min_idle_s: float = 10.0
    compute_grace_s: float = 2.0
    battery_idle_s: float = 30.0
    cold_idle_s: float = 7200.0
    ram_floor_mib: int = 8192
    preempt_apps: frozenset = field(default_factory=frozenset)
    whitelist_apps: frozenset = DEFAULT_WHITELIST
    device_index: int = 0


@dataclass
class ProbeState:
    ts: float = 0.0
    on_battery: bool = False
    fullscreen_game: bool = False
    compute_app: str | None = None
    graphics_app: str | None = None
    graphics_streak: int = 0
    free_vram_mib: int | None = None
    other_gpu_proc: bool = False
    vram_low_streak: int = 0
    avail_ram_mib: int | None = None


class _PowerStatus(C.Structure):
    _fields_ = [
        ("ACLineStatus", C.c_ubyte),
        ("BatteryFlag", C.c_ubyte),
        ("BatteryLifePercent", C.c_ubyte),
        ("SystemStatusFlag", C.c_ubyte),
        ("BatteryLifeTime", C.c_uint32),
        ("BatteryFullLifeTime", C.c_uint32),
    ]


class _NvmlProcInfo(C.Structure):
    _fields_ = [
        ("pid", C.c_uint),
        ("usedGpuMemory", C.c_ulonglong),
        ("gpuInstanceId", C.c_uint),
        ("computeInstanceId", C.c_uint),
    ]


class _NvmlProcInfoV2(C.Structure):
    _fields_ = [
        ("pid", C.c_uint),
        ("usedGpuMemory", C.c_ulonglong),
    ]


class _NvmlMemory(C.Structure):
    _fields_ = [
        ("total", C.c_ulonglong),
        ("free", C.c_ulonglong),
        ("used", C.c_ulonglong),
    ]


class _NvmlMemoryV2(C.Structure):
    _fields_ = [
        ("version", C.c_uint),
        ("total", C.c_ulonglong),
        ("reserved", C.c_ulonglong),
        ("free", C.c_ulonglong),
        ("used", C.c_ulonglong),
    ]


def _pid_exe_name(pid):
    if sys.platform != "win32" or pid <= 0:
        return None
    handle = C.windll.kernel32.OpenProcess(
        PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid)
    )
    if not handle:
        return None
    try:
        buf = C.create_unicode_buffer(512)
        size = C.c_uint32(len(buf))
        if C.windll.kernel32.QueryFullProcessImageNameW(handle, 0, buf, C.byref(size)):
            return os.path.basename(buf.value).lower()
        return None
    finally:
        C.windll.kernel32.CloseHandle(handle)


def _probe_battery():
    if sys.platform != "win32":
        return False
    ps = _PowerStatus()
    if C.windll.kernel32.GetSystemPowerStatus(C.byref(ps)):
        return ps.ACLineStatus == 0
    return False


def _probe_fullscreen():
    if sys.platform != "win32":
        return False
    state = C.c_int()
    if C.windll.shell32.SHQueryUserNotificationState(C.byref(state)) == 0:
        return state.value in (QUNS_BUSY, QUNS_RUNNING_D3D_FULL_SCREEN)
    return False


class _NvmlProber:
    def __init__(self):
        self.lib = None
        self.dev = C.c_void_p()
        self._exe_cache = {}
        self._own_pid = os.getpid()

    def open(self):
        if sys.platform != "win32":
            return False
        try:
            lib = C.WinDLL("nvml.dll", winmode=0x800)
            if lib.nvmlInit_v2():
                return False
            if lib.nvmlDeviceGetHandleByIndex_v2(0, C.byref(self.dev)):
                lib.nvmlShutdown()
                return False
            self.lib = lib
            return True
        except OSError:
            return False

    def close(self):
        if self.lib is not None:
            try:
                self.lib.nvmlShutdown()
            except OSError:
                pass
            self.lib = None

    def _exe_for(self, pid, now):
        cached = self._exe_cache.get(pid)
        if cached is not None and now - cached[1] < 15.0:
            return cached[0]
        name = _pid_exe_name(pid) or f"pid:{pid}"
        self._exe_cache[pid] = (name, now)
        if len(self._exe_cache) > 128:
            cutoff = now - 30.0
            self._exe_cache = {
                k: v for k, v in self._exe_cache.items() if v[1] >= cutoff
            }
        return name

    def _query_procs(self, v3_name, v2_name):
        fn = getattr(self.lib, v3_name, None)
        arr_cls = _NvmlProcInfo
        if fn is None:
            fn = getattr(self.lib, v2_name, None)
            arr_cls = _NvmlProcInfoV2
        if fn is None:
            return []
        cnt = C.c_uint(64)
        arr = (arr_cls * 64)()
        rc = fn(self.dev, C.byref(cnt), arr)
        if rc not in (0, 7):  # 7 = NVML_ERROR_INSUFFICIENT_SIZE
            return []
        out = []
        for i in range(min(cnt.value, 64)):
            p = arr[i]
            if int(p.pid) == self._own_pid:
                continue
            out.append((int(p.pid), int(p.usedGpuMemory)))
        return out

    def free_vram_mib(self):
        fn_v2 = getattr(self.lib, "nvmlDeviceGetMemoryInfo_v2", None)
        if fn_v2 is not None:
            mem = _NvmlMemoryV2()
            mem.version = C.sizeof(_NvmlMemoryV2) | (2 << 24)
            if fn_v2(self.dev, C.byref(mem)) == 0:
                return int(mem.free >> 20)
        fn = getattr(self.lib, "nvmlDeviceGetMemoryInfo", None)
        if fn is not None:
            mem = _NvmlMemory()
            if fn(self.dev, C.byref(mem)) == 0:
                return int(mem.free >> 20)
        return None

    def read(self, config, now):
        compute_app = None
        graphics_app = None
        compute_procs = self._query_procs(
            "nvmlDeviceGetComputeRunningProcesses_v3",
            "nvmlDeviceGetComputeRunningProcesses_v2",
        )
        for pid, _ in compute_procs:
            compute_app = self._exe_for(pid, now)
            break
        gfx_procs = self._query_procs(
            "nvmlDeviceGetGraphicsRunningProcesses_v3",
            "nvmlDeviceGetGraphicsRunningProcesses_v2",
        )
        other_gpu_proc = bool(compute_procs or gfx_procs)
        for pid, mem in gfx_procs:
            exe = self._exe_for(pid, now)
            if exe in config.preempt_apps:
                graphics_app = exe
                break
            if exe in config.whitelist_apps:
                continue
            if (
                mem != NVML_VALUE_NOT_AVAILABLE
                and (mem >> 20) < GRAPHICS_MEM_THRESHOLD_MIB
            ):
                continue
            graphics_app = exe
            break
        return compute_app, graphics_app, other_gpu_proc, self.free_vram_mib()


def _linux_compute_app(config):
    if not config.enabled:
        return None
    try:
        rows = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={config.device_index}",
                "--query-compute-apps=pid,process_name,used_memory",
                "--format=csv,noheader,nounits",
            ],
            timeout=2,
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    for row in rows.splitlines():
        try:
            pid, proc = row.split(",", 1)
            path, mib = proc.rsplit(",", 1)
            if int(pid) == os.getpid():
                continue
            app = os.path.basename(path.strip()).lower()
            if not app or app in config.whitelist_apps:
                continue
            desktop = app in {
                "sunshine",
                "gnome-shell",
                "xorg",
                "xwayland",
                "kwin_wayland",
            } or app.startswith("xdg-desktop-portal")
            if desktop and app not in config.preempt_apps and int(mib) < 512:
                continue
            return app
        except ValueError:
            continue
    return None


class SmartUnloadMonitor:
    """Background Win32/NVML monitor deciding when to sleep or drop warm RAM."""

    def __init__(self, config=None):
        self.config = config or SmartUnloadConfig(
            enabled=default_smart_unload_enabled(),
            preempt_apps=parse_preempt_apps(os.environ.get("QALT_PREEMPT_APPS", "")),
        )
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._state = ProbeState()
        self._loaded_free_mib = None

    def start(self):
        if not self.config.enabled or self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def set_loaded_free_mib(self, mib):
        with self._lock:
            self._loaded_free_mib = mib
            self._state.vram_low_streak = 0

    def snapshot(self):
        with self._lock:
            return ProbeState(**self._state.__dict__)

    def _run(self):
        if sys.platform != "win32":
            while not self._stop.is_set():
                app = _linux_compute_app(self.config)
                with self._lock:
                    self._state = ProbeState(
                        ts=time.monotonic(), compute_app=app, other_gpu_proc=bool(app)
                    )
                self._stop.wait(POLL_INTERVAL_S)
            return
        nvml = _NvmlProber()
        has_nvml = nvml.open()
        graphics_streak = 0
        vram_low_streak = 0
        try:
            while not self._stop.is_set():
                now = time.monotonic()
                on_battery = _probe_battery()
                fullscreen = _probe_fullscreen()
                avail_ram = available_ram_mib()
                compute_app = graphics_app = free_vram = None
                other_gpu = False
                if has_nvml:
                    compute_app, graphics_app, other_gpu, free_vram = nvml.read(
                        self.config, now
                    )
                graphics_streak = graphics_streak + 1 if graphics_app else 0
                with self._lock:
                    loaded_free = self._loaded_free_mib
                if (
                    loaded_free is not None
                    and free_vram is not None
                    and other_gpu
                    and free_vram < min(1024, max(512, loaded_free - 512))
                ):
                    vram_low_streak += 1
                else:
                    vram_low_streak = 0
                with self._lock:
                    self._state = ProbeState(
                        ts=now,
                        on_battery=on_battery,
                        fullscreen_game=fullscreen,
                        compute_app=compute_app,
                        graphics_app=graphics_app,
                        graphics_streak=graphics_streak,
                        free_vram_mib=free_vram,
                        other_gpu_proc=other_gpu,
                        vram_low_streak=vram_low_streak,
                        avail_ram_mib=avail_ram,
                    )
                self._stop.wait(POLL_INTERVAL_S)
        finally:
            if has_nvml:
                nvml.close()

    def evaluate(
        self,
        *,
        loaded,
        idle_seconds,
        has_warm_snapshot,
        warm_sleep_seconds,
        loaded_free_mib=None,
        state=None,
    ):
        cfg = self.config
        if not cfg.enabled:
            return None, None
        st = self.snapshot() if state is None else state
        if loaded:
            if st.compute_app and idle_seconds >= cfg.compute_grace_s:
                action = "sleep" if has_warm_snapshot else "cold_unload"
                return action, f"cuda_compute:{st.compute_app}"
            if idle_seconds >= cfg.min_idle_s:
                if st.fullscreen_game:
                    return "sleep", "fullscreen_game"
                if st.graphics_app and st.graphics_streak >= CONFIRM_POLLS:
                    return "sleep", f"gpu_app:{st.graphics_app}"
                if (
                    st.vram_low_streak >= CONFIRM_POLLS
                    and st.other_gpu_proc
                    and st.free_vram_mib is not None
                ):
                    threshold = (
                        min(1024, max(512, loaded_free_mib - 512))
                        if loaded_free_mib is not None
                        else 1024
                    )
                    if st.free_vram_mib < threshold:
                        return "sleep", "vram_pressure"
            if st.on_battery and idle_seconds >= cfg.battery_idle_s:
                return "sleep", "battery_power"
        if has_warm_snapshot:
            if st.avail_ram_mib is not None and st.avail_ram_mib < cfg.ram_floor_mib:
                return "drop_warm", "ram_pressure"
            if (
                not loaded
                and cfg.cold_idle_s > 0
                and warm_sleep_seconds >= cfg.cold_idle_s
            ):
                return "drop_warm", "cold_idle"
        return None, None
