"""Check that the machine is ready for the course. Run with: make check-env"""

import ctypes
import os
import platform
import shutil
import subprocess
import sys

MIN_PYTHON = (3, 10)
MIN_RAM_GB = 8
MIN_DISK_GB = 15


def run(cmd):
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def ram_gb():
    system = platform.system()
    try:
        if system == "Linux":
            with open("/proc/meminfo") as f:
                kb = int(f.readline().split()[1])
            return kb / 1024 / 1024
        if system == "Darwin":
            return int(run(["sysctl", "-n", "hw.memsize"])) / 1024**3
        if system == "Windows":

            class Status(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            s = Status()
            s.dwLength = ctypes.sizeof(Status)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
            return s.ullTotalPhys / 1024**3
    except Exception:
        return None
    return None


def main() -> int:
    results = []  # (label, status, detail) with status in {"OK", "WARN", "FAIL"}

    v = sys.version_info
    ok = (v.major, v.minor) >= MIN_PYTHON
    results.append(("Python", "OK" if ok else "FAIL", f"{v.major}.{v.minor}.{v.micro} (need >= {MIN_PYTHON[0]}.{MIN_PYTHON[1]})"))

    git = run(["git", "--version"])
    results.append(("Git", "OK" if git else "FAIL", git or "not found"))

    docker = run(["docker", "--version"])
    results.append(("Docker", "OK" if docker else "FAIL", docker or "not found"))
    if docker:
        daemon = run(["docker", "info", "--format", "{{.ServerVersion}}"])
        results.append(("Docker daemon", "OK" if daemon else "FAIL", f"running (server {daemon})" if daemon else "not running, start Docker"))
        compose = run(["docker", "compose", "version"])
        results.append(("Docker Compose", "OK" if compose else "FAIL", compose or "plugin not found"))

    ram = ram_gb()
    if ram is None:
        results.append(("RAM", "WARN", "could not be detected"))
    else:
        status = "OK" if ram >= MIN_RAM_GB - 0.5 else "WARN"
        results.append(("RAM", status, f"{ram:.1f} GB (recommended >= {MIN_RAM_GB} GB; use the light stack otherwise)"))

    free = shutil.disk_usage(os.getcwd()).free / 1024**3
    results.append(("Free disk", "OK" if free >= MIN_DISK_GB else "WARN", f"{free:.0f} GB (recommended >= {MIN_DISK_GB} GB)"))

    results.append(("Platform", "OK", f"{platform.system()} {platform.machine()}"))

    width = max(len(r[0]) for r in results)
    for label, status, detail in results:
        print(f"[{status:<4}] {label:<{width}}  {detail}")

    failed = [r for r in results if r[1] == "FAIL"]
    if failed:
        print("\nFix the items marked FAIL before the next session.")
        return 1
    print("\nEnvironment looks good.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
