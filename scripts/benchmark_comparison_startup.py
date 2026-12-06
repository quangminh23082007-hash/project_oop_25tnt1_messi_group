"""Measure real bundle loading and comparison validation in a fresh process.

Run from the repository root:
    python scripts/benchmark_comparison_startup.py

Requires the configured legacy bundles. This script never trains models or
changes artifacts. Peak RSS is sampled, so it is an estimate.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.integration import _load_pretrained_comparison_service


def _rss_bytes() -> int:
    if sys.platform == "win32":
        import ctypes

        class Counters(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        psapi.GetProcessMemoryInfo.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong)
        psapi.GetProcessMemoryInfo.restype = ctypes.c_int
        if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            raise OSError("Cannot query process RSS")
        return counters.WorkingSetSize
    statm = Path("/proc/self/statm")
    if statm.is_file():
        return int(statm.read_text(encoding="ascii").split()[1]) * os.sysconf("SC_PAGE_SIZE")
    raise OSError("Process RSS measurement is not supported on this platform")


def main() -> int:
    initial_rss = _rss_bytes()
    peak_rss = initial_rss
    stop = threading.Event()

    def sample_rss() -> None:
        nonlocal peak_rss
        while not stop.wait(0.02):
            peak_rss = max(peak_rss, _rss_bytes())

    sampler = threading.Thread(target=sample_rss, daemon=True)
    started = time.perf_counter()
    sampler.start()
    try:
        comparison = _load_pretrained_comparison_service()
    finally:
        stop.set()
        sampler.join()

    current_rss = _rss_bytes()
    peak_rss = max(peak_rss, current_rss)
    errors = {**comparison._model_errors, **comparison._compatibility_errors}
    print(json.dumps({
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "comparison_startup_seconds": round(comparison.startup_seconds, 3),
        "validation_seconds_by_model": {
            name: round(seconds, 3)
            for name, seconds in comparison.validation_seconds.items()
        },
        "rss_before_mib": round(initial_rss / 1024**2, 2),
        "rss_after_mib": round(current_rss / 1024**2, 2),
        "sampled_peak_rss_mib": round(peak_rss / 1024**2, 2),
        "errors_by_model": errors,
    }, ensure_ascii=False, indent=2))
    return 2 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
