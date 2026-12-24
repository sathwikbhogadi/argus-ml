"""Portable peak-process memory observations where the platform exposes them."""

import ctypes
import shutil
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from threading import Event, Thread


@contextmanager
def nvidia_memory_samples() -> Iterator[list[int]]:
    """Sample device-wide used MiB for non-Torch CUDA estimators."""
    samples: list[int] = []
    command = shutil.which("nvidia-smi")
    if command is None:
        yield samples
        return
    stop = Event()

    def sample() -> None:
        while not stop.is_set():
            try:
                result = subprocess.run(
                    [command, "-i", "0", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=3, check=True,
                )
                samples.append(int(result.stdout.strip()))
            except (ValueError, OSError, subprocess.SubprocessError):
                return
            stop.wait(0.5)

    sampler = Thread(target=sample, daemon=True)
    sampler.start()
    try:
        yield samples
    finally:
        stop.set()
        sampler.join(timeout=4)


def peak_rss() -> int | None:
    if sys.platform == "win32":
        class Counters(ctypes.Structure):
            _fields_ = [
                ("size", ctypes.c_uint32), ("faults", ctypes.c_uint32),
                *[(name, ctypes.c_size_t) for name in (
                    "peak_working_set", "working_set", "peak_paged", "paged",
                    "peak_nonpaged", "nonpaged", "pagefile", "peak_pagefile",
                )],
            ]

        kernel = ctypes.WinDLL("kernel32")
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        psapi = ctypes.WinDLL("psapi")
        psapi.GetProcessMemoryInfo.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_uint32
        ]
        info = Counters()
        info.size = ctypes.sizeof(info)
        if psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(info), info.size):
            return int(info.peak_working_set)
        return None
    try:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(peak if sys.platform == "darwin" else peak * 1024)
    except ImportError:
        return None
