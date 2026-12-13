"""Observe process RSS and TensorFlow host resources."""

import ctypes
import os
import platform
import shutil
import subprocess
from pathlib import Path

import tensorflow as tf


def process_memory() -> dict:
    if os.name == "nt":
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [
                ("size", wintypes.DWORD),
                ("faults", wintypes.DWORD),
                *[
                    (name, ctypes.c_size_t)
                    for name in (
                        "peak_rss",
                        "rss",
                        "peak_paged",
                        "paged",
                        "peak_nonpaged",
                        "nonpaged",
                        "pagefile",
                        "peak_pagefile",
                    )
                ],
            ]

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        psapi.GetProcessMemoryInfo.argtypes = (
            wintypes.HANDLE,
            ctypes.POINTER(Counters),
            wintypes.DWORD,
        )
        counters = Counters()
        counters.size = ctypes.sizeof(counters)
        if not psapi.GetProcessMemoryInfo(
            kernel.GetCurrentProcess(), ctypes.byref(counters), counters.size
        ):
            raise ctypes.WinError(ctypes.get_last_error())
        return {"rss_bytes": counters.rss, "peak_rss_bytes": counters.peak_rss}
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {"peak_rss_bytes": int(peak if platform.system() == "Darwin" else peak * 1024)}


def host_memory() -> int | None:
    if os.name == "nt":

        class Status(ctypes.Structure):
            _fields_ = [
                ("length", ctypes.c_uint32),
                ("load", ctypes.c_uint32),
                *[
                    (name, ctypes.c_uint64)
                    for name in (
                        "total_phys",
                        "avail_phys",
                        "total_page",
                        "avail_page",
                        "total_virtual",
                        "avail_virtual",
                        "reserved",
                    )
                ],
            ]

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GlobalMemoryStatusEx.argtypes = (ctypes.POINTER(Status),)
        state = Status()
        state.length = ctypes.sizeof(state)
        if kernel.GlobalMemoryStatusEx(ctypes.byref(state)):
            return int(state.total_phys)
        return None
    if hasattr(os, "sysconf"):
        try:
            return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        except (ValueError, OSError):
            pass
    return None


def host_information() -> dict:
    executable = shutil.which("nvidia-smi")
    adapters = []
    if executable:
        try:
            result = subprocess.run(
                [str(Path(executable)), "--query-gpu=name,memory.total", "--format=csv,noheader"],
                check=True,
                capture_output=True,
                text=True,
                timeout=10,
            )
            adapters = result.stdout.strip().splitlines()
        except (OSError, subprocess.SubprocessError):
            pass
    return {
        "os": platform.platform(),
        "logical_cpu_count": os.cpu_count(),
        "cpu_identifier": platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER"),
        "physical_ram_bytes": host_memory(),
        "nvidia_adapter_inventory": adapters,
        "tensorflow_physical_devices": [
            device.name for device in tf.config.list_physical_devices()
        ],
        "tensorflow_gpu_count": len(tf.config.list_physical_devices("GPU")),
        "python": platform.python_version(),
        "tensorflow": tf.__version__,
        "keras": tf.keras.__version__,
    }
