"""Read-only hardware inventory for the Phase 06A benchmark."""

import ctypes
import os
import platform
import shutil
import subprocess
from importlib.metadata import version
from pathlib import Path


def available_ram() -> int | None:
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
        return int(state.avail_phys) if kernel.GlobalMemoryStatusEx(ctypes.byref(state)) else None
    if hasattr(os, "sysconf"):
        try:
            return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        except (ValueError, OSError):
            pass
    return None


def cpu_inventory() -> dict:
    cpu = {"manufacturer": None, "model": platform.processor() or None, "physical_cores": None}
    if os.name == "nt":
        import winreg
        from ctypes import wintypes

        try:
            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            ) as key:
                cpu["manufacturer"] = winreg.QueryValueEx(key, "VendorIdentifier")[0].strip()
                cpu["model"] = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        query = kernel.GetLogicalProcessorInformationEx
        query.argtypes = (wintypes.DWORD, ctypes.c_void_p, ctypes.POINTER(wintypes.DWORD))
        size = wintypes.DWORD()
        query(0, None, ctypes.byref(size))
        if size.value:
            buf = ctypes.create_string_buffer(size.value)
            if query(0, buf, ctypes.byref(size)):
                offset, cores = 0, 0
                while offset + 8 <= size.value:
                    length = int.from_bytes(buf.raw[offset + 4 : offset + 8], "little")
                    if length < 8 or offset + length > size.value:
                        break
                    cores += 1
                    offset += length
                cpu["physical_cores"] = cores if offset == size.value else None
    elif Path("/proc/cpuinfo").is_file():
        topology = set()
        for block in Path("/proc/cpuinfo").read_text().split("\n\n"):
            fields = {
                name.strip(): value.strip()
                for name, sep, value in (line.partition(":") for line in block.splitlines())
                if sep
            }
            if "physical id" in fields and "core id" in fields:
                topology.add((fields["physical id"], fields["core id"]))
            cpu["model"] = fields.get("model name", cpu["model"])
            cpu["manufacturer"] = fields.get("vendor_id", cpu["manufacturer"])
        cpu["physical_cores"] = len(topology) or None
    return cpu


def command_observation(name: str, *args: str) -> dict:
    executable = shutil.which(name)
    if executable is None:
        return {"available": False}
    try:
        result = subprocess.run(
            [executable, *args],
            capture_output=True,
            timeout=8,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {"available": True, "error_type": type(exc).__name__}

    def decode(payload: bytes) -> str:
        # wsl.exe commonly writes UTF-16LE when output is redirected.
        encoding = "utf-16-le" if b"\x00" in payload else "utf-8"
        return payload.decode(encoding, errors="replace").strip("\ufeff\r\n ")

    return {
        "available": True,
        "exit_code": result.returncode,
        "stdout": decode(result.stdout),
        "stderr": decode(result.stderr),
    }


def hardware_report(root: Path) -> dict:
    import tensorflow as tf

    from src.models.resources import host_information

    report = host_information()
    logical = tf.config.list_logical_devices()
    execution = {"tested": False, "reason": "No logical GPU in the active TensorFlow runtime"}
    if any(device.device_type == "GPU" for device in logical):
        try:
            with tf.device("/GPU:0"):
                tensor = tf.linalg.matmul(tf.ones((16, 16)), tf.ones((16, 16)))
                actual = tensor.device
                tensor.numpy()
            execution = {
                "tested": True,
                "actual_device": actual,
                "gpu_execution_confirmed": "GPU:0" in actual,
            }
        except (RuntimeError, tf.errors.OpError) as exc:
            execution = {
                "tested": True,
                "gpu_execution_confirmed": False,
                "error_type": type(exc).__name__,
            }
    return {
        **report,
        **cpu_inventory(),
        "available_ram_bytes": available_ram(),
        "workspace_disk": dict(shutil.disk_usage(root)._asdict()),
        "tensorflow_logical_devices": [device.name for device in logical],
        "tensorflow_cuda_build": tf.test.is_built_with_cuda(),
        "tensorflow_compile_environment": dict(tf.sysconfig.get_build_info()),
        "tensorflow_gpu_operation": execution,
        "driver_inventory": command_observation(
            "nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"
        ),
        "wsl_status": command_observation("wsl.exe", "--status") if os.name == "nt" else None,
        "installed_dependencies": {
            name: version(name)
            for name in (
                "tensorflow",
                "keras",
                "numpy",
                "PyYAML",
                "matplotlib",
                "pandas",
                "scikit-learn",
                "scipy",
                "streamlit",
                "pytest",
                "pytest-cov",
                "ruff",
            )
        },
        "dependency_files": ["requirements.txt", "requirements-model.txt", "requirements-dev.txt"],
    }
