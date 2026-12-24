"""Measure CPU and CUDA tensor execution in the active interpreter."""

from importlib.metadata import PackageNotFoundError, version
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Any


def inspect() -> dict[str, Any]:
    report: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "free_disk_bytes": shutil.disk_usage(Path.cwd()).free,
        "packages": {},
        "torch_cpu": "unavailable",
        "torch_cuda": "unavailable",
    }
    for package in ("numpy", "pyarrow", "scikit-learn", "torch", "torch-geometric", "xgboost"):
        try:
            report["packages"][package] = version(package)
        except PackageNotFoundError:
            continue
    if shutil.which("nvidia-smi"):
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.free",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=False,
        )
        report["nvidia"] = proc.stdout.strip().splitlines() if proc.returncode == 0 else []
    try:
        import numpy as np
        a = np.arange(4).reshape(2, 2)
        report["numpy_cpu_sum"] = int((a @ a).sum())
    except ImportError:
        pass
    try:
        import torch
    except (ImportError, OSError) as error:
        report["torch_error"] = str(error)
        return report
    report["torch_cuda_runtime"] = torch.version.cuda
    for device in ("cpu", "cuda"):
        if device == "cuda" and not torch.cuda.is_available():
            continue
        try:
            tensor = torch.arange(4, device=device, dtype=torch.float32).reshape(2, 2)
            report[f"torch_{device}"] = "passed" if (tensor @ tensor).sum().item() == 22 else "failed"
        except RuntimeError as error:
            report[f"torch_{device}"] = "failed"
            report[f"{device}_error"] = str(error)
    return report


def accepted(report: dict[str, Any]) -> bool:
    return report["torch_cpu"] == "passed" and (
        report["torch_cuda"] == "passed" or
        not report.get("nvidia") and report["torch_cuda"] == "unavailable"
    )
