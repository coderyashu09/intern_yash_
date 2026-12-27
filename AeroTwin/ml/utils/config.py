"""Configuration loader, hardware inspector, and reproducibility helpers."""

from __future__ import annotations

import os
import platform
import random
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch
import yaml

APP_ROOT = Path(os.environ.get("AEROTWIN_APP_ROOT", Path(__file__).resolve().parents[2]))
DEFAULT_CONFIG_PATH = Path(
    os.environ.get("AEROTWIN_CONFIG_PATH", APP_ROOT / "configs" / "project_config.yaml")
)


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML project configuration with environment variable overrides."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    paths = cfg.setdefault("paths", {})
    env_map = {
        "AEROTWIN_RAW_DATA_ROOT": "raw_root",
        "AEROTWIN_AIRFRANS_DIR": "airfrans_dir",
        "AEROTWIN_APP_ROOT": "app_root",
    }
    for env_key, cfg_key in env_map.items():
        val = os.environ.get(env_key)
        if val:
            paths[cfg_key] = val
    # Cloud/Linux portability: remap the original Windows D:/AeroPnn paths
    # to this checkout when they do not exist on the current machine.
    repo_root = APP_ROOT.parent
    for key, value in list(paths.items()):
        if isinstance(value, str) and value.startswith("D:/AeroPnn") and not Path(value).exists():
            suffix = value[len("D:/AeroPnn"):].lstrip("/")
            paths[key] = str(repo_root / suffix) if suffix else str(repo_root)
    return cfg


def set_seed(seed: int = 42) -> None:
    """Set reproducible seeds for Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(preferred: str = "auto") -> torch.device:
    """Select CUDA GPU if available and requested, else CPU."""
    pref = preferred.lower() if preferred else "auto"
    if pref == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


def inspect_hardware() -> dict[str, Any]:
    """Collect factual host hardware and runtime software specifications."""
    vm = psutil.virtual_memory()
    app_root = APP_ROOT
    disk = psutil.disk_usage(str(app_root.anchor or app_root))
    info: dict[str, Any] = {
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "cpu_processor": platform.processor(),
        "cpu_physical_cores": psutil.cpu_count(logical=False),
        "cpu_logical_cores": psutil.cpu_count(logical=True),
        "ram_total_gb": round(vm.total / (1024**3), 2),
        "ram_available_gb": round(vm.available / (1024**3), 2),
        "disk_total_gb": round(disk.total / (1024**3), 2),
        "disk_free_gb": round(disk.free / (1024**3), 2),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "gpus": [],
    }
    if torch.cuda.is_available():
        for idx in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(idx)
            info["gpus"].append(
                {
                    "index": idx,
                    "name": props.name,
                    "vram_total_gb": round(props.total_memory / (1024**3), 2),
                    "compute_capability": f"{props.major}.{props.minor}",
                    "cuda_version": torch.version.cuda,
                }
            )
    return info
