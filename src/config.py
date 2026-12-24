from pathlib import Path
from typing import Any

import yaml


def load_camera_configs(config_path: str | Path = "config/cameras.yaml") -> list[dict[str, Any]]:
    """Membaca daftar konfigurasi Camera dari file YAML."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"File konfigurasi tidak ditemukan: {path}")

    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    cameras = data.get("cameras", [])
    if not isinstance(cameras, list):
        raise ValueError("Field 'cameras' di YAML harus berupa list.")
    return cameras


def get_camera_config(camera_id: str, config_path: str | Path = "config/cameras.yaml") -> dict[str, Any]:
    """Mengambil konfigurasi satu Camera berdasarkan ID."""
    for cam in load_camera_configs(config_path):
        if cam.get("id") == camera_id:
            return cam
    raise KeyError(f"Camera dengan id '{camera_id}' tidak ditemukan di {config_path}.")
