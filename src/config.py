from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"


@dataclass
class GPUInfo:
    available: bool
    name: str
    total_vram_mb: int
    used_vram_mb: int
    free_vram_mb: int

    @property
    def total_vram_gb(self) -> float:
        return round(self.total_vram_mb / 1024.0, 1)


def detect_gpu() -> GPUInfo:
    """Détecte le GPU NVIDIA actif et sa mémoire VRAM via nvidia-smi."""
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        line = result.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in line.split(",")]
        return GPUInfo(
            available=True,
            name=parts[0],
            total_vram_mb=int(float(parts[1])),
            used_vram_mb=int(float(parts[2])),
            free_vram_mb=int(float(parts[3])),
        )
    except Exception:
        return GPUInfo(
            available=False,
            name="CPU uniquement (Aucun GPU NVIDIA détecté)",
            total_vram_mb=0,
            used_vram_mb=0,
            free_vram_mb=0,
        )


class AppConfig:
    """Gestionnaire de configuration central avec support multi-profils GPU (RTX 3070 8GB / RTX 5070 16GB)."""

    def __init__(self, config_path: Path = DEFAULT_CONFIG_PATH, profile_override: Optional[str] = None):
        self.config_path = Path(config_path)
        with open(self.config_path, "r", encoding="utf-8") as f:
            self.raw: Dict[str, Any] = yaml.safe_load(f)

        self.gpu_info = detect_gpu()

        # Si aucun override manuel n'est passé, mais qu'on détecte une carte >= 14 Go VRAM (ex: future RTX 5070 16GB),
        # on peut basculer automatiquement ou respecter le profil choisi.
        if profile_override and profile_override in self.raw.get("profiles", {}):
            self.active_profile_key = profile_override
        elif self.gpu_info.available and self.gpu_info.total_vram_mb >= 14000:
            self.active_profile_key = "rtx5070_16gb"
        else:
            self.active_profile_key = self.raw.get("active_profile", "rtx3070_8gb")

        self._ensure_directories()

    @property
    def profiles(self) -> Dict[str, Any]:
        return self.raw.get("profiles", {})

    @property
    def profile(self) -> Dict[str, Any]:
        return self.profiles.get(self.active_profile_key, self.profiles["rtx3070_8gb"])

    @property
    def ocr_settings(self) -> Dict[str, Any]:
        merged = dict(self.raw.get("ocr_settings", {}))
        merged.update(self.profile.get("ocr", {}))
        return merged

    @property
    def llm_settings(self) -> Dict[str, Any]:
        merged = dict(self.raw.get("llm_settings", {}))
        merged.update(self.profile.get("llm", {}))
        merged["keep_alive"] = self.profile.get("ollama_keep_alive", "5m")
        return merged

    @property
    def rag_settings(self) -> Dict[str, Any]:
        return dict(self.raw.get("rag_settings", {}))

    @property
    def unload_between_phases(self) -> bool:
        return bool(self.profile.get("unload_between_phases", True))

    def get_path(self, key: str) -> Path:
        rel = self.raw.get("paths", {}).get(key, f"data/{key}")
        p = PROJECT_ROOT / rel
        p.mkdir(parents=True, exist_ok=True)
        return p

    def _ensure_directories(self) -> None:
        for key in self.raw.get("paths", {}):
            self.get_path(key)

    def set_profile(self, profile_key: str, persist: bool = False) -> None:
        if profile_key not in self.profiles:
            raise ValueError(f"Profil inconnu : {profile_key}. Profils disponibles : {list(self.profiles.keys())}")
        self.active_profile_key = profile_key
        if persist:
            self.raw["active_profile"] = profile_key
            with open(self.config_path, "w", encoding="utf-8") as f:
                yaml.safe_dump(self.raw, f, allow_unicode=True, sort_keys=False)
