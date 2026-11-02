from __future__ import annotations

import gc
import logging
from typing import Optional
import urllib.request
import json

from src.config import detect_gpu, GPUInfo

logger = logging.getLogger(__name__)


def clear_torch_vram() -> GPUInfo:
    """Libère la mémoire cache CUDA PyTorch et force le garbage collector Python."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except ImportError:
        pass
    gc.collect()
    info = detect_gpu()
    logger.info(
        f"VRAM après nettoyage PyTorch : {info.used_vram_mb} Mo utilisés / {info.free_vram_mb} Mo libres (sur {info.total_vram_mb} Mo)"
    )
    return info


def unload_ollama_models(ollama_host: str = "http://127.0.0.1:11434") -> None:
    """Décharge les modèles actuellement chargés en VRAM par Ollama (utile sur RTX 3070 8 Go avant de lancer l'OCR)."""
    try:
        req = urllib.request.Request(f"{ollama_host.rstrip('/')}/api/ps", method="GET")
        with urllib.request.urlopen(req, timeout=3) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        running_models = data.get("models", [])
        for m in running_models:
            model_name = m.get("name")
            if not model_name:
                continue
            payload = json.dumps({"model": model_name, "keep_alive": 0}).encode("utf-8")
            unload_req = urllib.request.Request(
                f"{ollama_host.rstrip('/')}/api/generate",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(unload_req, timeout=5) as _:
                pass
            logger.info(f"Modèle Ollama '{model_name}' déchargé de la VRAM.")
    except Exception as e:
        logger.debug(f"Aucun modèle Ollama à décharger ou serveur non démarré : {e}")
