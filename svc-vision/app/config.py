"""Configuración de svc-vision: variables de entorno (ver .env.example de svc-agente)."""

import os
from dataclasses import dataclass, field


@dataclass
class Settings:
    # Modelo de visión (.onnx, con su .json al lado). Relativa: desde svc-vision/ (/app).
    modelo: str = field(
        default_factory=lambda: os.getenv("VISION_MODELO", "") or "modelos/vision-v1.onnx"
    )


settings = Settings()
