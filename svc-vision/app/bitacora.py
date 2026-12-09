"""Logs estructurados de svc-vision: una línea JSON por evento (igual que svc-agente)."""

import json
import logging
import sys
from datetime import datetime, timezone

# Logger propio con su handler: uvicorn solo configura sus loggers.
logger = logging.getLogger("agroia.vision")
if not logger.handlers:
    _handler = logging.StreamHandler(sys.stdout)
    _handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False


def registrar(evento: str, nivel: int = logging.INFO, **campos) -> dict:
    """Escribe una línea JSON con el evento, la fecha UTC y los campos dados."""
    registro = {
        "evento": evento,
        "fecha": datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
        **campos,
    }
    logger.log(nivel, json.dumps(registro, ensure_ascii=False, default=str))
    return registro
