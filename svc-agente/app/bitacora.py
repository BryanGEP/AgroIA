"""Logs estructurados de /chat: una linea JSON por peticion.

Cada linea es un objeto JSON completo, para que se pueda leer con
`docker compose logs svc-agente` y tambien procesar con herramientas (jq, Loki,
ELK, etc.) sin parsear texto libre.

Ejemplo (una sola linea en el log; aqui se muestra con saltos para leerla):

    {"evento": "chat_respuesta", "fecha": "2026-12-08T18:00:00.000Z",
     "session_id": "...", "pregunta": "...", "response": "...", "fuentes": [...],
     "modelo": "openai/gpt-oss-120b", "proveedor": "groq",
     "tokens_entrada": 2450, "tokens_salida": 180, "tokens_totales": 2630,
     "llamadas_llm": 2, "duracion_ms": 3120}
"""
import json
import logging
import sys
from datetime import datetime, timezone

# Logger propio con su handler: uvicorn solo configura sus loggers, asi que sin
# esto los INFO de la aplicacion no saldrian en la consola ni en Docker.
logger = logging.getLogger("agroia.chat")
if not logger.handlers:
    _handler = logging.StreamHandler(sys.stdout)
    _handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False


def registrar(evento: str, nivel: int = logging.INFO, **campos) -> dict:
    """Escribe una linea JSON con el evento, la fecha UTC y los campos dados.

    Devuelve el registro (util para las pruebas).
    """
    registro = {
        "evento": evento,
        "fecha": datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
        **campos,
    }
    logger.log(nivel, json.dumps(registro, ensure_ascii=False, default=str))
    return registro
