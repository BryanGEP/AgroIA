"""Logs estructurados de /chat: una linea JSON por peticion.

Cada linea es un objeto JSON completo, para que se pueda leer con
`docker compose logs svc-agente` y tambien procesar con herramientas (jq, Loki,
ELK, etc.) sin parsear texto libre.

Nunca guarda el texto de las preguntas ni de las respuestas (pueden traer datos
personales): solo la sesion anonima, longitudes, herramientas usadas, tokens y duracion.
Aunque se pase alguno de los campos de TEXTO_PROHIBIDO, registrar() lo descarta.

Ejemplo (una sola linea en el log; aqui se muestra con saltos para leerla):

    {"evento": "chat_respuesta", "fecha": "2026-12-08T18:00:00.000Z",
     "session_id": "...", "largo_pregunta": 42, "largo_respuesta": 610,
     "herramientas": ["Herramienta: clima (Open-Meteo)"], "documentos_citados": 2,
     "modelo": "openai/gpt-oss-120b", "proveedor": "groq",
     "tokens_entrada": 2450, "tokens_salida": 180, "tokens_totales": 2630,
     "llamadas_llm": 2, "duracion_ms": 3120}
"""

import json
import logging
import sys
from datetime import UTC, datetime

# Logger propio con su handler: uvicorn solo configura sus loggers, asi que sin
# esto los INFO de la aplicacion no saldrian en la consola ni en Docker.
logger = logging.getLogger("agroia.chat")
if not logger.handlers:
    _handler = logging.StreamHandler(sys.stdout)
    _handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False

# Campos con texto del usuario o del modelo: nunca llegan al log.
TEXTO_PROHIBIDO = frozenset(
    {"pregunta", "response", "respuesta", "message", "mensaje", "historial"}
)


def registrar(evento: str, nivel: int = logging.INFO, **campos) -> dict:
    """Escribe una linea JSON con el evento, la fecha UTC y los campos dados, sin los de
    TEXTO_PROHIBIDO.

    Devuelve el registro (util para las pruebas).
    """
    registro = {
        "evento": evento,
        "fecha": datetime.now(UTC)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z"),
        **{k: v for k, v in campos.items() if k not in TEXTO_PROHIBIDO},
    }
    logger.log(nivel, json.dumps(registro, ensure_ascii=False, default=str))
    return registro
