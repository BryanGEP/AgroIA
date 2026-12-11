"""Microservicio FastAPI que expone el agente AgroIA mediante POST /chat.

Tambien reenvia POST /diagnostico a svc-vision (modelo de vision) para el panel de
diagnosticos de la web.
"""
import logging
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app import rag
from app.agent import AgentError, chat_with_sources
from app.bitacora import registrar
from app.config import settings
from app.mcp_servidor import crear_servidor
from app.sessions import reply_with_session

# Maximo de mensajes de historial que acepta /chat en una peticion.
MAX_HISTORY = 50


# Servidor MCP de AgroIA (app/mcp_servidor.py), en /mcp/ de esta misma app: el agente lo
# usa como cliente MCP (app/agent.py) y comparte los modelos ya cargados.
servidor_mcp = crear_servidor()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # En segundo plano: el servicio acepta peticiones mientras carga el modelo.
    threading.Thread(target=rag.precargar, daemon=True).start()
    async with servidor_mcp.session_manager.run():
        yield


app = FastAPI(title="AgroIA - svc-agente", version="0.1.0", lifespan=lifespan)
app.mount("/mcp", servidor_mcp.streamable_http_app())

# CORS abierto para pruebas locales (ajustar en produccion).
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    session_id: str | None = None
    # Opcional. Si viene, el agente usa este historial y el servidor no guarda nada.
    # Si no viene, se usa la memoria del servidor por session_id (CLI y demo web).
    history: list[HistoryMessage] | None = Field(default=None, max_length=MAX_HISTORY)


class ChatResponse(BaseModel):
    response: str
    session_id: str
    # Fuentes de la base de conocimiento que consulto el agente para responder.
    # Vacia si no busco (saludos, temas no tecnicos) o si la base no estaba disponible.
    fuentes: list[str] = []


@app.get("/health")
def health():
    """Comprobacion de estado del servicio."""
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat_endpoint(req: ChatRequest):
    """Recibe un mensaje y devuelve la respuesta del agente.

    Con `history`, el agente responde con ese contexto y no se guarda nada en el
    servidor. Sin `history`, se usa y se actualiza la memoria del `session_id`.
    """
    session_id = req.session_id or str(uuid.uuid4())
    inicio = time.perf_counter()
    try:
        if req.history is not None:
            reply = chat_with_sources(req.message, [m.model_dump() for m in req.history])
        else:
            reply = reply_with_session(req.message, session_id)
    except AgentError as exc:
        registrar(
            "chat_error",
            logging.ERROR,
            session_id=session_id,
            largo_pregunta=len(req.message),
            error=str(exc),
            modelo=settings.llm_model,
            proveedor=settings.llm_provider,
            duracion_ms=_ms_desde(inicio),
        )
        raise HTTPException(
            status_code=503,
            detail="El servicio de IA no está disponible, intenta más tarde",
        )
    respuesta = ChatResponse(response=reply.answer, session_id=session_id, fuentes=reply.sources)
    uso = reply.uso
    registrar(
        "chat_respuesta",
        session_id=session_id,
        largo_pregunta=len(req.message),
        largo_respuesta=len(respuesta.response),
        herramientas=[f for f in respuesta.fuentes if f.startswith("Herramienta:")],
        documentos_citados=sum(not f.startswith("Herramienta:") for f in respuesta.fuentes),
        modelo=uso.modelo if uso else settings.llm_model,
        proveedor=uso.proveedor if uso else settings.llm_provider,
        tokens_entrada=uso.tokens_entrada if uso else None,
        tokens_salida=uso.tokens_salida if uso else None,
        tokens_totales=uso.tokens_totales if uso else None,
        llamadas_llm=uso.llamadas_llm if uso else None,
        duracion_ms=_ms_desde(inicio),
    )
    return respuesta


def _ms_desde(inicio: float) -> int:
    """Milisegundos transcurridos desde `inicio` (time.perf_counter)."""
    return round((time.perf_counter() - inicio) * 1000)


# Tope del cuerpo que se reenvia a svc-vision: la foto (5 MB) mas el sobre multipart.
MAX_CUERPO_DIAGNOSTICO = 5 * 1024 * 1024 + 64 * 1024


@app.post("/diagnostico")
async def diagnostico_endpoint(request: Request):
    """Reenvia la foto (multipart, campo `imagen`) a svc-vision y devuelve su respuesta.

    Asi el navegador solo habla con este servicio (mismo origen, sin CORS). svc-vision
    valida la imagen y responde clase, confianza y probabilidades; sus errores (400, 503)
    pasan tal cual. Si svc-vision no responde, 503 `vision_no_disponible`.
    """
    cuerpo = await request.body()
    if len(cuerpo) > MAX_CUERPO_DIAGNOSTICO:
        return JSONResponse(
            {"error": "imagen_invalida", "detalle": "La imagen no puede pesar más de 5 MB."},
            status_code=400,
        )
    try:
        async with httpx.AsyncClient(timeout=settings.vision_timeout) as cliente:
            respuesta = await cliente.post(
                settings.vision_url.rstrip("/") + "/diagnostico",
                content=cuerpo,
                headers={"Content-Type": request.headers.get("content-type", "")},
            )
        datos = respuesta.json()
    except (httpx.HTTPError, ValueError) as exc:
        registrar(
            "diagnostico_proxy_error", logging.ERROR, error=type(exc).__name__, vision_url=settings.vision_url
        )
        return JSONResponse(
            {
                "error": "vision_no_disponible",
                "detalle": "El servicio de diagnóstico no está disponible, intenta más tarde.",
            },
            status_code=503,
        )
    return JSONResponse(datos, status_code=respuesta.status_code)


# Monta el front web (index.html, styles.css, app.js) en la raiz.
# Va al final para que /health y /chat se resuelvan antes que el static files.
WEB_DIR = Path(__file__).resolve().parent.parent / "web"
app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
