"""svc-vision: diagnóstico de enfermedades del aguacate por foto (modelo de visión ONNX).

POST /diagnostico recibe una foto (JPG o PNG, máximo 5 MB) en el campo `imagen` y responde
la clase (`sano`, `rona` o `antracnosis`), su confianza y las probabilidades de las tres.
No guarda la imagen ni el resultado.

El navegador no llama a este servicio directamente: la web del agente (svc-agente) reenvía
la foto a POST /diagnostico (ver svc-agente/app/main.py).
"""

import logging
import threading
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Request, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app.bitacora import registrar
from app.vision import ImagenIlegible, obtener_clasificador

TAMANO_MAXIMO_IMAGEN = 5 * 1024 * 1024  # 5 MB
FIRMAS_IMAGEN = (b"\xff\xd8\xff", b"\x89PNG\r\n\x1a\n")  # JPG, PNG

# Cómo se muestra cada clase al productor.
NOMBRES = {"sano": "Sano", "rona": "Roña", "antracnosis": "Antracnosis"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Carga el modelo en segundo plano para que el primer diagnóstico no la pague.
    threading.Thread(target=obtener_clasificador, daemon=True).start()
    yield


app = FastAPI(title="AgroIA - svc-vision", version="0.1.0", lifespan=lifespan)


class ErrorApi(Exception):
    def __init__(self, status: int, error: str, detalle: str):
        super().__init__(detalle)
        self.status, self.error, self.detalle = status, error, detalle


@app.exception_handler(ErrorApi)
def _error_api(request: Request, exc: ErrorApi) -> JSONResponse:
    return JSONResponse({"error": exc.error, "detalle": exc.detalle}, status_code=exc.status)


class DiagnosticoResponse(BaseModel):
    clase: str = Field(description="sano, rona o antracnosis")
    nombre: str = Field(description="La clase como se muestra al productor")
    confianza: float = Field(description="Probabilidad de la clase elegida, de 0 a 1")
    probabilidades: dict[str, float] = Field(description="Las tres clases; suman 1")
    modelo_version: str

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "clase": "rona",
                    "nombre": "Roña",
                    "confianza": 0.9132,
                    "probabilidades": {"antracnosis": 0.0611, "sano": 0.0257, "rona": 0.9132},
                    "modelo_version": "aguacate-vgg16-v1",
                }
            ]
        }
    }


@app.get("/health")
def health():
    """Estado del servicio y si el modelo de visión está cargado."""
    clasificador = obtener_clasificador()
    return {
        "status": "ok",
        "modelo_disponible": clasificador is not None,
        "modelo_version": clasificador.modelo_version if clasificador else None,
    }


@app.post(
    "/diagnostico",
    response_model=DiagnosticoResponse,
    responses={
        400: {"description": "La imagen no es JPG o PNG, pesa más de 5 MB o no se puede leer"},
        503: {"description": "El modelo de visión no está disponible"},
    },
)
def diagnostico(imagen: UploadFile = File(description="Foto JPG o PNG del fruto, máximo 5 MB.")):
    """Clasifica la foto de un fruto de aguacate en `sano`, `rona` o `antracnosis`.

    Es orientativo: el modelo se entrenó con fotos de frutos (no de hojas) y no sustituye el
    diagnóstico de un profesional.
    """
    inicio = time.perf_counter()
    contenido = imagen.file.read(TAMANO_MAXIMO_IMAGEN + 1)
    try:
        if len(contenido) > TAMANO_MAXIMO_IMAGEN:
            raise ErrorApi(400, "imagen_invalida", "La imagen no puede pesar más de 5 MB.")
        if not contenido.startswith(FIRMAS_IMAGEN):
            raise ErrorApi(400, "imagen_invalida", "Solo se aceptan imágenes JPG o PNG.")
        clasificador = obtener_clasificador()
        if clasificador is None:
            raise ErrorApi(
                503, "modelo_no_disponible", "El modelo de diagnóstico no está disponible."
            )
        try:
            resultado = clasificador.clasificar(contenido)
        except ImagenIlegible as error:
            raise ErrorApi(400, "imagen_invalida", str(error)) from error
    except ErrorApi as error:
        registrar(
            "diagnostico_error",
            logging.WARNING,
            error=error.error,
            detalle=error.detalle,
            bytes=len(contenido),
            duracion_ms=_ms_desde(inicio),
        )
        raise

    respuesta = DiagnosticoResponse(
        clase=resultado.clase,
        nombre=NOMBRES[resultado.clase],
        confianza=resultado.confianza,
        probabilidades=resultado.probabilidades,
        modelo_version=clasificador.modelo_version,
    )
    registrar(
        "diagnostico_respuesta",
        **respuesta.model_dump(exclude={"nombre"}),
        bytes=len(contenido),
        duracion_ms=_ms_desde(inicio),
    )
    return respuesta


def _ms_desde(inicio: float) -> int:
    return round((time.perf_counter() - inicio) * 1000)
