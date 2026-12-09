"""Endpoints de svc-vision con un clasificador falso: no carga el modelo real."""

import io
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import main
from app.vision import ImagenIlegible, ResultadoClasificacion

client = TestClient(main.app)


class ClasificadorFalso:
    modelo_version = "aguacate-prueba-v1"

    def __init__(self, error: Exception | None = None):
        self.error = error

    def clasificar(self, imagen: bytes) -> ResultadoClasificacion:
        if self.error:
            raise self.error
        return ResultadoClasificacion(
            "rona", 0.9132, {"antracnosis": 0.0611, "sano": 0.0257, "rona": 0.9132}
        )


@pytest.fixture
def clasificador():
    falso = ClasificadorFalso()
    with patch.object(main, "obtener_clasificador", return_value=falso):
        yield falso


def jpg() -> bytes:
    salida = io.BytesIO()
    Image.new("RGB", (8, 8), (90, 140, 60)).save(salida, "JPEG")
    return salida.getvalue()


def enviar(contenido: bytes, nombre="fruto.jpg", tipo="image/jpeg"):
    return client.post("/diagnostico", files={"imagen": (nombre, contenido, tipo)})


def test_diagnostico_correcto(clasificador):
    resp = enviar(jpg())

    assert resp.status_code == 200
    assert resp.json() == {
        "clase": "rona",
        "nombre": "Roña",
        "confianza": 0.9132,
        "probabilidades": {"antracnosis": 0.0611, "sano": 0.0257, "rona": 0.9132},
        "modelo_version": "aguacate-prueba-v1",
    }


def test_registra_un_log_estructurado(clasificador):
    with patch.object(main, "registrar") as espia:
        enviar(jpg())

    evento = espia.call_args.args[0]
    campos = espia.call_args.kwargs
    assert evento == "diagnostico_respuesta"
    assert (campos["clase"], campos["confianza"]) == ("rona", 0.9132)
    assert campos["modelo_version"] == "aguacate-prueba-v1"
    assert isinstance(campos["duracion_ms"], int)


def test_rechaza_lo_que_no_es_jpg_ni_png(clasificador):
    resp = enviar(b"GIF89a....", nombre="x.gif", tipo="image/gif")

    assert resp.status_code == 400
    assert resp.json()["error"] == "imagen_invalida"


def test_rechaza_mas_de_5_mb(clasificador):
    resp = enviar(b"\xff\xd8\xff" + b"0" * (5 * 1024 * 1024))

    assert resp.status_code == 400
    assert "5 MB" in resp.json()["detalle"]


def test_imagen_ilegible_es_400():
    falso = ClasificadorFalso(error=ImagenIlegible("No se pudo leer la imagen."))
    with patch.object(main, "obtener_clasificador", return_value=falso):
        resp = enviar(jpg())

    assert resp.status_code == 400
    assert resp.json() == {"error": "imagen_invalida", "detalle": "No se pudo leer la imagen."}


def test_sin_modelo_es_503():
    with patch.object(main, "obtener_clasificador", return_value=None):
        resp = enviar(jpg())

    assert resp.status_code == 503
    assert resp.json()["error"] == "modelo_no_disponible"


def test_sin_imagen_es_422(clasificador):
    assert client.post("/diagnostico").status_code == 422


def test_health_dice_si_el_modelo_esta_cargado(clasificador):
    assert client.get("/health").json() == {
        "status": "ok",
        "modelo_disponible": True,
        "modelo_version": "aguacate-prueba-v1",
    }
