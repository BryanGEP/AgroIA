"""POST /diagnostico del agente: reenvia la foto a svc-vision. svc-vision se simula con
httpx.MockTransport; nunca se levanta el servicio real."""
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

from app import main
from app.config import settings

client = TestClient(main.app)

RESULTADO = {
    "clase": "rona",
    "nombre": "Roña",
    "confianza": 0.9132,
    "probabilidades": {"antracnosis": 0.0611, "sano": 0.0257, "rona": 0.9132},
    "modelo_version": "aguacate-vgg16-v1",
}


def con_vision(manejador):
    """Parchea httpx.AsyncClient de app.main para que use `manejador` como svc-vision."""
    original = httpx.AsyncClient

    def fabrica(**kwargs):
        return original(transport=httpx.MockTransport(manejador), **kwargs)

    return patch.object(main.httpx, "AsyncClient", side_effect=fabrica)


def enviar(contenido=b"\xff\xd8\xff foto"):
    return client.post("/diagnostico", files={"imagen": ("fruto.jpg", contenido, "image/jpeg")})


def test_reenvia_la_foto_y_devuelve_el_resultado():
    recibido = {}

    def vision(request: httpx.Request):
        recibido["url"] = str(request.url)
        recibido["tipo"] = request.headers["content-type"]
        recibido["cuerpo"] = request.content
        return httpx.Response(200, json=RESULTADO)

    with con_vision(vision):
        resp = enviar()

    assert resp.status_code == 200
    assert resp.json() == RESULTADO
    assert recibido["url"] == settings.vision_url.rstrip("/") + "/diagnostico"
    assert recibido["tipo"].startswith("multipart/form-data; boundary=")
    assert b"\xff\xd8\xff foto" in recibido["cuerpo"]


def test_los_errores_de_vision_pasan_tal_cual():
    error = {"error": "imagen_invalida", "detalle": "Solo se aceptan imágenes JPG o PNG."}
    with con_vision(lambda request: httpx.Response(400, json=error)):
        resp = enviar(b"GIF89a")

    assert resp.status_code == 400
    assert resp.json() == error


def test_vision_caido_es_503():
    def vision(request):
        raise httpx.ConnectError("sin conexion", request=request)

    with con_vision(vision):
        resp = enviar()

    assert resp.status_code == 503
    assert resp.json()["error"] == "vision_no_disponible"


def test_cuerpo_demasiado_grande_no_se_reenvia():
    llamado = []
    with con_vision(lambda request: llamado.append(1) or httpx.Response(200, json=RESULTADO)):
        resp = enviar(b"\xff\xd8\xff" + b"0" * (6 * 1024 * 1024))

    assert resp.status_code == 400
    assert llamado == []
