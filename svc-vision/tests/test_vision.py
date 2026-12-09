"""Clasificador ONNX (app.vision). Casi todas las pruebas usan una sesión falsa de
onnxruntime y un `.onnx` de bytes cualquiera con su sha256; la última carga el modelo real."""

import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from app import vision
from app.vision import CLASES, ClasificadorOnnx, ImagenIlegible, ModeloNoDisponible

MODELO_REAL = Path(__file__).resolve().parent.parent / "modelos" / "vision-v1.onnx"


def metadatos(**cambios) -> dict:
    """Como el vision-v1.json real (orden de salida: antracnosis, sano, rona)."""
    meta = {
        "modelo_version": "aguacate-prueba-v1",
        "sha256": "",
        "clases": ["antracnosis", "sano", "rona"],
        "entrada": {"nombre": "imagen", "forma": [None, 224, 224, 3], "layout": "NHWC"},
        "salida": {"nombre": "probabilidades", "forma": [None, 3], "softmax": True},
        "preprocesamiento": {
            "interpolacion": "nearest",
            "escala": 1 / 255,
            "media": None,
            "desviacion": None,
        },
    }
    meta.update(cambios)
    return meta


class SesionFalsa:
    """Sustituye a onnxruntime.InferenceSession: devuelve `salida` y guarda la entrada."""

    salida: list[float] = [0.2, 0.5, 0.3]
    ultima = None

    def __init__(self, ruta, providers):
        assert providers == ["CPUExecutionProvider"]
        type(self).ultima = self
        self.recibido = None

    def run(self, salidas, entradas):
        assert salidas == ["probabilidades"]
        [(nombre, lote)] = entradas.items()
        assert nombre == "imagen"
        self.recibido = lote
        return [np.array([type(self).salida], dtype=np.float32)]


@pytest.fixture
def modelo(tmp_path, monkeypatch):
    """Escribe un .onnx falso con su .json; devuelve una función para cambiar el .json."""
    monkeypatch.setattr(vision.ort, "InferenceSession", SesionFalsa)
    ruta = tmp_path / "vision-v1.onnx"
    ruta.write_bytes(b"no es un modelo de verdad")

    def escribir(valores=(0.2, 0.5, 0.3), sha256=None, **cambios) -> Path:
        monkeypatch.setattr(SesionFalsa, "salida", list(valores))
        meta = metadatos(**cambios)
        meta["sha256"] = sha256 or hashlib.sha256(ruta.read_bytes()).hexdigest()
        ruta.with_suffix(".json").write_text(json.dumps(meta), encoding="utf-8")
        return ruta

    return escribir


def png(ancho=10, alto=6, color=(51, 102, 255)) -> bytes:
    salida = io.BytesIO()
    Image.new("RGB", (ancho, alto), color).save(salida, "PNG")
    return salida.getvalue()


def test_mapea_las_clases_en_el_orden_del_json(modelo):
    clasificador = ClasificadorOnnx(modelo(valores=(0.1, 0.2, 0.7)))

    resultado = clasificador.clasificar(png())

    assert resultado.probabilidades == {"antracnosis": 0.1, "sano": 0.2, "rona": 0.7}
    assert (resultado.clase, resultado.confianza) == ("rona", 0.7)
    assert clasificador.modelo_version == "aguacate-prueba-v1"


def test_con_logits_aplica_softmax(modelo):
    salida = {"nombre": "probabilidades", "forma": [None, 3], "softmax": False}
    clasificador = ClasificadorOnnx(modelo(valores=(2.0, 0.5, -1.0), salida=salida))

    resultado = clasificador.clasificar(png())

    esperado = np.exp([2.0, 0.5, -1.0]) / np.exp([2.0, 0.5, -1.0]).sum()
    for clase, p in zip(["antracnosis", "sano", "rona"], esperado, strict=True):
        assert resultado.probabilidades[clase] == pytest.approx(p, abs=1e-4)
    assert resultado.clase == "antracnosis"


def test_el_redondeo_suma_1_y_no_cambia_la_clase(modelo):
    clasificador = ClasificadorOnnx(modelo(valores=(0.33333, 0.33333, 0.33334)))

    resultado = clasificador.clasificar(png())

    assert resultado.probabilidades == {"antracnosis": 0.3333, "sano": 0.3333, "rona": 0.3334}
    assert math.isclose(sum(resultado.probabilidades.values()), 1, abs_tol=1e-9)
    assert resultado.clase == "rona"


def test_preprocesa_a_224x224_rgb_de_0_a_1(modelo):
    clasificador = ClasificadorOnnx(modelo())

    clasificador.clasificar(png(ancho=640, alto=480, color=(255, 0, 51)))

    lote = SesionFalsa.ultima.recibido
    assert lote.shape == (1, 224, 224, 3) and lote.dtype == np.float32
    assert lote[0, 0, 0].tolist() == pytest.approx([1.0, 0.0, 0.2])


def test_imagen_rota_es_ilegible(modelo):
    clasificador = ClasificadorOnnx(modelo())

    with pytest.raises(ImagenIlegible):
        clasificador.clasificar(b"\x89PNG\r\n\x1a\n" + b"basura")


@pytest.mark.parametrize(
    ("preparar", "motivo"),
    [
        (lambda m, r: r.unlink(), "sin_archivo_onnx"),
        (lambda m, r: r.with_suffix(".json").unlink(), "sin_archivo_json"),
        (lambda m, r: m(sha256="0" * 64), "sha256_distinto"),
        (lambda m, r: m(clases=["a", "b", "c"]), "metadatos_invalidos"),
    ],
)
def test_modelo_no_disponible(modelo, preparar, motivo):
    ruta = modelo()
    preparar(modelo, ruta)

    with pytest.raises(ModeloNoDisponible) as error:
        ClasificadorOnnx(ruta)
    assert error.value.motivo == motivo


def test_modelo_real_carga_y_clasifica():
    """El vision-v1.onnx del repo: su sha256 coincide con el .json y onnxruntime lo corre."""
    clasificador = ClasificadorOnnx(MODELO_REAL)

    resultado = clasificador.clasificar(png(ancho=300, alto=300, color=(60, 110, 40)))

    assert clasificador.modelo_version == "aguacate-vgg16-v1"
    assert set(resultado.probabilidades) == set(CLASES)
    assert math.isclose(sum(resultado.probabilidades.values()), 1, abs_tol=1e-9)
    assert resultado.clase in CLASES
