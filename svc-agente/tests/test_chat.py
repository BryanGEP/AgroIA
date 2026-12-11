"""Tests del endpoint POST /chat. El LLM es un modelo falso: nunca se llama a Groq real."""
import json
import logging
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage

from app import bitacora
from app.bitacora import registrar
from app.config import settings
from app.main import app
from app.memory import memory
from tests.fakes import failing_model, fake_model

client = TestClient(app)


@pytest.fixture(autouse=True)
def memoria_limpia():
    memory._store.clear()
    yield
    memory._store.clear()


def test_chat_respuesta_exitosa():
    with patch("app.agent.get_llm", return_value=fake_model("Riega tu aguacate cada 3 dias.")):
        resp = client.post("/chat", json={"message": "¿Cada cuanto riego mi aguacate?"})

    assert resp.status_code == 200
    body = resp.json()
    assert body["response"] == "Riega tu aguacate cada 3 dias."
    assert "session_id" in body


def test_chat_falla_el_llm_devuelve_503():
    with patch("app.agent.get_llm", return_value=failing_model()):
        resp = client.post("/chat", json={"message": "Hola"})

    assert resp.status_code == 503
    assert resp.json()["detail"] == "El servicio de IA no está disponible, intenta más tarde"


def test_respuesta_final_vacia_devuelve_503():
    with patch("app.agent.get_llm", return_value=fake_model("   ")):
        resp = client.post("/chat", json={"message": "Hola"})

    assert resp.status_code == 503


def test_content_como_lista_de_bloques():
    respuesta = AIMessage(
        content=[
            {"type": "reasoning", "reasoning": "pensando..."},
            {"type": "text", "text": "La antracnosis es un hongo."},
        ]
    )
    with patch("app.agent.get_llm", return_value=fake_model(respuesta)):
        resp = client.post("/chat", json={"message": "¿Qué es la antracnosis?"})

    assert resp.status_code == 200
    assert resp.json()["response"] == "La antracnosis es un hongo."


def test_historial_desde_afuera_llega_al_modelo_y_no_se_guarda():
    modelo = fake_model("Para la antracnosis, cada 15 dias.")
    historial = [
        {"role": "user", "content": "Tengo manchas negras en el fruto."},
        {"role": "assistant", "content": "Parece antracnosis."},
    ]

    with patch("app.agent.get_llm", return_value=modelo):
        resp = client.post(
            "/chat",
            json={"message": "¿Cada cuanto aplico fungicida?", "history": historial, "session_id": "s1"},
        )

    assert resp.status_code == 200
    assert resp.json()["session_id"] == "s1"
    enviados = modelo.calls[0]
    assert [m.content for m in enviados[1:]] == [
        "Tengo manchas negras en el fruto.",
        "Parece antracnosis.",
        "¿Cada cuanto aplico fungicida?",
    ]
    assert isinstance(enviados[1], HumanMessage)
    assert isinstance(enviados[2], AIMessage)
    # Con historial desde afuera el servidor no guarda nada.
    assert memory.get("s1") == []


def test_historial_vacio_desde_afuera_ignora_la_memoria():
    memory.add("s1", "user", "Mensaje viejo")
    modelo = fake_model("Hola")

    with patch("app.agent.get_llm", return_value=modelo):
        client.post("/chat", json={"message": "Hola", "history": [], "session_id": "s1"})

    assert [m.content for m in modelo.calls[0][1:]] == ["Hola"]


def test_sin_historial_usa_la_memoria_del_session_id():
    modelo = fake_model("Primera respuesta.", "Segunda respuesta.")

    with patch("app.agent.get_llm", return_value=modelo):
        primera = client.post("/chat", json={"message": "Pregunta 1"}).json()
        client.post("/chat", json={"message": "Pregunta 2", "session_id": primera["session_id"]})

    segunda_llamada = [m.content for m in modelo.calls[1][1:]]
    assert segunda_llamada == ["Pregunta 1", "Primera respuesta.", "Pregunta 2"]
    assert len(memory.get(primera["session_id"])) == 4


def test_si_el_llm_falla_no_se_guarda_en_la_memoria():
    with patch("app.agent.get_llm", return_value=failing_model()):
        client.post("/chat", json={"message": "Hola", "session_id": "s2"})

    assert memory.get("s2") == []


@pytest.mark.parametrize(
    "history",
    [
        [{"role": "system", "content": "x"}],
        [{"role": "user", "content": ""}],
        [{"role": "user", "content": "x"}] * 51,
    ],
)
def test_historial_invalido_se_rechaza(history):
    with patch("app.agent.get_llm", return_value=fake_model("no deberia llamarse")):
        resp = client.post("/chat", json={"message": "Hola", "history": history})

    assert resp.status_code == 422


def _respuesta_con_uso(texto: str, entrada: int, salida: int) -> AIMessage:
    """AIMessage como los de Groq: con usage_metadata y el modelo en response_metadata."""
    return AIMessage(
        content=texto,
        usage_metadata={"input_tokens": entrada, "output_tokens": salida, "total_tokens": entrada + salida},
        response_metadata={"model_name": "openai/gpt-oss-120b"},
    )


def test_log_estructurado_de_respuesta_con_modelo_proveedor_y_tokens():
    modelo = fake_model(_respuesta_con_uso("La roña es un hongo.", 1200, 80))

    with patch("app.agent.get_llm", return_value=modelo), patch(
        "app.main.registrar", wraps=registrar
    ) as espia:
        resp = client.post("/chat", json={"message": "¿Qué es la roña?", "session_id": "s-log"})

    assert resp.status_code == 200
    espia.assert_called_once()
    evento, *_ = espia.call_args.args
    campos = espia.call_args.kwargs
    assert evento == "chat_respuesta"
    assert campos["session_id"] == "s-log"
    assert campos["largo_pregunta"] == len("¿Qué es la roña?")
    assert campos["largo_respuesta"] == len("La roña es un hongo.")
    assert campos["herramientas"] == [] and campos["documentos_citados"] == 0
    assert not {"pregunta", "response", "fuentes"} & set(campos)  # nada de texto
    assert campos["modelo"] == "openai/gpt-oss-120b"
    assert campos["proveedor"] == settings.llm_provider
    assert (campos["tokens_entrada"], campos["tokens_salida"], campos["tokens_totales"]) == (1200, 80, 1280)
    assert campos["llamadas_llm"] == 1
    assert isinstance(campos["duracion_ms"], int)


def test_log_estructurado_cuando_falla_el_llm():
    with patch("app.agent.get_llm", return_value=failing_model()), patch(
        "app.main.registrar", wraps=registrar
    ) as espia:
        client.post("/chat", json={"message": "Hola", "session_id": "s-err"})

    evento, nivel = espia.call_args.args
    assert evento == "chat_error"
    assert nivel == logging.ERROR
    assert espia.call_args.kwargs["largo_pregunta"] == len("Hola")
    assert "pregunta" not in espia.call_args.kwargs
    assert espia.call_args.kwargs["proveedor"] == settings.llm_provider


def test_registrar_escribe_una_linea_json():
    lineas = []

    class _Captura(logging.Handler):
        def emit(self, record):
            lineas.append(record.getMessage())

    captura = _Captura()
    bitacora.logger.addHandler(captura)
    try:
        registrar("chat_respuesta", pregunta="¿Qué es la roña?", response="Un hongo.",
                  modelo="baño", tokens_entrada=10)  # fmt: skip
    finally:
        bitacora.logger.removeHandler(captura)

    registro = json.loads(lineas[0])
    assert registro["evento"] == "chat_respuesta"
    assert "pregunta" not in registro and "response" not in registro  # el texto nunca se guarda
    assert "roña" not in lineas[0]
    assert registro["modelo"] == "baño" and "ñ" in lineas[0]  # acentos legibles
    assert registro["tokens_entrada"] == 10
    assert registro["fecha"].endswith("Z")


def test_health():
    assert client.get("/health").json() == {"status": "ok"}
