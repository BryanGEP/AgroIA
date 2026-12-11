"""Servidor MCP de AgroIA, herramientas nuevas y carga de herramientas por MCP en el agente.

Sin red: Open-Meteo y el catalogo se simulan con httpx.MockTransport, el servidor MCP se
prueba con un cliente en memoria y el agente con el modelo falso.
"""

import asyncio
import logging
from unittest.mock import patch

import httpx
import pytest
from langchain_core.messages import AIMessage, ToolMessage
from mcp.shared.memory import create_connected_server_and_client_session

from app import agent, catalogo, clima, dosis
from app.agent import ETIQUETAS, MAX_LLAMADAS_HERRAMIENTAS, TOOLS, extract_sources
from app.config import settings
from app.mcp_servidor import crear_servidor
from tests.fakes import fake_model

CUATRO = [
    "buscar_conocimiento",
    "diagnosticar_sintomas",
    "evaluar_huerto",
    "estimar_probabilidades_sintomas",
]


def correr(coro):
    return asyncio.run(coro)


# --- calcular_dosis ---


def test_calcular_dosis_multiplica_sin_inventar():
    texto, datos = dosis.calcular(2.5, "kg", 4, 400)

    assert datos["producto_total"] == 10
    assert datos["agua_total_litros"] == 1600
    assert datos["producto_por_100_litros"] == 0.625
    assert "10 kg" in texto and "1,600 L" in texto and "etiqueta" in texto


def test_calcular_dosis_sin_agua_y_con_valores_invalidos():
    _, datos = dosis.calcular(500, "mL", 1.5)
    assert datos == {
        "dosis_por_hectarea": 500,
        "unidad": "mL",
        "hectareas": 1.5,
        "producto_total": 750,
    }
    with pytest.raises(ValueError):
        dosis.calcular(0, "kg", 2)
    with pytest.raises(ValueError):
        dosis.calcular(1, "kg", 2, -5)


# --- clima_huerta (Open-Meteo simulado) ---

LUGARES = {"results": [
    {"name": "Jiquilpan", "admin1": "Jalisco", "latitude": 1, "longitude": 1},
    {"name": "Jiquilpan", "admin1": "Michoacán", "latitude": 20, "longitude": -102.7},
]}  # fmt: skip


def pronostico_simulado(lluvia_prob=10, lluvia_mm=0.0, viento=5, temp=24):
    return {
        "hourly": {
            "time": [f"2026-12-11T{h:02d}:00" for h in range(9, 15)],
            "precipitation_probability": [lluvia_prob] * 6,
            "precipitation": [lluvia_mm] + [0] * 5,
            "wind_speed_10m": [viento] * 6,
            "temperature_2m": [temp] * 6,
        },
        "daily": {
            "time": ["2026-12-11"], "temperature_2m_min": [9], "temperature_2m_max": [24],
            "precipitation_sum": [0], "precipitation_probability_max": [10], "wind_speed_10m_max": [8],
        },
    }  # fmt: skip


def cliente_clima(pronostico: dict, recibidas: list | None = None) -> httpx.AsyncClient:
    def responder(request: httpx.Request) -> httpx.Response:
        if recibidas is not None:
            recibidas.append(request)
        if "geocoding" in request.url.host:
            return httpx.Response(200, json=LUGARES)
        return httpx.Response(200, json=pronostico)

    return httpx.AsyncClient(transport=httpx.MockTransport(responder))


def test_clima_prefiere_michoacan_y_dice_que_conviene_fumigar():
    recibidas = []
    texto, datos = correr(
        clima.pronostico(
            "Jiquilpan", 3, cliente_clima(pronostico_simulado(), recibidas)
        )
    )

    assert (
        datos["lugar"] == "Jiquilpan, Michoacán" and datos["conviene_fumigar"] is True
    )
    assert "SI es buen momento" in texto and "Criterios" in texto
    assert recibidas[0].url.params["countryCode"] == "MX"
    assert recibidas[1].url.params["latitude"] == "20"
    assert recibidas[1].url.params["forecast_hours"] == "6"
    assert "Ventana evaluada: hoy, proximas 6 h (desde las 09:00" in texto
    assert datos["ventana"].startswith("hoy") and all(
        c["cumple"] for c in datos["criterios"]
    )


@pytest.mark.parametrize(
    ("cambio", "motivo"),
    [
        ({"lluvia_prob": 70}, "probabilidad de lluvia"),
        ({"lluvia_mm": 1.2}, "lluvia acumulada"),
        ({"viento": 18}, "viento"),
        ({"temp": 33}, "temperatura"),
    ],
)
def test_clima_no_conviene_fumigar_y_dice_por_que(cambio, motivo):
    texto, datos = correr(
        clima.pronostico("Jiquilpan", 1, cliente_clima(pronostico_simulado(**cambio)))
    )

    assert datos["conviene_fumigar"] is False
    assert "NO es buen momento" in texto
    no_cumple = next(l for l in texto.splitlines() if l.startswith("No se cumple:"))
    si_cumple = next(l for l in texto.splitlines() if l.startswith("Si se cumple:"))
    assert (
        motivo in no_cumple and motivo not in si_cumple
    )  # dice cual falla y cuales no


def test_una_llovizna_menor_a_medio_milimetro_no_descarta_fumigar():
    texto, datos = correr(
        clima.pronostico(
            "Tancitaro",
            1,
            cliente_clima(pronostico_simulado(lluvia_prob=0, lluvia_mm=0.2)),
        )
    )

    assert datos["conviene_fumigar"] is True
    assert "lluvia acumulada de 0.2 mm (debe ser menor a 0.5 mm)" in texto


def pronostico_dos_dias(lluvia_manana_10h=0.0):
    """Hoy llueve a todas horas; manana solo (si se pide) a las 10 h y a las 20 h, fuera de
    la ventana de 7 a 18 h, llueve fuerte."""
    tiempos, prob, lluvia = [], [], []
    for fecha, llueve_todo in (("2026-12-11", True), ("2026-12-12", False)):
        for h in range(24):
            tiempos.append(f"{fecha}T{h:02d}:00")
            mm = (
                5.0
                if llueve_todo or h == 20
                else (lluvia_manana_10h if h == 10 else 0.0)
            )
            lluvia.append(mm)
            prob.append(90 if mm else 0)
    return {
        "hourly": {"time": tiempos, "precipitation_probability": prob, "precipitation": lluvia,
                   "wind_speed_10m": [4] * 48, "temperature_2m": [22] * 48},
        "daily": {"time": ["2026-12-11", "2026-12-12"], "temperature_2m_min": [9, 9],
                  "temperature_2m_max": [24, 24], "precipitation_sum": [40, 5],
                  "precipitation_probability_max": [90, 90], "wind_speed_10m_max": [8, 8]},
    }  # fmt: skip


def test_manana_evalua_de_7_a_18_h_de_manana():
    recibidas = []
    texto, datos = correr(
        clima.pronostico(
            "Jiquilpan",
            1,
            cliente_clima(pronostico_dos_dias(), recibidas),
            dia="manana",
        )
    )

    # Hoy llueve y manana a las 20 h tambien, pero la ventana es manana de 7 a 18 h: seca.
    assert datos["conviene_fumigar"] is True
    assert "Ventana evaluada: manana 2026-12-12, de 7 a 18 h (hora de Mexico)" in texto
    parametros = recibidas[1].url.params
    assert "forecast_hours" not in parametros and parametros["forecast_days"] == "2"


def test_manana_con_lluvia_en_la_ventana_no_conviene():
    texto, datos = correr(
        clima.pronostico(
            "Jiquilpan", 3, cliente_clima(pronostico_dos_dias(2.0)), dia="mañana"
        )
    )

    assert datos["dia"] == "manana" and datos["conviene_fumigar"] is False
    assert "No se cumple: probabilidad de lluvia de hasta 90 %" in texto


def test_dia_invalido_da_mensaje_claro():
    with pytest.raises(clima.ClimaError, match="'hoy' o 'manana'"):
        correr(
            clima.pronostico(
                "Jiquilpan", 1, cliente_clima(pronostico_simulado()), dia="pasado"
            )
        )


def test_clima_timeout_y_municipio_inexistente_dan_mensaje_claro():
    def lento(request):
        raise httpx.ReadTimeout("lento", request=request)

    with pytest.raises(clima.ClimaError, match="no respondio a tiempo"):
        correr(
            clima.pronostico(
                "Zamora", 1, httpx.AsyncClient(transport=httpx.MockTransport(lento))
            )
        )

    vacio = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json={}))
    )
    with pytest.raises(clima.ClimaError, match="no encontre el municipio"):
        correr(clima.pronostico("Inexistente", 1, vacio))


# --- buscar_productos (catalogo simulado) ---


def test_catalogo_usa_los_filtros_de_svc_tienda():
    recibidas = []

    def responder(request):
        recibidas.append(request)
        return httpx.Response(200, json={"count": 1, "results": [
            {"nombre": "Oxicloruro de cobre", "slug": "oxicloruro", "precio": "245.00",
             "unidad": "kg", "disponible": True, "categoria": "fungicidas"},
        ]})  # fmt: skip

    texto, datos = correr(catalogo.buscar(
        "cobre", "Fungicidas", "http://gateway:8000/",
        httpx.AsyncClient(transport=httpx.MockTransport(responder)),
    ))  # fmt: skip

    peticion = recibidas[0]
    assert peticion.method == "GET" and peticion.url.path == "/api/tienda/productos/"
    assert dict(peticion.url.params) == {"q": "cobre", "categoria": "fungicidas"}
    assert "Authorization" not in peticion.headers  # lista publica, sin token
    assert "Oxicloruro de cobre: $245.00 por kg (disponible)" in texto
    assert datos["productos"][0]["slug"] == "oxicloruro"


def test_catalogo_lista_una_categoria_completa_sin_q_y_hasta_10():
    """«¿Que fungicidas tienen?»: solo categoria, sin q. Buscar «fungicida» en el texto
    dejaba fuera el Caldo bordeles, cuya descripcion no tiene esa palabra."""
    recibidas = []
    productos = [
        {
            "nombre": f"Fungicida {i}",
            "slug": f"f-{i}",
            "precio": "100.00",
            "disponible": True,
        }
        for i in range(12)
    ]

    def responder(request):
        recibidas.append(request)
        return httpx.Response(200, json={"count": 12, "results": productos})

    texto, datos = correr(catalogo.buscar(
        "  ", "fungicidas", "http://gateway", httpx.AsyncClient(transport=httpx.MockTransport(responder))
    ))  # fmt: skip

    assert dict(recibidas[0].url.params) == {"categoria": "fungicidas"}
    assert len(datos["productos"]) == catalogo.MAXIMO == 10
    assert "(12 resultados)" in texto


def test_la_descripcion_de_buscar_productos_guia_a_usar_la_categoria():
    herramientas, _ = correr(_listar_y_llamar(crear_servidor("http://gateway:8000")))
    herramienta = next(h for h in herramientas if h.name == "buscar_productos")
    propiedades = herramienta.inputSchema["properties"]

    assert "consulta vacia" in herramienta.description
    assert (
        "fertilizantes, fungicidas, herramientas, proteccion, riego"
        in herramienta.description
    )
    assert herramienta.inputSchema.get("required", []) == []  # consulta es opcional
    assert "nombre o ingrediente" in str(propiedades["consulta"])
    assert "riego" in str(propiedades["categoria"])


def test_catalogo_sin_respuesta_da_mensaje_claro():
    def lento(request):
        raise httpx.ConnectTimeout("lento", request=request)

    with pytest.raises(catalogo.CatalogoError, match="no respondio a tiempo"):
        correr(
            catalogo.buscar(
                "cobre",
                None,
                "http://gateway",
                httpx.AsyncClient(transport=httpx.MockTransport(lento)),
            )
        )


# --- Servidor MCP ---


async def _listar_y_llamar(servidor):
    async with create_connected_server_and_client_session(servidor) as sesion:
        lista = await sesion.list_tools()
        resultado = await sesion.call_tool(
            "calcular_dosis", {"dosis_por_hectarea": 2, "unidad": "L", "hectareas": 3}
        )
        return lista.tools, resultado


def test_servidor_lista_las_7_herramientas_de_solo_lectura():
    herramientas, resultado = correr(
        _listar_y_llamar(crear_servidor("http://gateway:8000"))
    )

    nombres = [h.name for h in herramientas]
    assert nombres == [*CUATRO, "clima_huerta", "calcular_dosis", "buscar_productos"]
    assert all(h.annotations.readOnlyHint for h in herramientas)
    assert resultado.isError is False
    assert resultado.structuredContent["producto_total"] == 6


def test_sin_url_de_catalogo_no_registra_buscar_productos():
    herramientas, _ = correr(_listar_y_llamar(crear_servidor("")))

    assert len(herramientas) == 6 and "buscar_productos" not in [
        h.name for h in herramientas
    ]


def test_las_herramientas_de_siempre_conservan_su_descripcion_y_codigos():
    herramientas, _ = correr(_listar_y_llamar(crear_servidor("")))
    por_nombre = {h.name: h for h in herramientas}
    locales = {t.name: t for t in TOOLS}

    for nombre in CUATRO:
        assert por_nombre[nombre].description == locales[nombre].description
    codigos = por_nombre["diagnosticar_sintomas"].inputSchema["properties"]["sintomas"][
        "items"
    ]
    assert "fruto_manchas_hundidas_oscuras" in str(codigos)


# --- El agente como cliente MCP ---


@pytest.fixture
def con_mcp(monkeypatch):
    monkeypatch.setattr(settings, "mcp_url", "http://127.0.0.1:8000/mcp/")
    agent.olvidar_herramientas_mcp()
    yield
    agent.olvidar_herramientas_mcp()


def test_el_agente_usa_las_herramientas_del_servidor_mcp(con_mcp):
    de_mcp = [type("HerramientaMCP", (), {"name": "clima_huerta"})()]

    async def cargar():
        return de_mcp

    with patch.object(agent, "_cargar_herramientas_mcp", cargar):
        assert agent.obtener_herramientas() is de_mcp
        assert agent.obtener_herramientas() is de_mcp  # se piden una sola vez


def test_si_mcp_no_responde_usa_las_locales_y_lo_registra(con_mcp, caplog):
    llamadas = []

    async def falla():
        llamadas.append(1)
        raise ConnectionError("rechazada")

    with (
        patch.object(agent, "_cargar_herramientas_mcp", falla),
        caplog.at_level(logging.WARNING),
    ):
        assert agent.obtener_herramientas() is TOOLS
        assert agent.obtener_herramientas() is TOOLS  # no reintenta en cada pregunta

    assert llamadas == [1]
    assert "mcp_no_disponible: ConnectionError" in caplog.text


def test_sin_mcp_url_usa_las_locales_sin_intentar(monkeypatch):
    monkeypatch.setattr(settings, "mcp_url", "")
    assert agent.obtener_herramientas() is TOOLS


# --- Fuentes y tope de llamadas ---


def test_fuentes_con_el_rag_por_mcp_y_las_herramientas_usadas():
    mensajes = [
        ToolMessage("x", tool_call_id="1", name="buscar_conocimiento",
                    artifact={"structured_content": {"fragmentos": [{"archivo": "a.md", "fuentes": ["A"]}]}}),
        ToolMessage("c", tool_call_id="2", name="clima_huerta"),
        ToolMessage("d", tool_call_id="3", name="calcular_dosis", status="error"),  # fallo: no cuenta
        ToolMessage("c", tool_call_id="4", name="clima_huerta"),
        AIMessage("Respuesta"),
    ]  # fmt: skip

    assert extract_sources(mensajes) == ["A", ETIQUETAS["clima_huerta"]]


def test_maximo_tres_llamadas_a_herramientas_por_pregunta():
    def pedir(i):
        return AIMessage(content="", tool_calls=[
            {"name": "evaluar_huerto", "args": {"ph_suelo": 5 + i / 10}, "id": f"call_{i}"}
        ])  # fmt: skip

    modelo = fake_model(*[pedir(i) for i in range(4)], "Listo.")
    with patch("app.agent.get_llm", return_value=modelo):
        mensajes = agent.invoke_model(agent.build_messages("pH"))

    resultados = [m for m in mensajes if isinstance(m, ToolMessage)]
    ejecutadas = [m for m in resultados if m.status != "error"]
    assert len(ejecutadas) == MAX_LLAMADAS_HERRAMIENTAS == 3
    assert (
        len(resultados) == 4
    )  # la cuarta no corre: el modelo recibe el aviso del tope
