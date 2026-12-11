"""Servidor MCP (Model Context Protocol) de AgroIA, con el SDK oficial de Python (FastMCP).

Expone las herramientas del agente, todas de SOLO LECTURA:
- buscar_conocimiento, diagnosticar_sintomas, evaluar_huerto y
  estimar_probabilidades_sintomas: envuelven las mismas funciones de app/tools.py (la
  logica sigue en rag.py, reglas.py y bayes.py; aqui no se duplica);
- clima_huerta (app/clima.py, Open-Meteo), calcular_dosis (app/dosis.py) y
  buscar_productos (app/catalogo.py; solo si URL_CATALOGO_AGROIA tiene valor).

Cada herramienta devuelve un CallToolResult: el texto que lee el modelo y, en
structuredContent, los datos (por ejemplo los fragmentos del RAG con sus fuentes, que el
agente usa para la lista de fuentes de /chat).

Dos formas de usarlo:
- HTTP (Streamable HTTP, sin estado): main.py lo monta en /mcp/ de la misma app y el
  agente se conecta como cliente (app/agent.py). Mismo proceso: los modelos ya cargados.
- stdio, para Claude Desktop: `python -m app.mcp_servidor` (ver README).

Los logs solo llevan el nombre de la herramienta, si salio bien y cuanto tardo: nunca
los argumentos (municipio, consulta, sintomas) ni la pregunta.
"""

import asyncio
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Annotated, Literal

from mcp.server.fastmcp import FastMCP
from mcp.types import CallToolResult, TextContent, ToolAnnotations
from pydantic import Field

from app import catalogo, clima, dosis, tools
from app.config import settings

logger = logging.getLogger(__name__)

SOLO_LECTURA = ToolAnnotations(readOnlyHint=True, destructiveHint=False)

# Hilos propios para las herramientas bloqueantes (RAG con embeddings, reglas): no usan
# el pool de FastAPI, donde corre /chat esperando a este servidor, asi que no se pueden
# bloquear entre si aunque haya muchas preguntas a la vez.
_hilos = ThreadPoolExecutor(max_workers=4, thread_name_prefix="mcp-herramienta")

CodigoSintoma = tools.CodigoSintoma
_campo = tools.EntradaSintomasBayes.model_fields
_campo_corto = tools.EntradaSintomas.model_fields
_huerto = tools.EntradaHuerto.model_fields


def _resultado(
    texto: str, datos: dict | None = None, error: bool = False
) -> CallToolResult:
    return CallToolResult(
        content=[TextContent(type="text", text=texto)],
        structuredContent=datos if datos else None,
        isError=error,
    )


async def _en_hilo(nombre: str, funcion, *args):
    """Corre una herramienta sincronica en los hilos propios y registra solo nombre y tiempo."""
    inicio = time.perf_counter()
    try:
        return await asyncio.get_running_loop().run_in_executor(
            _hilos, lambda: funcion(*args)
        )
    finally:
        _registrar(nombre, inicio)


def _registrar(nombre: str, inicio: float, ok: bool = True) -> None:
    logger.info(
        "herramienta_mcp nombre=%s ok=%s ms=%d",
        nombre,
        ok,
        (time.perf_counter() - inicio) * 1000,
    )


# --- Las cuatro herramientas de siempre (misma logica que app/tools.py) ---


async def buscar_conocimiento(
    consulta: Annotated[
        str, Field(description="La duda reformulada como pregunta completa en espanol.")
    ],
) -> CallToolResult:
    texto, fragmentos = await _en_hilo(
        "buscar_conocimiento", tools.buscar_conocimiento.func, consulta
    )
    return _resultado(texto, {"fragmentos": fragmentos})


async def diagnosticar_sintomas(
    sintomas: Annotated[
        list[CodigoSintoma], Field(description=_campo_corto["sintomas"].description)
    ],
    otros_sintomas: Annotated[
        str | None, Field(description=_campo_corto["otros_sintomas"].description)
    ] = None,
) -> CallToolResult:
    texto, detalle = await _en_hilo(
        "diagnosticar_sintomas",
        tools.diagnosticar_sintomas.func,
        sintomas,
        otros_sintomas,
    )
    return _resultado(texto, {"detalle": detalle})


async def evaluar_huerto(
    ph_suelo: Annotated[
        float | None, Field(description=_huerto["ph_suelo"].description)
    ] = None,
    ph_agua: Annotated[
        float | None, Field(description=_huerto["ph_agua"].description)
    ] = None,
    tipo_suelo: Annotated[
        Literal[tools.reglas.TIPOS_SUELO] | None,
        Field(description=_huerto["tipo_suelo"].description),
    ] = None,
    encharcamiento: Annotated[
        bool | None, Field(description=_huerto["encharcamiento"].description)
    ] = None,
    edad_arboles: Annotated[
        float | None, Field(description=_huerto["edad_arboles"].description)
    ] = None,
    hectareas: Annotated[
        float | None, Field(description=_huerto["hectareas"].description)
    ] = None,
) -> CallToolResult:
    texto = await _en_hilo(
        "evaluar_huerto", tools.evaluar_huerto.func,
        ph_suelo, ph_agua, tipo_suelo, encharcamiento, edad_arboles, hectareas,
    )  # fmt: skip
    return _resultado(texto)


async def estimar_probabilidades_sintomas(
    sintomas: Annotated[
        list[CodigoSintoma], Field(description=_campo["sintomas"].description)
    ],
    otros_sintomas: Annotated[
        str | None, Field(description=_campo["otros_sintomas"].description)
    ] = None,
) -> CallToolResult:
    texto, detalle = await _en_hilo(
        "estimar_probabilidades_sintomas", tools.estimar_probabilidades_sintomas.func,
        sintomas, otros_sintomas,
    )  # fmt: skip
    return _resultado(texto, {"detalle": detalle})


# --- Herramientas nuevas ---


async def clima_huerta(
    municipio: Annotated[
        str,
        Field(
            description="Municipio; por defecto en Michoacan. Otro estado: 'Zapopan, Jalisco'."
        ),
    ],
    dias: Annotated[
        int, Field(ge=1, le=7, description="Dias de pronostico (1 a 7).")
    ] = 3,
    dia: Annotated[
        Literal["hoy", "manana"],
        Field(
            description="Cuando quiere fumigar: hoy (proximas 6 h) o manana (de 7 a 18 h)."
        ),
    ] = "hoy",
) -> CallToolResult:
    """Pronostico de lluvia, viento y temperatura del municipio (Open-Meteo) y si es buen momento para fumigar hoy (proximas 6 h) o manana (de 7 a 18 h). Dice que ventana evaluo y que criterios se cumplen y cuales no."""
    inicio = time.perf_counter()
    try:
        texto, datos = await clima.pronostico(municipio, dias, dia=dia)
    except clima.ClimaError as exc:
        _registrar("clima_huerta", inicio, ok=False)
        return _resultado(str(exc), error=True)
    _registrar("clima_huerta", inicio)
    return _resultado(texto, datos)


async def calcular_dosis(
    dosis_por_hectarea: Annotated[
        float,
        Field(
            gt=0, description="Dosis por hectarea que dio el productor o la etiqueta."
        ),
    ],
    unidad: Annotated[dosis.Unidad, Field(description="Unidad de la dosis.")],
    hectareas: Annotated[float, Field(gt=0, description="Superficie a tratar.")],
    litros_agua_por_hectarea: Annotated[
        float | None,
        Field(gt=0, description="Volumen de agua por hectarea, si lo dio."),
    ] = None,
) -> CallToolResult:
    """Calcula el total de producto (y de agua, si se da el volumen por hectarea) para la superficie. Solo multiplica: la dosis la da el productor o la etiqueta; nunca la inventes."""
    inicio = time.perf_counter()
    try:
        texto, datos = dosis.calcular(
            dosis_por_hectarea, unidad, hectareas, litros_agua_por_hectarea
        )
    except ValueError as exc:
        _registrar("calcular_dosis", inicio, ok=False)
        return _resultado(f"ERROR: {exc}.", error=True)
    _registrar("calcular_dosis", inicio)
    return _resultado(texto, datos)


CATEGORIAS = "fertilizantes, fungicidas, herramientas, proteccion, riego"


async def buscar_productos(
    consulta: Annotated[
        str | None,
        Field(
            description="Solo para buscar un producto por nombre o ingrediente (por ejemplo "
            "'cobre'). Vacia para listar una categoria completa."
        ),
    ] = None,
    categoria: Annotated[
        str | None,
        Field(description=f"Slug de la categoria: {CATEGORIAS}."),
    ] = None,
) -> CallToolResult:
    """Busca productos en el catalogo de la tienda AgroIA-Web (nombre, precio y si hay existencias), hasta 10. Para listar una categoria completa (por ejemplo, que fungicidas tienen) usa categoria con su slug (fertilizantes, fungicidas, herramientas, proteccion, riego) y la consulta vacia; consulta es solo para buscar un producto por nombre o ingrediente. Solo si el productor pregunta por productos de la tienda."""
    inicio = time.perf_counter()
    try:
        texto, datos = await catalogo.buscar(consulta, categoria)
    except catalogo.CatalogoError as exc:
        _registrar("buscar_productos", inicio, ok=False)
        return _resultado(str(exc), error=True)
    _registrar("buscar_productos", inicio)
    return _resultado(texto, datos)


def crear_servidor(url_catalogo: str | None = None) -> FastMCP:
    """Servidor con las 6 herramientas, y buscar_productos si hay URL del catalogo.

    streamable_http_path="/" porque main.py lo monta en /mcp/. Sin estado: cada llamada
    es independiente (no guarda sesiones entre preguntas).
    """
    url_catalogo = settings.url_catalogo if url_catalogo is None else url_catalogo
    servidor = FastMCP(
        "AgroIA", stateless_http=True, json_response=True, streamable_http_path="/"
    )
    for funcion, herramienta in (
        (buscar_conocimiento, tools.buscar_conocimiento),
        (diagnosticar_sintomas, tools.diagnosticar_sintomas),
        (evaluar_huerto, tools.evaluar_huerto),
        (estimar_probabilidades_sintomas, tools.estimar_probabilidades_sintomas),
    ):
        servidor.add_tool(
            funcion, name=herramienta.name, description=herramienta.description,
            annotations=SOLO_LECTURA,
        )  # fmt: skip
    servidor.add_tool(clima_huerta, annotations=SOLO_LECTURA)
    servidor.add_tool(calcular_dosis, annotations=SOLO_LECTURA)
    if url_catalogo:
        servidor.add_tool(buscar_productos, annotations=SOLO_LECTURA)
    return servidor


if __name__ == "__main__":  # stdio, para Claude Desktop
    logging.basicConfig(level=logging.INFO)  # a stderr: stdout es del protocolo MCP
    crear_servidor().run()
