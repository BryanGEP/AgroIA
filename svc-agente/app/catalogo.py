"""Busqueda en el catalogo de AgroIA-Web (solo lectura).

Usa la lista publica de productos del gateway: GET {URL_CATALOGO_AGROIA}/api/tienda/productos/
con los filtros de svc-tienda (apps/catalogo/filters.py): `q` busca en nombre y
descripcion, y `categoria` es el slug de la categoria. No necesita token.

Para listar una categoria completa se usa solo `categoria` (sin `q`): buscar "fungicida"
en el texto deja fuera productos cuya descripcion no dice esa palabra (el Caldo bordeles).
"""

import httpx

from app.config import settings

RUTA = "/api/tienda/productos/"
MAXIMO = 10
SIN_RESPUESTA = (
    "ERROR: el catalogo de AgroIA-Web no respondio a tiempo; intenta mas tarde."
)
NO_DISPONIBLE = (
    "ERROR: no se pudo consultar el catalogo de AgroIA-Web; intenta mas tarde."
)
AVISO = "Productos del catalogo de AgroIA-Web: no es una recomendacion de tratamiento ni de dosis."


class CatalogoError(Exception):
    """Mensaje claro para el modelo cuando el catalogo no responde."""


async def buscar(
    consulta: str | None = None,
    categoria: str | None = None,
    url_base: str | None = None,
    cliente: httpx.AsyncClient | None = None,
) -> tuple[str, dict]:
    """(texto para el modelo, datos). Lanza CatalogoError si el catalogo no responde."""
    url_base = (url_base or settings.url_catalogo).rstrip("/")
    consulta = (consulta or "").strip()
    params = {"q": consulta} if consulta else {}
    if categoria and categoria.strip():
        params["categoria"] = categoria.strip().lower()
    propio = cliente is None
    cliente = cliente or httpx.AsyncClient(timeout=settings.http_timeout_externo)
    try:
        respuesta = await cliente.get(url_base + RUTA, params=params)
        respuesta.raise_for_status()
        cuerpo = respuesta.json()
    except httpx.TimeoutException as exc:
        raise CatalogoError(SIN_RESPUESTA) from exc
    except (httpx.HTTPError, ValueError) as exc:
        raise CatalogoError(NO_DISPONIBLE) from exc
    finally:
        if propio:
            await cliente.aclose()

    productos = [
        {
            k: p.get(k)
            for k in ("nombre", "slug", "precio", "unidad", "disponible", "categoria")
        }
        for p in (cuerpo.get("results") or [])[:MAXIMO]
    ]
    if not productos:
        buscado = " y ".join(f"{k} '{v}'" for k, v in params.items()) or "esa busqueda"
        return f"No hay productos en el catalogo para {buscado}.\n{AVISO}", {
            "productos": []
        }
    lineas = [
        f"Catalogo de AgroIA-Web ({cuerpo.get('count', len(productos))} resultados):"
    ]
    for p in productos:
        estado = "disponible" if p["disponible"] else "agotado"
        unidad = f" por {p['unidad']}" if p.get("unidad") else ""
        lineas.append(f"- {p['nombre']}: ${p['precio']}{unidad} ({estado})")
    lineas.append(AVISO)
    return "\n".join(lineas), {"productos": productos}
