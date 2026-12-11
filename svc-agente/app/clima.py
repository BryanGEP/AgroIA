"""Pronostico del clima para la huerta con Open-Meteo (gratis, sin llave) y si conviene fumigar.

1. Geocodificacion de Open-Meteo: el municipio, en Mexico, prefiriendo Michoacan (o el
   estado que se de despues de una coma: "Zapopan, Jalisco").
2. Pronostico: por dia (temperatura, lluvia y viento) y por hora para las proximas 6 h.

Criterios para fumigar en las proximas 6 h (todos deben cumplirse):
- sin lluvia: probabilidad de lluvia menor a 30 % y menos de 0.1 mm previstos (la lluvia
  lava el producto antes de que actue);
- viento menor a 10 km/h (con mas viento la aspersion deriva a otros lados);
- temperatura menor a 30 grados (con calor la gota se evapora y aumenta el riesgo de
  quemar el follaje).
Son criterios generales: la etiqueta del producto manda.
"""

import unicodedata

import httpx

from app.config import settings

GEOCODIFICACION = "https://geocoding-api.open-meteo.com/v1/search"
PRONOSTICO = "https://api.open-meteo.com/v1/forecast"
ESTADO_POR_OMISION = "Michoacan"
HORAS_FUMIGAR = 6
LLUVIA_PROB_MAX = 30  # %
LLUVIA_MM_MAX = 0.1
VIENTO_MAX = 10  # km/h
TEMPERATURA_MAX = 30  # grados C
CRITERIOS = (
    f"Criterios para fumigar en las proximas {HORAS_FUMIGAR} h: probabilidad de lluvia menor a "
    f"{LLUVIA_PROB_MAX} % y sin lluvia prevista (lava el producto), viento menor a {VIENTO_MAX} "
    f"km/h (la aspersion deriva) y temperatura menor a {TEMPERATURA_MAX} grados (la gota se "
    "evapora). Son criterios generales: la etiqueta del producto manda."
)
SIN_RESPUESTA = "ERROR: Open-Meteo no respondio a tiempo; intenta mas tarde."
NO_DISPONIBLE = (
    "ERROR: no se pudo consultar el pronostico en Open-Meteo; intenta mas tarde."
)


class ClimaError(Exception):
    """Mensaje claro para el modelo (Open-Meteo no respondio o el municipio no existe)."""


def _sin_acentos(texto: str) -> str:
    return (
        unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode().lower()
    )


def _elegir_lugar(resultados: list[dict], estado: str) -> dict | None:
    buscado = _sin_acentos(estado)
    for lugar in resultados:
        if buscado in _sin_acentos(lugar.get("admin1", "")):
            return lugar
    return resultados[0] if resultados else None


async def _get_json(cliente: httpx.AsyncClient, url: str, params: dict) -> dict:
    try:
        respuesta = await cliente.get(url, params=params)
        respuesta.raise_for_status()
        return respuesta.json()
    except httpx.TimeoutException as exc:
        raise ClimaError(SIN_RESPUESTA) from exc
    except (httpx.HTTPError, ValueError) as exc:
        raise ClimaError(NO_DISPONIBLE) from exc


def _veredicto(horas: dict) -> tuple[bool, list[str]]:
    prob = max(horas.get("precipitation_probability") or [0])
    lluvia = sum(horas.get("precipitation") or [0])
    viento = max(horas.get("wind_speed_10m") or [0])
    temp = max(horas.get("temperature_2m") or [0])
    motivos = []
    if prob >= LLUVIA_PROB_MAX or lluvia >= LLUVIA_MM_MAX:
        motivos.append(f"lluvia prevista (hasta {prob:.0f} %, {lluvia:.1f} mm)")
    if viento >= VIENTO_MAX:
        motivos.append(f"viento de hasta {viento:.0f} km/h")
    if temp >= TEMPERATURA_MAX:
        motivos.append(f"temperatura de hasta {temp:.0f} grados")
    resumen = (
        f"proximas {HORAS_FUMIGAR} h: lluvia hasta {prob:.0f} % ({lluvia:.1f} mm), viento "
        f"hasta {viento:.0f} km/h, temperatura hasta {temp:.0f} grados"
    )
    return not motivos, [resumen, *motivos]


async def pronostico(
    municipio: str, dias: int = 3, cliente: httpx.AsyncClient | None = None
) -> tuple[str, dict]:
    """(texto para el modelo, datos). Lanza ClimaError con un mensaje claro si falla."""
    nombre, _, estado = municipio.partition(",")
    nombre, estado = nombre.strip(), estado.strip() or ESTADO_POR_OMISION
    if not nombre:
        raise ClimaError("ERROR: falta el municipio.")
    dias = min(max(int(dias), 1), 7)
    propio = cliente is None
    cliente = cliente or httpx.AsyncClient(timeout=settings.http_timeout_externo)
    try:
        geo = await _get_json(
            cliente,
            GEOCODIFICACION,
            {
                "name": nombre,
                "count": 10,
                "language": "es",
                "format": "json",
                "countryCode": "MX",
            },
        )
        lugar = _elegir_lugar(geo.get("results") or [], estado)
        if lugar is None:
            raise ClimaError(f"ERROR: no encontre el municipio '{nombre}' en Mexico.")
        datos = await _get_json(cliente, PRONOSTICO, {
            "latitude": lugar["latitude"], "longitude": lugar["longitude"],
            "timezone": "America/Mexico_City", "forecast_days": dias,
            "forecast_hours": HORAS_FUMIGAR, "wind_speed_unit": "kmh",
            "hourly": "temperature_2m,precipitation_probability,precipitation,wind_speed_10m",
            "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum,"
                     "precipitation_probability_max,wind_speed_10m_max",
        })  # fmt: skip
    finally:
        if propio:
            await cliente.aclose()

    lugar_texto = ", ".join(p for p in (lugar.get("name"), lugar.get("admin1")) if p)
    conviene, detalle = _veredicto(datos.get("hourly") or {})
    lineas = [f"Pronostico para {lugar_texto} (Open-Meteo):"]
    dia = datos.get("daily") or {}
    for i, fecha in enumerate(dia.get("time") or []):
        lineas.append(
            f"- {fecha}: {dia['temperature_2m_min'][i]:.0f} a {dia['temperature_2m_max'][i]:.0f} "
            f"grados, lluvia {dia['precipitation_sum'][i]:.1f} mm (probabilidad "
            f"{dia['precipitation_probability_max'][i] or 0:.0f} %), viento hasta "
            f"{dia['wind_speed_10m_max'][i]:.0f} km/h"
        )
    veredicto = (
        "SI es buen momento para fumigar"
        if conviene
        else "NO es buen momento para fumigar"
    )
    lineas.append(f"Fumigar ahora: {veredicto} ({'; '.join(detalle)}).")
    lineas.append(CRITERIOS)
    return "\n".join(lineas), {
        "lugar": lugar_texto,
        "conviene_fumigar": conviene,
        "pronostico": datos,
    }
