"""Pronostico del clima para la huerta con Open-Meteo (gratis, sin llave) y si conviene fumigar.

1. Geocodificacion de Open-Meteo: el municipio, en Mexico, prefiriendo Michoacan (o el
   estado que se de despues de una coma: "Zapopan, Jalisco").
2. Pronostico: por dia (temperatura, lluvia y viento) y por hora para la ventana que se
   evalua: con dia="hoy", las proximas 6 h; con dia="manana", las horas de luz de manana
   (7 a 18 h, hora de Mexico).

Criterios para fumigar en esa ventana (todos deben cumplirse; la respuesta dice cuales se
cumplen y cuales no):
- probabilidad de lluvia menor a 30 % y menos de 0.5 mm acumulados (la lluvia lava el
  producto antes de que actue; una llovizna menor no lo descarta);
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
HORAS_FUMIGAR = 6  # dia="hoy": las proximas 6 h
HORAS_DE_LUZ = range(7, 19)  # dia="manana": de 7 a 18 h, hora de Mexico
DIAS = ("hoy", "manana")
LLUVIA_PROB_MAX = 30  # %
LLUVIA_MM_MAX = 0.5  # mm acumulados en la ventana
VIENTO_MAX = 10  # km/h
TEMPERATURA_MAX = 30  # grados C
CRITERIOS = (
    f"Criterios para fumigar: probabilidad de lluvia menor a {LLUVIA_PROB_MAX} % y menos de "
    f"{LLUVIA_MM_MAX} mm de lluvia (la lluvia lava el producto), viento menor a {VIENTO_MAX} "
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


def _ventana(horas: dict, dia: str, manana: str | None) -> tuple[dict, str]:
    """Las horas que se evaluan y como se describen: hoy, las proximas 6 h (Open-Meteo ya
    las da desde la hora actual con forecast_hours); manana, de 7 a 18 h."""
    if dia == "hoy":
        tiempos = horas.get("time") or []
        desde = tiempos[0][-5:] if tiempos else ""
        return (
            horas,
            f"hoy, proximas {HORAS_FUMIGAR} h (desde las {desde}, hora de Mexico)",
        )
    indices = [
        i
        for i, momento in enumerate(horas.get("time") or [])
        if manana and momento.startswith(manana) and int(momento[11:13]) in HORAS_DE_LUZ
    ]
    seleccion = {
        clave: [valores[i] for i in indices]
        for clave, valores in horas.items()
        if isinstance(valores, list)
    }
    return seleccion, f"manana {manana}, de 7 a 18 h (hora de Mexico)"


def _criterios(horas: dict) -> list[tuple[str, bool]]:
    """Cada criterio con el valor que se vio en la ventana y si se cumple."""
    prob = max((p or 0) for p in horas.get("precipitation_probability") or [0])
    lluvia = sum((mm or 0) for mm in horas.get("precipitation") or [0])
    viento = max(horas.get("wind_speed_10m") or [0])
    temp = max(horas.get("temperature_2m") or [0])
    return [
        (
            f"probabilidad de lluvia de hasta {prob:.0f} % (debe ser menor a {LLUVIA_PROB_MAX} %)",
            prob < LLUVIA_PROB_MAX,
        ),
        (
            f"lluvia acumulada de {lluvia:.1f} mm (debe ser menor a {LLUVIA_MM_MAX} mm)",
            lluvia < LLUVIA_MM_MAX,
        ),
        (
            f"viento de hasta {viento:.0f} km/h (debe ser menor a {VIENTO_MAX} km/h)",
            viento < VIENTO_MAX,
        ),
        (
            f"temperatura de hasta {temp:.0f} grados (debe ser menor a {TEMPERATURA_MAX})",
            temp < TEMPERATURA_MAX,
        ),
    ]


async def pronostico(
    municipio: str,
    dias: int = 3,
    cliente: httpx.AsyncClient | None = None,
    dia: str = "hoy",
) -> tuple[str, dict]:
    """(texto para el modelo, datos). Lanza ClimaError con un mensaje claro si falla.

    dia: "hoy" (proximas 6 h) o "manana" (de 7 a 18 h de manana) para decidir si fumigar.
    """
    dia = dia.strip().lower().replace("ñ", "n")
    if dia not in DIAS:
        raise ClimaError("ERROR: dia debe ser 'hoy' o 'manana'.")
    nombre, _, estado = municipio.partition(",")
    nombre, estado = nombre.strip(), estado.strip() or ESTADO_POR_OMISION
    if not nombre:
        raise ClimaError("ERROR: falta el municipio.")
    dias = min(max(int(dias), 2 if dia == "manana" else 1), 7)
    parametros = {
        "timezone": "America/Mexico_City",
        "forecast_days": dias,
        "wind_speed_unit": "kmh",
        "hourly": "temperature_2m,precipitation_probability,precipitation,wind_speed_10m",
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum,"
        "precipitation_probability_max,wind_speed_10m_max",
    }
    if dia == "hoy":
        parametros["forecast_hours"] = HORAS_FUMIGAR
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
        datos = await _get_json(
            cliente,
            PRONOSTICO,
            {
                "latitude": lugar["latitude"],
                "longitude": lugar["longitude"],
                **parametros,
            },
        )
    finally:
        if propio:
            await cliente.aclose()

    lugar_texto = ", ".join(p for p in (lugar.get("name"), lugar.get("admin1")) if p)
    diario = datos.get("daily") or {}
    fechas = diario.get("time") or []
    manana = fechas[1] if len(fechas) > 1 else None
    horas, ventana = _ventana(datos.get("hourly") or {}, dia, manana)
    if not horas.get("time"):
        raise ClimaError(
            f"ERROR: Open-Meteo no dio el pronostico por hora para {ventana}."
        )
    criterios = _criterios(horas)
    conviene = all(ok for _, ok in criterios)

    lineas = [f"Pronostico para {lugar_texto} (Open-Meteo):"]
    for i, fecha in enumerate(fechas):
        lineas.append(
            f"- {fecha}: {diario['temperature_2m_min'][i]:.0f} a "
            f"{diario['temperature_2m_max'][i]:.0f} grados, lluvia "
            f"{diario['precipitation_sum'][i]:.1f} mm (probabilidad "
            f"{diario['precipitation_probability_max'][i] or 0:.0f} %), viento hasta "
            f"{diario['wind_speed_10m_max'][i]:.0f} km/h"
        )
    veredicto = "SI es buen momento" if conviene else "NO es buen momento"
    lineas.append(f"Ventana evaluada: {ventana}. Para fumigar: {veredicto}.")
    no_cumple = [texto for texto, ok in criterios if not ok]
    cumple = [texto for texto, ok in criterios if ok]
    if no_cumple:
        lineas.append("No se cumple: " + "; ".join(no_cumple) + ".")
    if cumple:
        lineas.append("Si se cumple: " + "; ".join(cumple) + ".")
    lineas.append(CRITERIOS)
    return "\n".join(lineas), {
        "lugar": lugar_texto,
        "dia": dia,
        "ventana": ventana,
        "conviene_fumigar": conviene,
        "criterios": [{"criterio": texto, "cumple": ok} for texto, ok in criterios],
        "pronostico": datos,
    }
