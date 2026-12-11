"""Calculo de dosis: solo aritmetica con la dosis que da el productor o la etiqueta.

No sabe de productos ni recomienda dosis: multiplica la dosis por hectarea por la
superficie y, si se da el volumen de agua por hectarea, calcula el agua total y la
cantidad de producto por cada 100 L (para preparar la mezcla).
"""

from typing import Literal

Unidad = Literal["kg", "g", "L", "mL"]
AVISO = (
    "La dosis por hectarea la da la etiqueta del producto o un tecnico; este calculo solo "
    "la multiplica por la superficie."
)


def _numero(valor: float) -> str:
    return f"{valor:,.2f}".rstrip("0").rstrip(".")


def calcular(
    dosis_por_hectarea: float,
    unidad: str,
    hectareas: float,
    litros_agua_por_hectarea: float | None = None,
) -> tuple[str, dict]:
    """(texto para el modelo, datos). ValueError si algun valor no es positivo."""
    if dosis_por_hectarea <= 0 or hectareas <= 0:
        raise ValueError(
            "la dosis por hectarea y las hectareas deben ser mayores que cero"
        )
    if litros_agua_por_hectarea is not None and litros_agua_por_hectarea <= 0:
        raise ValueError("los litros de agua por hectarea deben ser mayores que cero")
    total = dosis_por_hectarea * hectareas
    datos = {
        "dosis_por_hectarea": dosis_por_hectarea,
        "unidad": unidad,
        "hectareas": hectareas,
        "producto_total": round(total, 4),
    }
    lineas = [
        (
            f"Producto total: {_numero(total)} {unidad} "
            f"({_numero(dosis_por_hectarea)} {unidad}/ha x {_numero(hectareas)} ha)."
        )
    ]
    if litros_agua_por_hectarea is not None:
        agua = litros_agua_por_hectarea * hectareas
        por_100 = dosis_por_hectarea / litros_agua_por_hectarea * 100
        datos.update(
            agua_total_litros=round(agua, 4), producto_por_100_litros=round(por_100, 4)
        )
        lineas.append(
            f"Agua total: {_numero(agua)} L ({_numero(litros_agua_por_hectarea)} L/ha x "
            f"{_numero(hectareas)} ha). Mezcla: {_numero(por_100)} {unidad} por cada 100 L."
        )
    lineas.append(AVISO)
    return "\n".join(lineas), datos
