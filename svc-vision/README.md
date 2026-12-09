# svc-vision — Diagnóstico de enfermedades del aguacate por foto

Microservicio **FastAPI** que clasifica la foto de un **fruto** de aguacate en `sano`, `rona` o `antracnosis` con el modelo de visión del proyecto. Lo usa el panel **Diagnósticos** de la web del agente (`svc-agente/web`).

```
Navegador ──POST /diagnostico──▶ svc-agente (:8000) ──▶ svc-vision (:8001) ──▶ modelo ONNX
```

El navegador solo habla con `svc-agente` (mismo origen, sin CORS). `svc-agente` reenvía la foto a `svc-vision` y devuelve su respuesta tal cual.

## El modelo

- **Origen:** `modeloV4_aguacate.keras`, un VGG16 afinado con 3983 fotos de frutos (notebook `Entregable3V4.ipynb`).
- **Lo que se sirve:** `modelos/vision-v1.onnx`, el mismo modelo convertido a ONNX y cuantizado a int8 (14.5 MB). Se tomó del repo [AgroIA-Web](https://github.com/BryanGEP/AgroIA-Web) (`svc-ia/modelos/`), donde están los scripts de conversión y evaluación (`svc-ia/entrenamiento/`).
- **`modelos/vision-v1.json`:** orden de las clases, tamaño de entrada (224×224 RGB), preprocesamiento (escala 1/255, redimensionado NEAREST) y el **sha256** del `.onnx`. Si el archivo no coincide con ese sha256, el servicio no lo carga y responde 503.
- Corre con **onnxruntime en CPU**: la imagen no lleva TensorFlow.

**El `.keras` no se sube a git:** pesa 160 MB y GitHub rechaza archivos de más de 100 MB (`*.keras` está en `.gitignore`). Está en el Drive del proyecto.

## Endpoints

| Método | Ruta | Qué hace |
|---|---|---|
| `GET` | `/health` | `{"status": "ok", "modelo_disponible": true, "modelo_version": "aguacate-vgg16-v1"}` |
| `POST` | `/diagnostico` | Recibe la foto en el campo `imagen` (multipart, JPG o PNG, máximo 5 MB) |

Respuesta de `/diagnostico`:

```json
{
  "clase": "rona",
  "nombre": "Roña",
  "confianza": 0.9642,
  "probabilidades": {"antracnosis": 0.0357, "sano": 0.0001, "rona": 0.9642},
  "modelo_version": "aguacate-vgg16-v1"
}
```

Errores con el formato `{"error": "...", "detalle": "..."}`:

| Código | `error` | Cuándo |
|---|---|---|
| 400 | `imagen_invalida` | No es JPG ni PNG, pesa más de 5 MB o no se puede leer |
| 503 | `modelo_no_disponible` | Falta el `.onnx` o su sha256 no coincide |
| 503 | `vision_no_disponible` | (lo responde `svc-agente`) svc-vision no está encendido |

Documentación interactiva: http://127.0.0.1:8001/docs

## Logs estructurados

Igual que el agente, cada diagnóstico escribe una línea JSON (`docker compose logs -f svc-vision`):

```json
{"evento": "diagnostico_respuesta", "fecha": "2026-12-09T03:31:06.892Z", "clase": "antracnosis", "confianza": 0.9812,
 "probabilidades": {"antracnosis": 0.9812, "sano": 0.0165, "rona": 0.0023}, "modelo_version": "aguacate-vgg16-v1",
 "bytes": 41723, "duracion_ms": 460}
```

Los errores salen como `diagnostico_error`. No se guarda la foto.

## Cómo correrlo

Con Docker, desde `svc-agente/` (levanta agente, base y svc-vision):

```bash
docker compose up -d --build
```

Abre http://127.0.0.1:8000 y da clic en **Diagnósticos**.

Sin Docker (Python 3.12), desde `svc-vision/`:

```bash
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
uvicorn app.main:app --port 8001
```

El agente lo busca en `VISION_URL` (por defecto `http://127.0.0.1:8001`).

## Pruebas

```bash
pytest
```

`tests/test_endpoints.py` usa un clasificador falso; `tests/test_vision.py` prueba el preprocesamiento y el redondeo con una sesión falsa de onnxruntime y, en la última prueba, **carga el modelo real** y comprueba su sha256.

Con Docker, sin instalar Python:

```bash
docker build -t agroia-svc-vision .
docker run --rm -v "${PWD}:/app" -w /app agroia-svc-vision sh -c "pip install -q pytest==9.1.1 httpx2==2.16.0 && python -m pytest"
```

## Límites

- Se entrenó con fotos de **frutos**: con hojas, ramas o fotos de otra cosa responde una de las tres clases de todos modos. Por eso la web pide una foto del fruto y avisa cuando la confianza es menor a 60 %.
- Es orientativo y no sustituye el diagnóstico de un profesional.
