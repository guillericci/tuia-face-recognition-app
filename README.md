# TP1 - Sistema de Reconocimiento Facial

Sistema de detección, alineación, extracción de embeddings e identificación/verificación facial.

**Equipo:** Ignacio Cicoria y Guillermo Ricci.

| Notebook | Contenido | Colab (con salidas) |
|---|---|---|
| [1-pre-processing.ipynb](1-pre-processing.ipynb) | Dataset, EDA, control de calidad, alineación, clustering, augmentation y splits | [Notebook 1](https://drive.google.com/file/d/1CLFd5Z4PsHqd01pKDpY_4h0IHU4EHsfm/view?usp=drive_link) |
| [2-train.ipynb](2-train.ipynb) | CNN propia vs. ArcFace, evaluación, umbral y exportación | [Notebook 2](https://drive.google.com/file/d/1AUSdvRukwH5_TYsS_DPtICW2WWTuzdHc/view?usp=drive_link) |

> 📄 El enunciado completo del trabajo práctico está en [ENUNCIADO.md](ENUNCIADO.md).

## Objetivo del backend

Implementar una API asincrónica en Python que permita:

- Registrar identidades (`/insert`)
- Ejecutar inferencia sobre una imagen (`/predict`)
- Consultar el estado del procesamiento asincrónico (`/status/{job_id}`)

La API responde `HTTP 202` con un `job_id` y luego permite consultar el resultado con estado:

```json
{
  "status": "done | inProgress | failed",
  "link": "url | none"
}
```

## Estructura

```text
tuia-face-recognition-app/
├── 1-pre-processing.ipynb       # Parte 1: dataset y preprocesamiento
├── 2-train.ipynb                # Parte 2: entrenamiento y comparación de modelos
├── src/
│   ├── app/
│   │   └── main.py              # App FastAPI + /health
│   ├── frontend/                # UI Gradio provista por la cátedra
│   │   ├── app.py
│   │   └── gradio_ui.py
│   └── lib/
│       ├── api.py               # Endpoints /upload, /insert, /predict, /status, /files
│       ├── config.py            # Configuración vía .env
│       ├── schemas.py
│       ├── services/
│       │   ├── face_service.py  # ⚠️ Funciones a implementar
│       │   └── task_manager.py
│       └── storage/
│           ├── base.py
│           ├── embedding_store.py   # Persistencia en JSON
│           └── pgvector_store.py    # Persistencia en PostgreSQL + pgvector
├── models/                      # Modelo entrenado (.pth / .onnx), no se versiona
├── output/                      # Imágenes subidas y resultados, no se versiona
├── requirements.txt
├── Dockerfile
├── Dockerfile.frontend
├── docker-compose.yml
├── .env.docker.example
└── .env.local.example
```

# Preparando el ambiente local

## Requisitos para trabajar de forma local

- Python 3.12
- Docker

## Configurá tu modelo

La app usa dos archivos `.onnx` del paquete `buffalo_l` de InsightFace, que no se versionan. Descargalos y copialos en `models/` (en la raíz del repositorio):

| Archivo | Uso | Descarga |
|---|---|---|
| `w600k_r50.onnx` | Reconocedor (embedding de 512) | [Reconocedor](https://drive.google.com/file/d/1NQEqQ9Kv9a9kvMPg7YxxJtT51MvfqQly/view?usp=drive_link) |
| `det_10g.onnx` | Detector de rostros SCRFD | [Detector](https://drive.google.com/file/d/1rLfa1nk_FEgjehmXdRlgFRHreRHc1So7/view?usp=drive_link) |
| `custom_cnn.onnx` | CNN propia (solo para reproducir la comparación) | [CNN](https://drive.google.com/file/d/1lUlJQ-8w5STXm3I2ec-wIaduQGIaFJd8/view?usp=drive_link) |

Los `.env.*.example` ya están configurados para estos archivos. Si se usa otro modelo, guardalo dentro de la carpeta `models`. El backend admite modelos con extensión **.pth** (PyTorch, se carga con `torch.load` el modelo completo) o **.onnx** (se carga con `onnxruntime`). Si usan otro framework, expórtenlo a **.onnx**.

Recordá actualizar la configuración del `.env` correspondiente (`MODEL_NAME`, `EMBEDDING_DIM`, `FACE_SIZE`, `SIMILARITY_THRESHOLD`) para que apunte a tu modelo.

> El backend no arranca si no existe el archivo `models/<MODEL_NAME>`.

Con docker compose, el entorno reinicia la aplicación y actualiza el código automáticamente al detectar cambios. Lo mismo ocurre en local si usan `--reload`.

El reinicio automático puede no funcionar en algunas versiones de Docker Desktop para *Windows*. En ese caso, vuelvan a correr los comandos del siguiente apartado para actualizar el código dentro de Docker.

## Opción 1 - Corriendo dentro de Docker

### 1. Construí y corré la aplicación

Ajustá el archivo **.env.docker.example** a tus necesidades. Luego corré desde la terminal:

```bash
docker compose build
docker compose up -d
```

## Opción 2 - Configurando el ambiente local

### 1. Instalá uv

Para usuarios de Linux o Mac:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Para usuarios de Windows:

```bash
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

[Documentación de uv](https://docs.astral.sh/uv/getting-started/installation/).

### 2. Configurá un ambiente virtual con Python 3.12

```bash
uv venv --python 3.12 .venv
```

### 3. Activá el ambiente virtual

```bash
source .venv/bin/activate
```

### 4. Instalá las dependencias

```bash
uv pip install -r requirements.txt
```

### 5. Iniciá la base de datos

```bash
docker compose up postgres -d
```

### 6. Iniciá el frontend

```bash
cd src
uvicorn frontend.app:app --port 8080
```

### 7. Iniciá el backend

Ajustá el archivo *.env.local.example* a tus necesidades. Desde la carpeta `src`, en otra terminal:

```bash
cp ../models/<NOMBRE_DE_TU_MODELO> models/
cp ../.env.local.example .env
uvicorn app.main:app --reload --port 8000
```

## Configuración

No hardcodeen parámetros: configúrenlos mediante `.env`.

1. Para la ejecución local, copien `.env.local.example` a `src/.env`.
2. Ajusten las variables del modelo, los paths y el threshold.
3. Configuren el detector: `DETECTOR_MODEL_NAME` (opcional, archivo `.pth`/`.onnx` en `models/`), `DET_SCORE_THRESHOLD`, `DET_INPUT_SIZE`, `MIN_FACE_SIZE` y `ALIGN_MARGIN`. Si su detector viene de una librería, sobrescriban `_load_detector` en `face_service.py`.
4. Opcional (habilitado por defecto): configuren la conexión a PostgreSQL + pgvector (`USE_PGVECTOR`). Con `USE_PGVECTOR=false`, los embeddings se guardan en un archivo JSON (`EMBEDDINGS_PATH`).

## Endpoints

- Backend: `http://localhost:8000` (documentación Swagger en `http://localhost:8000/docs`)
- PostgreSQL/pgvector: `localhost:5432`
- Frontend (provisto por la cátedra): `http://localhost:8080`

## Pipeline

### Provisto por la cátedra

- API asincrónica (`/upload`, `/insert`, `/predict`, `/status`) y manejo de jobs.
- Carga del modelo (`.pth` / `.onnx`) desde `models/`.
- Búsqueda por similitud configurable (`cosine` o `l2`) e identificación (`identify`).
- Manejo de desconocidos con `SIMILARITY_THRESHOLD`.
- Persistencia configurable en JSON o en PostgreSQL + pgvector (`USE_PGVECTOR`).
- Frontend para registrar identidades, predecir y visualizar los resultados (cajas, etiquetas y keypoints).

### Implementado por el grupo

La detección, la alineación y el preprocesamiento están en módulos de `src/lib/` que usan tanto las notebooks como la app, así el modelo recibe en producción exactamente la misma entrada que en la evaluación.

```text
imagen (BGR)
 └─ detect_faces   SCRFD (det_10g.onnx), entrada 320×320, margen negro previo (DET_PAD_FRAC)
                   descarta score < DET_SCORE_THRESHOLD y caras con lado < MIN_FACE_SIZE
 └─ align_face     recorte con margen (ALIGN_MARGIN) → 5 landmarks → alineación a la plantilla
                   ArcFace de 112×112; keypoints relativos a la caja
 └─ extract_embedding_from_face
                   BGR→RGB, (x − 127,5) / 127,5, CHW → w600k_r50.onnx → normalización L2 (512)
 └─ identify       coseno contra los registros; unknown si el mejor score < SIMILARITY_THRESHOLD
```

| Archivo | Contenido |
|---|---|
| `src/lib/services/face_service.py` | Las tres funciones, y `_load_detector` sobrescrito para cargar SCRFD desde `models/` |
| `src/lib/face_pipeline.py` | `detect_boxes`, `align_from_box` y la carga del detector (compartido con las notebooks) |
| `src/lib/preprocess.py` | Normalización de entrada del modelo |
| `src/lib/augmentations.py` | Augmentation de entrenamiento (notebook 2) |
| `src/models/custom_cnn.py` | Arquitectura de la CNN propia |

## Modelo y fine-tuning

**Modelo elegido:** ArcFace ResNet-50 de InsightFace (`w600k_r50.onnx`, paquete `buffalo_l`), sin reentrenar. Entrenado sobre WebFace600K, embedding de 512. Licencia: **solo uso no comercial / investigación**. 

Se comparó con una **CNN propia** entrenada desde cero (detalle en `2-train.ipynb`):

- 4 bloques `[conv3×3, BN, ReLU] ×2 + MaxPool`, global average pooling, dropout 0,3, embedding de 128 con BatchNorm y L2. 1,21 M de parámetros.
- Entrenada como clasificador de 73 identidades (cross-entropy con label smoothing 0,1). Se usa la capa previa al clasificador como embedding.
- AdamW (lr 1e-3, weight decay 5e-4), CosineAnnealing, batch 128, 40 épocas con early stopping y augmentation.
- Se probaron 3 variantes: cabeza flatten, cabeza GAP y GAP con sampler balanceado. Se eligió GAP por tener el menor EER en identidades no vistas.

**Métricas** sobre `test_open` (16 identidades que ningún modelo vio en entrenamiento ni en la calibración):

| Métrica | CNN propia | ArcFace R50 |
|---|---|---|
| AUC | 0,891 | 1,000 |
| EER | 19,2 % | 0,12 % |
| TAR @ FAR = 1e-3 | 0,145 | 0,999 |
| Top-1 (galería de 3 fotos por persona) | 0,707 | 1,000 |
| Precision / Recall / F1 macro (con umbral) | 0,870 / 0,333 / 0,400 | 1,000 / 1,000 / 1,000 |
| Desconocidos rechazados | 97,1 % | 100 % |
| Latencia CPU por rostro | 6 ms | 114 ms |
| Tamaño | 4,8 MB | 174 MB |

**Por qué ArcFace.** La CNN separa bien a las 73 personas con las que se entrenó, pero no generaliza a personas nuevas: su EER pasa de 9,7 % con identidades vistas a 19,2 % con no vistas, y con el umbral de la app rechaza el 86 % de los pares de una misma persona. ArcFace se entrenó con cientos de miles de identidades y con una loss de margen angular, que agrupa mejor a cada persona. Es más pesado y lento, pero para una API asincrónica en CPU es aceptable. Hay dos factores que lo favorecen en la comparación (posible solapamiento de celebridades con WebFace y curación del dataset hecha con ArcFace), pero el resultado se mantuvo con un dataset propio de 5 personas.

**Umbral:** `SIMILARITY_THRESHOLD = 0.2433` (coseno). Se calibró en `val_open` como el umbral que deja pasar 1 impostor cada 1.000 pares (FAR = 1e-3), porque el error más grave en la app es confundir a una persona con otra. En `test_open` da FAR = 5·10⁻⁵ y FRR = 0,39 %.

**Errores.** Los pocos errores de ArcFace son fotos de muy baja resolución, con iluminación de escenario u oclusiones (todos los falsos negativos son de una misma identidad). La CNN, además, confunde personas por pose, encuadre o fondo parecidos, no solo por parecido físico.

## Dataset

**Fuente:** [Pins Face Recognition](https://www.kaggle.com/datasets/hereisburak/pins-face-recognition) (Kaggle, licencia CC0). Fotos de 105 celebridades recopiladas de Pinterest y ya recortadas alrededor de la cara. Se usa solo con fines académicos y no se redistribuye.

**Cantidad y balance:** 17.534 imágenes originales; después de la limpieza quedan **17.389 imágenes de 105 identidades**, entre 86 y 233 por persona (mediana 168). El desbalance es moderado (2,7×) y no hizo falta corregirlo: un sampler balanceado no mejoró los resultados.

**Variaciones:** pose (8,1 % de rostros casi de perfil), fotos en blanco y negro (7,7 %), iluminación variable, accesorios y oclusiones. El 46 % de los rostros mide menos de 112 px y se amplía al alinear.

**Reglas de filtrado:**

| Regla | Descartadas |
|---|---|
| Sin rostro o rostro menor a 40 px | 0 |
| Dos caras de tamaño parecido (no se sabe cuál es la etiqueta) | 3 |
| Duplicados (pHash, misma identidad) | 135 |
| Errores de etiqueta y outliers (detectados con embeddings) | 7 |

Los casi-duplicados (misma escena) se agrupan y cada grupo va completo a un solo split, para evitar fuga entre train y test.

**Splits:** 73 identidades para entrenar la CNN (train / val / test: 8.550 / 1.844 / 1.823 imágenes) y 32 identidades nunca vistas para el escenario de la app: `val_open` (16, para calibrar el umbral) y `test_open` (16, para la evaluación final).

**Dataset propio:** 5 personas con unas 15 fotos de celular cada una, usado solo para probar el sistema en condiciones reales. Las fotos no se suben al repositorio.

## Notas importantes

- Para usar `pgvector`, levanten `postgres` y definan `USE_PGVECTOR=true` en `.env`.
- Si cambian `EMBEDDING_DIM`, la tabla `embeddings` se recrea y se borran los registros previos.
- Los modelos (`*.pth`, `*.onnx`) y los datos no se versionan (ver `.gitignore`). Coloquen el modelo entrenado en `models/` y súbanlo a un link **público de solo lectura** para que los docentes puedan descargarlo.
