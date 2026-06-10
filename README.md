# Clasificador de Basura

Aplicación web para clasificar residuos reciclables usando una CNN entrenada con TensorFlow/Keras, una API en FastAPI y una interfaz en React + Vite.

## Estructura

```text
backend/
frontend/
entrenamiento/
docker/
docker-compose.yml
```

## Requisitos

- Python 3.11+
- Node.js 20+
- Docker y Docker Compose opcionales

## Entrenamiento

Instala dependencias del módulo de entrenamiento:

```bash
pip install -r entrenamiento/requirements.txt
```

Prepara el dataset:

```bash
python entrenamiento/src/prepare_dataset.py
```

Entrena el modelo:

```bash
python entrenamiento/src/train.py
```

Evalúa y genera métricas finales:

```bash
python entrenamiento/src/evaluate.py
```

Los artefactos se guardan en `entrenamiento/outputs/`.

## Backend

Instala dependencias:

```bash
pip install -r backend/requirements.txt
```

Ejecuta la API:

```bash
uvicorn backend.app.main:app --reload
```

Endpoints:

- `GET /api/health`
- `POST /api/predict`

## Frontend

Instala dependencias:

```bash
cd frontend
npm install
npm run dev
```

El frontend usa proxy local hacia `http://localhost:8000`.

## Docker

Levanta frontend y backend:

```bash
docker compose up --build
```

- Frontend: `http://localhost:8080`
- Backend: `http://localhost:8000`

## Respuesta de predicción

```json
{
  "categoria": "plastic",
  "categoria_es": "Plástico",
  "confianza": 0.92,
  "recomendacion": "Depositar en el contenedor de reciclaje para plásticos.",
  "top_predictions": [
    {
      "categoria": "plastic",
      "categoria_es": "Plástico",
      "confianza": 0.92
    }
  ]
}
```
