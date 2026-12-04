"""API REST con FastAPI para predecir el costo de mantenimiento de un vehículo.

Carga el modelo entrenado (`modelo_mantenimiento.pkl`) mediante Joblib
sin reentrenar en ejecución y mantiene habilitado Swagger UI en `/docs`.
"""

from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

# Ruta del modelo serializado generado por entrenar.py
BASE_DIR = Path(__file__).resolve().parent
RUTA_MODELO = BASE_DIR / "modelo_mantenimiento.pkl"

if not RUTA_MODELO.exists():
    raise FileNotFoundError(
        f"No se encontró el archivo '{RUTA_MODELO.name}'. "
        "Ejecuta primero 'python entrenar.py' para entrenar y guardar el modelo."
    )

# Cargar el modelo entrenado (main.py NO entrena, solo carga el .pkl)
modelo = joblib.load(RUTA_MODELO)

# Crear la aplicación FastAPI manteniendo Swagger (/docs) habilitado en producción
app = FastAPI(
    title="API de Predicción de Costo de Mantenimiento Vehicular",
    description=(
        "API REST con FastAPI y Scikit-learn para el Ejercicio 2: "
        "predicción del costo de mantenimiento de un vehículo según "
        "los kilómetros recorridos (en miles). "
        "Usa el endpoint POST /predecir desde Swagger UI (/docs) para realizar pruebas."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
)


class DatosVehiculo(BaseModel):
    """Esquema de entrada validado con Pydantic."""

    kilometros_miles: float = Field(
        ...,
        ge=0,
        description=(
            "Kilómetros recorridos por el vehículo en miles "
            "(ejemplo: 100 equivale a 100.000 km)."
        ),
        examples=[100],
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {"kilometros_miles": 100},
            ]
        }
    }


class PrediccionResponse(BaseModel):
    """Esquema JSON de respuesta de la predicción."""

    kilometros_miles: float
    kilometros_reales: float
    costo_mantenimiento_miles_cop: float
    costo_mantenimiento_cop: float


@app.get("/", tags=["Estado"])
def inicio():
    """Endpoint raíz de verificación de estado de la API."""
    return {
        "mensaje": "API de Predicción de Costo de Mantenimiento Vehicular (Ejercicio 2) activa.",
        "modelo": RUTA_MODELO.name,
        "documentacion_swagger": "/docs",
        "endpoint_prediccion": "/predecir",
        "ejemplo_payload": {"kilometros_miles": 100},
    }


@app.post(
    "/predecir",
    response_model=PrediccionResponse,
    tags=["Predicción"],
    summary="Predecir costo de mantenimiento según kilometraje",
)
def predecir(datos: DatosVehiculo):
    """Predice el costo de mantenimiento en miles de COP y su equivalente en COP."""
    entrada = pd.DataFrame({"kilometros_miles": [datos.kilometros_miles]})
    costo_miles = float(modelo.predict(entrada)[0])

    kilometros_miles = round(float(datos.kilometros_miles), 2)
    kilometros_reales = round(float(datos.kilometros_miles) * 1000, 2)
    costo_mantenimiento_miles_cop = round(costo_miles, 2)
    costo_mantenimiento_cop = round(costo_miles * 1000, 2)

    return PrediccionResponse(
        kilometros_miles=kilometros_miles,
        kilometros_reales=kilometros_reales,
        costo_mantenimiento_miles_cop=costo_mantenimiento_miles_cop,
        costo_mantenimiento_cop=costo_mantenimiento_cop,
    )
