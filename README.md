# API de Predicción del Costo de Mantenimiento Vehicular (Ejercicio 2 — Regresión Lineal + FastAPI)

Backend en Python que resuelve el **Ejercicio 2: Predicción del costo de mantenimiento de un vehículo** siguiendo paso a paso el flujo de **Machine Learning con Scikit-learn, Pandas, Matplotlib, Joblib y FastAPI**, listo para ejecutar localmente, subir a GitHub, desplegar en **Render** y probar directamente desde **Swagger UI (`/docs`)**.

---

## Estructura del proyecto

```text
TrabajoFinalRegresionLineal/
├── venv/                        # Entorno virtual local (ignorado en Git)
├── entrenar.py                  # Script de entrenamiento (bloques 1 a 8)
├── modelo_mantenimiento.pkl     # Modelo LinearRegression serializado con Joblib
├── grafica_regresion.png        # Gráfica de dispersión + recta generada por Matplotlib
├── main.py                      # API REST con FastAPI (carga el .pkl sin reentrenar)
├── requirements.txt             # Dependencias congeladas con pip freeze
├── render.yaml                  # Configuración lista para despliegue en Render
├── .gitignore                   # Archivos ignorados por Git (venv, __pycache__, etc.)
└── README.md                    # Documentación local, análisis y despliegue
```

---

## Dataset del Ejercicio 2

| Kilómetros recorridos (`kilometros_miles`) | Kilómetros reales | Costo de mantenimiento (`costo_mantenimiento_miles_cop`) | Costo real (COP) |
| :---: | :---: | :---: | :---: |
| 10 | 10.000 km | 150 | \$150.000 |
| 20 | 20.000 km | 190 | \$190.000 |
| 30 | 30.000 km | 220 | \$220.000 |
| 40 | 40.000 km | 270 | \$270.000 |
| 50 | 50.000 km | 300 | \$300.000 |
| 60 | 60.000 km | 340 | \$340.000 |
| 70 | 70.000 km | 380 | \$380.000 |
| 80 | 80.000 km | 420 | \$420.000 |

---

## 1. Paso a paso local (siguiendo la guía HTML)

### Paso 1: Crear y activar el entorno virtual (`venv`)

En la carpeta raíz del proyecto:

```bash
python -m venv venv
```

Activar el entorno virtual según tu sistema operativo:

- **Windows (PowerShell):**
  ```powershell
  .\venv\Scripts\Activate.ps1
  ```
- **Windows (CMD):**
  ```cmd
  venv\Scripts\activate.bat
  ```
- **macOS / Linux:**
  ```bash
  source venv/bin/activate
  ```

### Paso 2: Instalar librerías y generar `requirements.txt`

```bash
pip install pandas scikit-learn joblib fastapi uvicorn matplotlib
```

Para regenerar `requirements.txt` después de instalar librerías:

- **macOS / Linux / Git Bash:**
  ```bash
  pip freeze > requirements.txt
  ```
- **Windows PowerShell** (recomendado con codificación ASCII/UTF-8 para evitar UTF-16 en Render):
  ```powershell
  pip freeze | Set-Content -Encoding ascii requirements.txt
  ```

> Si acabas de clonar el repositorio, solo necesitas ejecutar:
> ```bash
> pip install -r requirements.txt
> ```

### Paso 3: Entrenar el modelo y generar `modelo_mantenimiento.pkl`

```bash
python entrenar.py
```

El script `entrenar.py` ejecuta los 8 bloques numerados de la guía:
1. **Datos de entrenamiento** con `pandas.DataFrame`.
2. **Identificación de variables** usando doble corchete en `X = df[["kilometros_miles"]]` y `y = df["costo_mantenimiento_miles_cop"]`.
3. **Creación del modelo** `LinearRegression()`.
4. **Entrenamiento del modelo** con `modelo.fit(X, y)` y despliegue de pendiente (`coef_`) e intercepto (`intercept_`).
5. **Predicción de prueba** para `100` (`100.000` kilómetros recorridos).
6. **Evaluación del modelo** con $R^2$ (`r2_score`) y MAE (`mean_absolute_error`).
7. **Gráfica con `matplotlib`** (dispersión + recta de regresión + punto de prueba de 100 mil km) usando `plt.show()` y guardando también `grafica_regresion.png`.
8. **Guardado del modelo** con `joblib.dump(modelo, "modelo_mantenimiento.pkl")`.

> **Nota sobre `plt.show()`:** al ejecutar `python entrenar.py` en local, se abrirá la ventana con la gráfica de Matplotlib. **Cierra esa ventana** para que el script continúe con el paso 8 y guarde `modelo_mantenimiento.pkl`. Si deseas ejecutarlo sin ventana gráfica (por ejemplo, en servidores o en Render), usa `MPLBACKEND=Agg python entrenar.py`.

### Paso 4: Ejecutar la API con FastAPI y Uvicorn

`main.py` **no entrena el modelo**: carga directamente `modelo_mantenimiento.pkl` mediante `joblib.load(...)`, valida los datos de entrada con **Pydantic** (`BaseModel`) y expone la documentación interactiva **Swagger UI** en `/docs`.

```bash
uvicorn main:app --reload
```

Una vez activo en local:
- **Estado de la API (`GET /`):** `http://127.0.0.1:8000/`
- **Swagger UI (`GET /docs`):** `http://127.0.0.1:8000/docs`
- **Endpoint de predicción (`POST /predecir`):** `http://127.0.0.1:8000/predecir`

#### Ejemplo de solicitud (`POST /predecir`)

```json
{
  "kilometros_miles": 100
}
```

#### Respuesta JSON (`200 OK`)

```json
{
  "kilometros_miles": 100.0,
  "kilometros_reales": 100000.0,
  "costo_mantenimiento_miles_cop": 495.24,
  "costo_mantenimiento_cop": 495238.1
}
```

#### Validación automática con Pydantic (`422 Unprocessable Entity`)

Si se envía un JSON inválido (por ejemplo `{"kilometros_miles": "texto"}`, un valor negativo como `{"kilometros_miles": -5}` o sin el campo requerido `{}`), FastAPI responde automáticamente con código HTTP **`422 Unprocessable Entity`** detallando el error de validación.

---

## 2. Resultados del modelo y respuesta técnica de análisis

### Parámetros y métricas obtenidas

| Parámetro / Métrica | Valor obtenido |
| :--- | :--- |
| **Pendiente (`coef_`)** | `3.8452` miles de COP por cada 1.000 km |
| **Intercepto (`intercept_`)** | `110.7143` miles de COP |
| **Ecuación de la recta** | $y = 3.8452x + 110.7143$ |
| **Coeficiente de determinación ($R^2$)** | `0.9986` (`99.86%` de la varianza explicada) |
| **Error Absoluto Medio (MAE)** | `2.6190` miles de COP (`$2,619.05` COP) |
| **Predicción para `100` (100.000 km)** | `495.24` miles de COP (`$495,238.10` COP) |

### Respuesta a la pregunta de análisis: *¿Cómo influye el kilometraje en los costos de mantenimiento?*

El kilometraje ejerce una **influencia directa, positiva y fuertemente lineal** sobre el costo de mantenimiento del vehículo:

1. **Tasa de crecimiento constante (pendiente $m = 3.8452$):** por cada **1.000 kilómetros adicionales** recorridos, el costo de mantenimiento aumenta en promedio **3,85 miles de COP (aproximadamente \$3.845 COP)**, lo que equivale a un incremento cercano a **\$38.452 COP por cada 10.000 km** recorridos. Esto refleja el desgaste progresivo de consumibles y componentes mecánicos (aceite, filtros, frenos, llantas y correas).
2. **Costo base fijo (intercepto $b = 110.7143$):** aun con kilometraje mínimo, el modelo estima un componente base de **110,71 miles de COP (\$110.714 COP)** atribuible a inspecciones preventivas periódicas y costos fijos de mantenimiento por tiempo.
3. **Calidad del ajuste ($R^2 = 0.9986$ y $\text{MAE} = 2.6190$ miles de COP):** el kilometraje explica el **99,86%** de la variabilidad observada en los costos históricos, con una desviación promedio de solo **\$2.619 COP** entre los valores reales y los predichos. Esto confirma que la regresión lineal simple describe con altísima precisión la relación dentro del rango observado (`10.000` a `80.000` km).
4. **Proyección y consideración sobre extrapolación (`100.000` km):** para `kilometros_miles = 100` (`100.000` km), el modelo estima un costo de **495,24 miles de COP (\$495.238,10 COP)**. Dado que `100.000` km está por encima del rango histórico de entrenamiento (`10.000`–`80.000` km), esta predicción constituye una **extrapolación**: es una excelente referencia lineal bajo desgaste normal, aunque en la práctica vehicular a altos kilometrajes pueden aparecer mantenimientos mayores no lineales (kit de repartición, suspensión o embrague).

---

## 3. Subir a GitHub, desplegar en Render y probar en Swagger (`/docs`)

### Paso 1: Subir el proyecto a GitHub

Verifica que `venv/` no se suba (ya está incluido en `.gitignore`) y sube el código a tu repositorio:

```bash
git init
git add .
git commit -m "Backend Regresión Lineal Ejercicio 2 con FastAPI listo para Render"
git branch -M main
git remote add origin https://github.com/<TU_USUARIO>/<TU_REPOSITORIO>.git
git push -u origin main
```

### Paso 2: Desplegar el servicio en Render

Puedes desplegar de dos maneras:

#### Opción A — Configuración manual en Render (Web Service)
1. Ingresa a [render.com](https://render.com) y selecciona **New + → Web Service**.
2. Conecta tu repositorio de GitHub.
3. Configura los siguientes campos:
   - **Runtime:** `Python 3` (versión `>= 3.12`)
   - **Build Command:**
     ```bash
     pip install -r requirements.txt && MPLBACKEND=Agg python entrenar.py
     ```
     *(Instala todas las dependencias y regenera `modelo_mantenimiento.pkl` con la versión exacta de Scikit-learn del servidor antes de arrancar la API; además el archivo `.pkl` también está incluido en el repositorio.)*
   - **Start Command:**
     ```bash
     uvicorn main:app --host 0.0.0.0 --port $PORT
     ```
   - **Health Check Path:** `/`
4. Haz clic en **Create Web Service** y espera a que el estado cambie a **Live**.

#### Opción B — Despliegue automático con Blueprint (`render.yaml`)
El repositorio incluye `render.yaml` preconfigurado. En Render selecciona **New + → Blueprint**, elige tu repositorio y confirma el despliegue.

### Paso 3: Probar las predicciones en Swagger UI desde el enlace desplegado

FastAPI mantiene **Swagger UI habilitado en producción** (`docs_url="/docs"`). Una vez desplegado en Render (por ejemplo `https://api-mantenimiento-vehiculo.onrender.com`):

1. Abre en el navegador:
   ```text
   https://<TU-URL-EN-RENDER>.onrender.com/docs
   ```
2. Haz clic en el endpoint **`POST /predecir`** para desplegarlo.
3. Pulsa el botón **Try it out**.
4. En el cuadro **Request body**, verifica o ingresa el ejemplo del Ejercicio 2 (`100` = `100.000` km):
   ```json
   {
     "kilometros_miles": 100
   }
   ```
5. Pulsa **Execute** y revisa la respuesta en la sección **Server response** (`200 OK`):
   ```json
   {
     "kilometros_miles": 100,
     "kilometros_reales": 100000,
     "costo_mantenimiento_miles_cop": 495.24,
     "costo_mantenimiento_cop": 495238.1
   }
   ```
6. También puedes probar distintos kilometrajes (por ejemplo `45`, `60`, `120`) o comprobar el código **`422`** enviando un valor negativo o un texto no numérico.
