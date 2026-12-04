"""Entrenamiento del modelo de Regresión Lineal — Ejercicio 2.

Predicción del costo de mantenimiento de un vehículo en función
de los kilómetros recorridos (en miles).
"""

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# 1. Datos de entrenamiento
datos = {
    "kilometros_miles": [10, 20, 30, 40, 50, 60, 70, 80],
    "costo_mantenimiento_miles_cop": [150, 190, 220, 270, 300, 340, 380, 420],
}
df = pd.DataFrame(datos)

print("=== 1. Datos de entrenamiento (Ejercicio 2) ===")
print(df)
print()

# 2. Identificación de variables (doble corchete en X para DataFrame 2D)
X = df[["kilometros_miles"]]
y = df["costo_mantenimiento_miles_cop"]

# 3. Crear el modelo
modelo = LinearRegression()

# 4. Entrenar el modelo
modelo.fit(X, y)

pendiente = float(modelo.coef_[0])
intercepto = float(modelo.intercept_)
print("=== 4. Parámetros del modelo entrenado ===")
print(f"Pendiente (coef_): {pendiente:.4f}")
print(f"Intercepto (intercept_): {intercepto:.4f}")
print(f"Ecuación de la recta: y = {pendiente:.4f}x + {intercepto:.4f}")
print()

# 5. Predicción de prueba (100 = 100.000 kilómetros recorridos)
kilometros_prueba = 100
entrada_prueba = pd.DataFrame({"kilometros_miles": [kilometros_prueba]})
prediccion_miles_cop = float(modelo.predict(entrada_prueba)[0])
prediccion_cop = prediccion_miles_cop * 1000

print("=== 5. Predicción de prueba ===")
print(
    f"Kilómetros recorridos: {kilometros_prueba} mil km "
    f"({kilometros_prueba * 1000:,} km)"
)
print(f"Costo estimado (miles de COP): {prediccion_miles_cop:.2f}")
print(f"Costo estimado (COP): ${prediccion_cop:,.2f} COP")
print()

# 6. Evaluación del modelo (R2 y MAE)
y_pred = modelo.predict(X)
r2 = r2_score(y, y_pred)
mae = mean_absolute_error(y, y_pred)

print("=== 6. Evaluación del modelo ===")
print(f"R² (Coeficiente de determinación): {r2:.4f} ({r2 * 100:.2f}%)")
print(
    f"MAE (Error Absoluto Medio): {mae:.4f} miles de COP "
    f"(${mae * 1000:,.2f} COP)"
)
print()

# 7. Gráfica con matplotlib
plt.figure(figsize=(9, 5))
plt.scatter(
    X["kilometros_miles"],
    y,
    color="#2563eb",
    s=70,
    label="Datos reales (entrenamiento)",
    zorder=3,
)

x_linea = pd.DataFrame({"kilometros_miles": [10, 80, kilometros_prueba]})
y_linea = modelo.predict(x_linea)
plt.plot(
    x_linea["kilometros_miles"],
    y_linea,
    color="#dc2626",
    linewidth=2,
    label=f"Recta de regresión (y = {pendiente:.2f}x + {intercepto:.2f})",
    zorder=2,
)

plt.scatter(
    [kilometros_prueba],
    [prediccion_miles_cop],
    color="#16a34a",
    s=95,
    marker="D",
    label=f"Predicción 100 mil km ({prediccion_miles_cop:.2f} miles COP)",
    zorder=4,
)

plt.title("Ejercicio 2: Regresión Lineal — Costo de mantenimiento vs. Kilometraje")
plt.xlabel("Kilómetros recorridos (en miles)")
plt.ylabel("Costo de mantenimiento (en miles de COP)")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig("grafica_regresion.png", dpi=150)
plt.show()

# 8. Guardar el modelo entrenado
ruta_modelo = "modelo_mantenimiento.pkl"
joblib.dump(modelo, ruta_modelo)
print("=== 8. Modelo guardado ===")
print(f"Modelo serializado correctamente en: {ruta_modelo}")
