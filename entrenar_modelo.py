import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.metrics import accuracy_score, classification_report, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

print("=" * 60)
print("ENTRENAMIENTO DE MODELOS DE IA - TRANSMILENIO")
print("=" * 60)

# 1. Cargar los datos
ruta_datos = 'data/processed/viajes_transmilenio.csv'
if not os.path.exists(ruta_datos):
    print(f"❌ Error: No se encuentra el archivo {ruta_datos}")
    print("Por favor, ejecuta primero generar_datos.py")
    exit()

df = pd.read_csv(ruta_datos)
print(f"✅ Datos cargados: {df.shape[0]} filas, {df.shape[1]} columnas")

# 2. Seleccionar características y variable objetivo
print("\n🔍 Columnas disponibles:")
for col in df.columns:
    print(f"   - {col}")

# Definir características (features) y variables objetivo (targets)
caracteristicas = ['hora', 'fin_semana', 'hora_pico', 'lluvia', 'tiempo_estimado']
objetivo_clasificacion = 'retraso'
objetivo_regresion = 'tiempo_real'

print(f"\n🎯 Características seleccionadas: {caracteristicas}")
print(f"🎯 Clasificación: predecir '{objetivo_clasificacion}' (0: sin retraso, 1: con retraso)")
print(f"🎯 Regresión: predecir '{objetivo_regresion}' (minutos)")

# 3. Preparar los datos
X = df[caracteristicas]
y_clas = df[objetivo_clasificacion]
y_reg = df[objetivo_regresion]

# Dividir en entrenamiento y prueba (80% entrenamiento, 20% prueba)
X_train, X_test, y_clas_train, y_clas_test = train_test_split(
    X, y_clas, test_size=0.2, random_state=42, stratify=y_clas
)

X_train_reg, X_test_reg, y_reg_train, y_reg_test = train_test_split(
    X, y_reg, test_size=0.2, random_state=42
)

print(f"\n📊 División de datos:")
print(f"   Conjunto de entrenamiento: {X_train.shape[0]} muestras")
print(f"   Conjunto de prueba: {X_test.shape[0]} muestras")

# 4. Entrenar modelo de CLASIFICACIÓN (Árbol de Decisión)
print("\n" + "=" * 60)
print("MODELO 1: CLASIFICACIÓN (Árbol de Decisión)")
print("=" * 60)

modelo_clas = DecisionTreeClassifier(max_depth=5, random_state=42)
modelo_clas.fit(X_train, y_clas_train)

# Predecir en el conjunto de prueba
y_clas_pred = modelo_clas.predict(X_test)

# Evaluar
accuracy = accuracy_score(y_clas_test, y_clas_pred)
print(f"✅ Exactitud (Accuracy): {accuracy:.4f}")
print("\n📋 Reporte de clasificación:")
print(classification_report(y_clas_test, y_clas_pred))

# 5. Entrenar modelo de REGRESIÓN (Random Forest)
print("\n" + "=" * 60)
print("MODELO 2: REGRESIÓN (Random Forest)")
print("=" * 60)

modelo_reg = RandomForestRegressor(n_estimators=100, random_state=42)
modelo_reg.fit(X_train_reg, y_reg_train)

# Predecir
y_reg_pred = modelo_reg.predict(X_test_reg)

# Evaluar
mae = mean_absolute_error(y_reg_test, y_reg_pred)
r2 = r2_score(y_reg_test, y_reg_pred)
print(f"✅ Error Absoluto Medio (MAE): {mae:.2f} minutos")
print(f"✅ Coeficiente de Determinación (R²): {r2:.4f}")

# 6. Visualizar resultados
print("\n" + "=" * 60)
print("VISUALIZACIÓN DE RESULTADOS")
print("=" * 60)

# Crear carpeta para resultados si no existe
os.makedirs('results', exist_ok=True)

# Gráfica 1: Importancia de características (clasificación)
plt.figure(figsize=(10, 6))
importancias = modelo_clas.feature_importances_
indices = np.argsort(importancias)[::-1]
plt.barh(range(X.shape[1]), importancias[indices])
plt.yticks(range(X.shape[1]), [caracteristicas[i] for i in indices])
plt.xlabel('Importancia')
plt.title('Importancia de Características - Clasificación')
plt.tight_layout()
plt.savefig('results/importancia_clasificacion.png', dpi=150)
print("📈 Gráfica de importancia de características guardada: results/importancia_clasificacion.png")

# Gráfica 2: Predicciones vs Real (regresión)
plt.figure(figsize=(10, 6))
plt.scatter(y_reg_test, y_reg_pred, alpha=0.5)
plt.plot([y_reg_test.min(), y_reg_test.max()], [y_reg_test.min(), y_reg_test.max()], 'r--', lw=2)
plt.xlabel('Tiempo Real (minutos)')
plt.ylabel('Tiempo Predicho (minutos)')
plt.title('Predicciones vs Real - Regresión')
plt.tight_layout()
plt.savefig('results/predicciones_regresion.png', dpi=150)
print("📈 Gráfica de predicciones guardada: results/predicciones_regresion.png")

# 7. Guardar modelos entrenados
print("\n" + "=" * 60)
print("GUARDANDO MODELOS ENTRENADOS")
print("=" * 60)

os.makedirs('models', exist_ok=True)

# Guardar modelo de clasificación
ruta_modelo_clas = 'models/modelo_clasificacion.pkl'
joblib.dump(modelo_clas, ruta_modelo_clas)
print(f"✅ Modelo de clasificación guardado: {ruta_modelo_clas}")

# Guardar modelo de regresión
ruta_modelo_reg = 'models/modelo_regresion.pkl'
joblib.dump(modelo_reg, ruta_modelo_reg)
print(f"✅ Modelo de regresión guardado: {ruta_modelo_reg}")

# 8. Ejemplo de predicción con nuevos datos
print("\n" + "=" * 60)
print("EJEMPLO DE PREDICCIÓN")
print("=" * 60)

# Crear un viaje de ejemplo
ejemplo = pd.DataFrame({
    'hora': [8],           # 8am (hora pico)
    'fin_semana': [0],     # No es fin de semana
    'hora_pico': [1],      # Es hora pico
    'lluvia': [1],         # Está lloviendo
    'tiempo_estimado': [30]  # Tiempo estimado sin factores
})

# Hacer predicciones
retraso_pred = modelo_clas.predict(ejemplo)[0]
tiempo_pred = modelo_reg.predict(ejemplo)[0]

print(f"Viaje de ejemplo:")
print(f"  - Hora: {ejemplo['hora'].values[0]}:00")
print(f"  - Fin de semana: {'Sí' if ejemplo['fin_semana'].values[0]==1 else 'No'}")
print(f"  - Hora pico: {'Sí' if ejemplo['hora_pico'].values[0]==1 else 'No'}")
print(f"  - Lluvia: {'Sí' if ejemplo['lluvia'].values[0]==1 else 'No'}")
print(f"  - Tiempo estimado base: {ejemplo['tiempo_estimado'].values[0]} min")
print(f"\nPredicciones del modelo:")
print(f"  - ¿Habrá retraso? {'Sí' if retraso_pred==1 else 'No'}")
print(f"  - Tiempo real predicho: {tiempo_pred:.1f} minutos")

print("\n" + "=" * 60)
print("🎉 ENTRENAMIENTO COMPLETADO EXITOSAMENTE")
print("=" * 60)
print("\n📁 Archivos generados:")
print("   1. models/modelo_clasificacion.pkl")
print("   2. models/modelo_regresion.pkl")
print("   3. results/importancia_clasificacion.png")
print("   4. results/predicciones_regresion.png")