import pandas as pd
import numpy as np
import json
import os

print("=" * 60)
print("GENERADOR DE DATOS - TRANSMILENIO")
print("=" * 60)

# Cargar la red de estaciones
with open('data/raw/transmilenio_network.json', 'r', encoding='utf-8') as f:
    red = json.load(f)

estaciones = red['nodes']
print(f"Estaciones cargadas: {len(estaciones)}")

# Crear datos de ejemplo
datos = []

for i in range(1000):  # Vamos a crear 1000 viajes
    origen = np.random.choice(estaciones)
    destino = np.random.choice([e for e in estaciones if e != origen])
    
    hora = np.random.randint(5, 23)  # Entre 5am y 10pm
    dia = np.random.choice(['Lunes', 'Martes', 'Miércoles', 'Jueves', 'Viernes', 'Sábado', 'Domingo'])
    
    # Calcular tiempo estimado (en minutos)
    tiempo_base = np.random.uniform(15, 60)
    
    # Factores que afectan el tiempo
    if hora in [7, 8, 9, 17, 18, 19]:  # Horas pico
        factor_hora = 1.5
    else:
        factor_hora = 1.0
        
    if dia in ['Sábado', 'Domingo']:
        factor_dia = 0.8  # Menos tráfico los fines de semana
    else:
        factor_dia = 1.0
        
    # Simular lluvia (20% de probabilidad)
    lluvia = np.random.random() < 0.2
    factor_lluvia = 1.3 if lluvia else 1.0
    
    # Tiempo final con factores
    tiempo_final = tiempo_base * factor_hora * factor_dia * factor_lluvia
    tiempo_final += np.random.normal(0, 3)  # Variabilidad aleatoria
    
    # Determinar si hay retraso significativo (> 25% del tiempo base)
    retraso = 1 if tiempo_final > tiempo_base * 1.25 else 0
    
    # Guardar el viaje
    viaje = {
        'id_viaje': i,
        'origen': origen,
        'destino': destino,
        'hora': hora,
        'dia': dia,
        'fin_semana': 1 if dia in ['Sábado', 'Domingo'] else 0,
        'hora_pico': 1 if hora in [7, 8, 9, 17, 18, 19] else 0,
        'lluvia': 1 if lluvia else 0,
        'tiempo_estimado': round(tiempo_base, 2),
        'tiempo_real': round(tiempo_final, 2),
        'retraso': retraso,
        'minutos_retraso': round(max(0, tiempo_final - tiempo_base), 2)
    }
    
    datos.append(viaje)

# Convertir a DataFrame
df = pd.DataFrame(datos)

# Crear carpeta si no existe
os.makedirs('data/processed', exist_ok=True)

# Guardar como CSV
archivo_salida = 'data/processed/viajes_transmilenio.csv'
df.to_csv(archivo_salida, index=False, encoding='utf-8')

print(f"\n✅ Datos generados exitosamente!")
print(f"📊 Total de viajes: {len(df)}")
print(f"💾 Archivo guardado: {archivo_salida}")
print(f"📈 Tamaño: {os.path.getsize(archivo_salida) / 1024:.1f} KB")

print("\n🔍 Muestra de los datos:")
print(df.head())

print(f"\n📊 Estadísticas:")
print(f"- Viajes con retraso: {df['retraso'].sum()} ({df['retraso'].mean()*100:.1f}%)")
print(f"- Tiempo promedio: {df['tiempo_real'].mean():.1f} minutos")
print(f"- Tiempo máximo: {df['tiempo_real'].max():.1f} minutos")

print("\n🎯 Variables para modelos de IA:")
print("1. 'retraso' - Clasificación binaria (¿habrá retraso?)")
print("2. 'tiempo_real' - Regresión (¿cuánto tiempo tomará?)")
print("3. 'minutos_retraso' - Regresión (¿cuántos minutos de retraso?)")