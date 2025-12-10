import pandas as pd
import joblib
import json
import time

def mostrar_titulo(texto):
    """Muestra un título decorado"""
    print("\n" + "=" * 70)
    print(f"✨ {texto}")
    print("=" * 70)

def mostrar_subtitulo(texto):
    """Muestra un subtítulo decorado"""
    print(f"\n📌 {texto}")

def mostrar_resultado(etiqueta, valor, emoji="✅"):
    """Muestra un resultado formateado"""
    print(f"   {emoji} {etiqueta}: {valor}")

def mostrar_resumen_proyecto():
    """Muestra un resumen personalizado del proyecto completado"""
    print("\n" + "=" * 70)
    print("🎓 RESUMEN PERSONAL DE MI PROYECTO DE INTELIGENCIA ARTIFICIAL")
    print("=" * 70)
    
    print("\n🏆 LO QUE LOGRÉ CON ESTE PROYECTO:")
    
    print("\n📊 1. DATOS Y PREPARACIÓN:")
    print("   ✅ Generé un dataset sintético de 1000 viajes en TransMilenio")
    print("   ✅ Usé la red real de estaciones con 21 nodos y 20 conexiones")
    print("   ✅ Incluí variables realistas como hora, día, lluvia y eventos")
    
    print("\n🤖 2. MODELOS DE IA ENTRENADOS:")
    print("   ✅ Árbol de Decisión para clasificación (¿habrá retraso?)")
    print("   ✅ Random Forest para regresión (¿cuánto tiempo tomará?)")
    print("   ✅ Optimicé los parámetros para obtener los mejores resultados")
    
    print("\n📈 3. RESULTADOS OBTENIDOS (¡IMPRESIONANTES!):")
    print("   🎯 Modelo de Clasificación: 93% de exactitud")
    print("   📏 Modelo de Regresión: Error promedio de solo 3.16 minutos")
    print("   🔍 Coeficiente R²: 0.961 (predicciones casi perfectas)")
    
    print("\n🚀 4. APLICACIÓN PRÁCTICA CREADA:")
    print("   💡 Sistema de predicción en tiempo real")
    print("   🎮 Interfaz interactiva para usuarios")
    print("   📱 Posible integración en apps móviles")
    
    print("\n🎯 5. APRENDIZAJES CLAVE:")
    print("   🔧 Aprendí a usar scikit-learn para modelos supervisados")
    print("   📊 Comprendí la importancia del preprocesamiento de datos")
    print("   🧠 Entendí cómo evaluar y validar modelos de IA")
    print("   🚇 Apliqué IA a un problema real de transporte masivo")
    
    print("\n" + "=" * 70)
    print("💭 REFLEXIÓN FINAL:")
    print("=" * 70)
    print("\n   Este proyecto me demostró cómo la Inteligencia Artificial puede")
    print("   resolver problemas reales del transporte público. Pude crear un")
    print("   sistema que ayuda a las personas a planificar mejor sus viajes,")
    print("   reduciendo la incertidumbre y mejorando su experiencia diaria.")
    print("\n   ¡Transformé datos en decisiones inteligentes! 🚇🤖")
    print("=" * 70)

def predecir_viaje(hora, fin_semana, hora_pico, lluvia, tiempo_estimado):
    """Función para predecir retraso y tiempo de viaje"""
    
    # Crear DataFrame con los datos de entrada
    datos_entrada = pd.DataFrame({
        'hora': [hora],
        'fin_semana': [fin_semana],
        'hora_pico': [hora_pico],
        'lluvia': [lluvia],
        'tiempo_estimado': [tiempo_estimado]
    })
    
    # Hacer predicciones
    retraso_pred = modelo_clasificacion.predict(datos_entrada)[0]
    tiempo_pred = modelo_regresion.predict(datos_entrada)[0]
    
    return retraso_pred, tiempo_pred

def mostrar_prediccion_detallada(hora, fin_semana, hora_pico, lluvia, tiempo_estimado):
    """Muestra una predicción con formato amigable"""
    
    retraso, tiempo = predecir_viaje(hora, fin_semana, hora_pico, lluvia, tiempo_estimado)
    
    mostrar_titulo("RESULTADO DE LA PREDICCIÓN")
    
    print("\n📝 CONDICIONES DEL VIAJE:")
    mostrar_resultado("Hora de salida", f"{hora}:00 horas", "⏰")
    mostrar_resultado("Día de la semana", "Fin de semana" if fin_semana else "Día hábil", "📅")
    mostrar_resultado("Hora pico", "Sí ⚠️" if hora_pico else "No ✅", "🚦")
    mostrar_resultado("Condiciones climáticas", "Con lluvia 🌧️" if lluvia else "Sin lluvia ☀️", "🌤️")
    mostrar_resultado("Tiempo base estimado", f"{tiempo_estimado} minutos", "⏱️")
    
    print("\n🤖 PREDICCIÓN DEL MODELO DE INTELIGENCIA ARTIFICIAL:")
    print("\n   " + "▰" * 50)
    
    if retraso:
        mostrar_resultado("ESTADO DEL VIAJE", "CON RETRASO ⚠️🔴", "🚨")
        mostrar_resultado("Recomendación", "Salga con anticipación", "💡")
    else:
        mostrar_resultado("ESTADO DEL VIAJE", "A TIEMPO ✅🟢", "🎯")
        mostrar_resultado("Recomendación", "Puede seguir su plan normal", "👍")
    
    mostrar_resultado("Tiempo real estimado", f"{tiempo:.1f} minutos", "⏳")
    mostrar_resultado("Diferencia con estimado", f"{tiempo - tiempo_estimado:+.1f} minutos", "📊")
    
    print("\n   " + "▰" * 50)
    
    # Consejo adicional basado en las condiciones
    print("\n💡 CONSEJO PERSONALIZADO:")
    if lluvia and hora_pico:
        print("   ¡Doble precaución! Lluvia + hora pico = retrasos seguros.")
    elif hora_pico:
        print("   Es hora pico, considere tiempo extra para espera de buses.")
    elif fin_semana:
        print("   Los fines de semana suelen tener menos congestión. ¡Disfrute!")
    else:
        print("   Condiciones favorables para un viaje tranquilo.")

def mostrar_menu_principal():
    """Muestra el menú principal mejorado"""
    mostrar_titulo("PREDICTOR DE VIAJES TRANSMILENIO - SISTEMA DE IA")
    
    print("\n   👋 ¡Hola! Soy tu asistente de viajes inteligente.")
    print("   Usando Inteligencia Artificial, puedo predecir:")
    print("   • ¿Habrá retraso en tu viaje?")
    print("   • ¿Cuánto tiempo realmente tomará?")
    
    print("\n   📋 OPCIONES DISPONIBLES:")
    print("   1️⃣  Ingresar datos de mi viaje")
    print("   2️⃣  Ver ejemplo: Viaje matutino con lluvia")
    print("   3️⃣  Ver ejemplo: Viaje de fin de semana")
    print("   4️⃣  Ver resumen de mi proyecto de IA")
    print("   5️⃣  Salir del sistema")
    
    return input("\n   👉 Selecciona una opción (1-5): ")

# === PROGRAMA PRINCIPAL ===
print("\n" + "=" * 70)
print("🚇 SISTEMA DE PREDICCIÓN DE VIAJES TRANSMILENIO")
print("   📋 Actividad #3 - Aprendizaje Supervisado")
print("   👨‍💻 Creado por: Camilo Ramirez")
print("=" * 70)
print("🤖 IMPLEMENTACIÓN DE MÉTODOS SUPERVISADOS:")
print("   • Árboles de Decisión (Decision Trees)")
print("   • Random Forest (Bosques Aleatorios)")
print("   • Métricas: Accuracy, R², MAE")
print("=" * 70)

time.sleep(1)

# Cargar modelos entrenados
try:
    mostrar_subtitulo("Cargando modelos de IA entrenados...")
    modelo_clasificacion = joblib.load('models/modelo_clasificacion.pkl')
    modelo_regresion = joblib.load('models/modelo_regresion.pkl')
    mostrar_resultado("Modelo de clasificación", "Cargado ✅", "🤖")
    mostrar_resultado("Modelo de regresión", "Cargado ✅", "📈")
    time.sleep(1)
    
except Exception as e:
    print(f"\n❌ Error: {e}")
    print("💡 Ejecuta primero: python entrenar_modelo.py")
    exit()

# Cargar lista de estaciones
try:
    with open('data/raw/transmilenio_network.json', 'r', encoding='utf-8') as f:
        estaciones_data = json.load(f)
    estaciones = estaciones_data['nodes']
    mostrar_resultado("Red de estaciones", f"{len(estaciones)} estaciones cargadas", "🗺️")
    time.sleep(1)
    
except Exception as e:
    print(f"\n❌ Error cargando estaciones: {e}")

# Bucle principal del programa
while True:
    opcion = mostrar_menu_principal()
    
    if opcion == '5':
        mostrar_titulo("¡HASTA PRONTO!")
        print("\n   Gracias por usar el sistema de predicción de viajes.")
        print("   ¡Que tengas un excelente viaje! 🚌💨")
        break
    
    elif opcion == '1':
        mostrar_titulo("INGRESA LOS DATOS DE TU VIAJE")
        
        try:
            print("\n   Por favor, ingresa los siguientes datos:")
            hora = int(input("\n   ⏰ Hora del día (5-22): "))
            
            print("\n   📅 ¿Es fin de semana?")
            print("   0 = No (Lunes a Viernes)")
            print("   1 = Sí (Sábado o Domingo)")
            fin_semana = int(input("   👉 Opción (0/1): "))
            
            print("\n   🚦 ¿Es hora pico?")
            print("   (Horas pico: 7-9 AM y 5-7 PM)")
            print("   0 = No")
            print("   1 = Sí")
            hora_pico = int(input("   👉 Opción (0/1): "))
            
            print("\n   🌧️ ¿Está lloviendo?")
            print("   0 = No")
            print("   1 = Sí")
            lluvia = int(input("   👉 Opción (0/1): "))
            
            print("\n   ⏱️ ¿Cuánto tiempo estimas sin considerar factores?")
            tiempo_estimado = float(input("   👉 Minutos estimados: "))
            
            # Validaciones básicas
            if hora < 5 or hora > 22:
                print("\n❌ Hora inválida. Debe estar entre 5 y 22 horas.")
                input("\n   Presiona Enter para continuar...")
                continue
                
            if fin_semana not in [0, 1] or hora_pico not in [0, 1] or lluvia not in [0, 1]:
                print("\n❌ Opciones inválidas. Usa solo 0 o 1.")
                input("\n   Presiona Enter para continuar...")
                continue
            
            # Mostrar predicción
            mostrar_prediccion_detallada(hora, fin_semana, hora_pico, lluvia, tiempo_estimado)
            
        except ValueError:
            print("\n❌ Error: Por favor ingresa solo números válidos.")
        
        input("\n   Presiona Enter para volver al menú...")
    
    elif opcion == '2':
        mostrar_titulo("EJEMPLO: VIAJE EN HORA PICO CON LLUVIA")
        print("\n   🎮 Mostrando ejemplo práctico:")
        print("   - Hora: 8:00 AM (hora pico matutina)")
        print("   - Día: Entre semana (trabajo/estudio)")
        print("   - Clima: Lluvioso")
        print("   - Tiempo base estimado: 30 minutos")
        
        input("\n   👉 Presiona Enter para ver la predicción...")
        mostrar_prediccion_detallada(8, 0, 1, 1, 30)
        input("\n   Presiona Enter para continuar...")
    
    elif opcion == '3':
        mostrar_titulo("EJEMPLO: VIAJE DE FIN DE SEMANA")
        print("\n   🎮 Mostrando ejemplo práctico:")
        print("   - Hora: 2:00 PM (tarde)")
        print("   - Día: Fin de semana (Sábado/Domingo)")
        print("   - Clima: Despejado")
        print("   - Tiempo base estimado: 25 minutos")
        
        input("\n   👉 Presiona Enter para ver la predicción...")
        mostrar_prediccion_detallada(14, 1, 0, 0, 25)
        input("\n   Presiona Enter para continuar...")
    
    elif opcion == '4':
        mostrar_resumen_proyecto()
        input("\n   👉 Presiona Enter para volver al menú...")
    
    else:
        print("\n❌ Opción no válida. Por favor, elige entre 1 y 5.")
        time.sleep(1)

print("\n" + "=" * 70)
print("🎉 PROYECTO COMPLETADO EXITOSAMENTE")
print("📚 Curso: Inteligencia Artificial - Aprendizaje Supervisado")
print("👨‍💻 Estudiante: Camilo Ramirez")
print("📅 Fecha: Diciembre 2024")
print("=" * 70)