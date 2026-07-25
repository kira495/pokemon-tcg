# Extracted from an-lisis-estrat-gico-y-simulaci-n-de-montecarlo.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 1]
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

# 1. Definimos las rutas reales de tus archivos en Kaggle
ruta_jp = '/kaggle/input/datasets/asrama/anlisis-estratgico-pokmon-tcg/JP_Card_Data.csv'
ruta_en = '/kaggle/input/datasets/asrama/anlisis-estratgico-pokmon-tcg/EN_Card_Data-selected-columns.csv'

# 2. Cargamos los datos de manera segura
try:
    df_jp = pd.read_csv(ruta_jp)
    df_en = pd.read_csv(ruta_en)
    
    print("¡Éxito! Todos los datos se han cargado correctamente.")
    
    # 3. Mostramos una vista previa de la tabla en inglés
    print("\nVista previa de tus datos seleccionados (EN_Card_Data):")
    display(df_en.head())
    
except Exception as e:
    print(f"Ha ocurrido un error al cargar: {e}")

# %% [notebook cell 2]
# 1. Mapeo oficial para limpiar los tipos de energía
TYPE_MAP = {
    "{G}": "Grass",
    "{R}": "Fire",
    "{W}": "Water",
    "{L}": "Lightning",
    "{P}": "Psychic",
    "{F}": "Fighting",
    "{D}": "Darkness",
    "{M}": "Metal",
    "{C}": "Colorless",
    "{Y}": "Fairy",
    "🐉": "Dragon"
}

# 2. Eliminación de duplicados usando tu variable real
cartas_unicas = df_en.drop_duplicates(subset=["Card ID"]).copy()

# %% [notebook cell 3]
# Contamos cuántas cartas hay de cada categoría principal
tipo_counts = df_en['Stage (Pokémon)/Type (Energy and Trainer)'].value_counts()

print("--- Distribución de tipos de cartas en tu dataset ---")
print(tipo_counts)

# Vamos a hacer un gráfico rápido para que se vea de forma visual y profesional
import seaborn as sns

plt.figure(figsize=(10, 5))
# Versión corregida para evitar la advertencia roja
sns.barplot(
    x=tipo_counts.values, 
    y=tipo_counts.index, 
    hue=tipo_counts.index, 
    legend=False, 
    palette='viridis'
)

plt.title('Distribución de Cartas por Categoría')
plt.xlabel('Cantidad de Cartas')
plt.ylabel('Tipo de Carta')
plt.show()

# %% [notebook cell 4]
import random

# 1. Definimos la composición de un mazo estándar de prueba (60 cartas en total)
# Vamos a simular un mazo usando las categorías que acabamos de graficar arriba
num_basicos = 12       # Número de Pokémon Básicos en el mazo
num_otros = 48         # El resto del mazo (Energías, Entrenadores, Evoluciones)

mazo = ['Basico'] * num_basicos + ['Otros'] * num_otros

# 2. Configuración de la simulación de Monte Carlo
num_simulaciones = 10000
manos_buenas = 0

print(f"Iniciando simulación de Monte Carlo con {num_simulaciones} partidas...")

# 3. El bucle que simula las jugadas miles de veces
for _ in range(num_simulaciones):
    # Barajamos el mazo de forma aleatoria
    random.shuffle(mazo)
    
    # Robamos las primeras 7 cartas de la mano inicial
    mano_inicial = mazo[:7]
    
    # Comprobamos si nos ha tocado al menos un Pokémon Básico
    if 'Basico' in mano_inicial:
        manos_buenas += 1

# 4. Calculamos el porcentaje de éxito
probabilidad_exito = (manos_buenas / num_simulaciones) * 100

print("\n--- 📊 RESULTADOS DE LA SIMULACIÓN ---")
print(f"De {num_simulaciones} manos iniciales simuladas:")
print(f"  ✔️ Manos con Pokémon Básico: {manos_buenas}")
print(f"  ❌ Manos injugables (Mulligan): {num_simulaciones - manos_buenas}")
print(f"🔥 Probabilidad de consistencia del mazo: {probabilidad_exito:.2f}%")

# %% [notebook cell 5]
import matplotlib.pyplot as plt
import seaborn as sns
import random

# Variables para guardar los resultados
lista_num_basicos = list(range(1, 31)) # Probamos desde 1 hasta 30 básicos
porcentajes_exito = []
num_simulaciones = 5000 # 5k por cada opción para que vaya rápido

print("Calculando curvas de probabilidad para 30 configuraciones de mazo...")

for de_prueba in lista_num_basicos:
    num_basicos = de_prueba
    num_otros = 60 - num_basicos
    mazo = ['Basico'] * num_basicos + ['Otros'] * num_otros
    
    manos_buenas = 0
    for _ in range(num_simulaciones):
        random.shuffle(mazo)
        if 'Basico' in mazo[:7]:
            manos_buenas += 1
            
    prob = (manos_buenas / num_simulaciones) * 100
    porcentajes_exito.append(prob)

# Dibuja la curva matemática de consistencia
plt.figure(figsize=(10, 6))
plt.plot(lista_num_basicos, porcentajes_exito, marker='o', color='#2ca02c', linewidth=2)
plt.title('Análisis de Monte Carlo: ¿Cuántos Pokémon Básicos necesitas?')
plt.xlabel('Número de Pokémon Básicos en el Mazo (Total 60 cartas)')
plt.ylabel('Probabilidad de Mano Inicial Válida (%)')
plt.grid(True, linestyle='--', alpha=0.6)
plt.axhline(y=80, color='r', linestyle=':', label='Límite Recomendado Competitivo (80%)')
plt.legend()
plt.show()

# Te chiva la combinación óptima en texto
for b, p in zip(lista_num_basicos, porcentajes_exito):
    if p >= 80:
        print(f"💡 Para asegurar más del 80% de éxito necesitas al menos: {b} Pokémon Básicos ({p:.2f}%)")
        break

# %% [notebook cell 6]
# 1. Mapeo Estratégico de Roles por Nombre de Carta
# Clasificamos la función real de cada carta en la partida
ROLE_MAPPING = {
    "Riolu": "Primary Attacker",
    "Mega Lucario ex": "Primary Attacker",
    "Makuhita": "Secondary Attacker",
    "Hariyama": "Secondary Attacker",
    "Lunatone": "Energy Accelerator",
    "Solrock": "Support",
    "Switch": "Mobility",
    "Boss's Orders": "Board Control",
    "Hero's Cape": "Durability",
    "Premium Power Pro": "Draw Support",
    "Carmine": "Draw Support",
    "Lillie's Determination": "Draw Support",
    "Poké Pad": "Support Recovery",
    "Poké Ball": "Search",
    "Nest Ball": "Search",
    "Ultra Ball": "Search",
    "Dusk Ball": "Search",
    "Gravity Mountain": "Stadium",
    "Basic Fighting Energy": "Energy"
}

def assign_role(card_name):
    """Asigna un rol a la carta buscando coincidencias en el mapa."""
    for keyword, role in ROLE_MAPPING.items():
        if keyword.lower() in str(card_name).lower():
            return role
    return "Other / Tech"

# 2. Generador Automático de Filosofía del Mazo
def build_deck_philosophy(cartas_df):
    """Redacta la estrategia global basada en la distribución de roles."""
    print("=== FILOSOFÍA Y ARQUITECTURA DEL MAZO OPTIMIZADO ===\n")
    print("El mazo está diseñado bajo una estrategia heurística que prioriza el intercambio")
    print("eficiente de premios, el desarrollo estable del banquillo y el daño constante.\n")
    
    # Asignamos roles al DataFrame de cartas únicas
    cartas_df['Role'] = cartas_df['Card Name'].apply(assign_role)
    
    # Agrupamos por rol y mostramos qué cartas cumplen cada función
    roles_grouped = cartas_df.groupby('Role')['Card Name'].unique()
    
    for role, cards in roles_grouped.items():
        lista_cartas = ", ".join(cards[:3])  # Mostramos las 3 principales
        print(f"• {role:20s}: {lista_cartas}")
        
    print("\nObjetivo principal: Establecer atacantes de forma rápida y maximizar la")
    print("consistencia inicial obtenida mediante la simulación de Monte Carlo.")

# Ejecutamos el resumen sobre tu base de cartas
build_deck_philosophy(cartas_unicas)
