"""
Módulo para manejo de datos de entrenamiento.
Define datasets y funciones de carga.
"""

import numpy as np
from utils import normalize


def get_diabetes_data():
    """
    Retorna el dataset de diabetes.
    
    Features: [Edad, BMI, Glucosa]
    Target: 1 = diabetes, 0 = no diabetes
    
    Returns:
        tuple: (x, y) datos normalizados y etiquetas
    """
    # Edad, BMI, Glucosa
    x = np.array([
        [25, 22.4, 85],
        [30, 30.1, 95],
        [45, 28.9, 90],
        [50, 33.5, 120],
        [23, 23.0, 75],
        [35, 32.0, 105],
        [40, 25.3, 80],
        [60, 35.5, 110],
        [22, 24.5, 88],
        [55, 30.0, 98],
    ])
    
    # Estado de salud
    y = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
    
    # Normalizar datos
    x_norm = normalize(x)
    
    return x_norm, y


def print_dataset_info(x, y):
    """
    Imprime información sobre el dataset.
    
    Args:
        x: Features
        y: Labels
    """
    print("="*50)
    print("INFORMACIÓN DEL DATASET")
    print("="*50)
    print(f"Número de muestras: {len(y)}")
    print(f"Features por muestra: {x.shape[1]}")
    print(f"Distribución de clases:")
    print(f"  - Sin diabetes (0): {np.sum(y == 0)}")
    print(f"  - Con diabetes (1): {np.sum(y == 1)}")
    print("\nDatos de entrada (normalizados):")
    print(x)
    print("\nEtiquetas reales:")
    print(y)
