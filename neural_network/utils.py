"""
Utilidades matemáticas para la red neuronal.
Incluye funciones de activación y normalización.
"""

import numpy as np


def sigmoid(z):
    """
    Función de activación sigmoid.
    
    Args:
        z: Valor o array de entrada
        
    Returns:
        Valor sigmoid entre 0 y 1
    """
    return 1 / (1 + np.exp(-z))


def sigmoid_derivative(sigmoid_output):
    """
    Derivada de sigmoid (para backpropagation).
    
    Args:
        sigmoid_output: Salida de la función sigmoid
        
    Returns:
        Derivada calculada
    """
    return sigmoid_output * (1 - sigmoid_output)


def normalize(x):
    """
    Normalización min-max de datos.
    Escala valores al rango [0, 1].
    
    Args:
        x: Array de datos a normalizar
        
    Returns:
        Array normalizado
    """
    return (x - x.min(axis=0)) / (x.max(axis=0) - x.min(axis=0))


def init_weights(size, seed=None):
    """
    Inicializa pesos aleatorios pequeños.
    
    Args:
        size: Número de pesos
        seed: Semilla para reproducibilidad (opcional)
        
    Returns:
        Array de pesos inicializados
    """
    if seed is not None:
        np.random.seed(seed)
    return np.random.randn(size) * 0.1


def init_bias(seed=None):
    """
    Inicializa bias cercano a 0.
    
    Args:
        seed: Semilla para reproducibilidad (opcional)
        
    Returns:
        Valor del bias
    """
    if seed is not None:
        np.random.seed(seed)
    return np.random.randn() * 0.1
