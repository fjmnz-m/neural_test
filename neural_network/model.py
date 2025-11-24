"""
Definición del modelo de red neuronal simple.
"""

import numpy as np
from utils import sigmoid, sigmoid_derivative, init_weights, init_bias


class SimpleNeuralNetwork:
    """
    Red neuronal simple con una capa (regresión logística).
    """
    
    def __init__(self, input_size, seed=42):
        """
        Inicializa el modelo.
        
        Args:
            input_size: Número de features de entrada
            seed: Semilla para reproducibilidad
        """
        self.w = init_weights(input_size, seed)
        self.b = init_bias(seed)
        self.input_size = input_size
        
    def predict(self, x):
        """
        Realiza predicción (forward pass).
        
        Args:
            x: Datos de entrada (n_samples, n_features)
            
        Returns:
            Predicciones entre 0 y 1
        """
        z = np.dot(x, self.w) + self.b
        return sigmoid(z)
    
    def calculate_loss(self, y_true, y_pred):
        """
        Calcula el error cuadrático medio.
        
        Args:
            y_true: Etiquetas reales
            y_pred: Predicciones del modelo
            
        Returns:
            Loss promedio
        """
        return np.mean(np.square(y_true - y_pred))
    
    def accuracy(self, y_true, y_pred):
        """
        Calcula la precisión del modelo.
        
        Args:
            y_true: Etiquetas reales
            y_pred: Predicciones (probabilidades)
            
        Returns:
            Precisión en porcentaje
        """
        y_pred_binary = (y_pred >= 0.5).astype(int)
        return np.mean(y_pred_binary == y_true) * 100
    
    def get_params(self):
        """
        Retorna los parámetros del modelo.
        
        Returns:
            dict: Diccionario con pesos y bias
        """
        return {
            'weights': self.w,
            'bias': self.b
        }
    
    def print_predictions(self, x, y_true, title="Predicciones"):
        """
        Imprime predicciones vs valores reales.
        
        Args:
            x: Datos de entrada
            y_true: Etiquetas reales
            title: Título a mostrar
        """
        predictions = self.predict(x)
        
        print(f"\n{title}:")
        print("-" * 50)
        for i in range(len(y_true)):
            print(f"Muestra {i+1}: Real={y_true[i]}, "
                  f"Predicción={predictions[i]:.4f}")
        
        acc = self.accuracy(y_true, predictions)
        print(f"\nPrecisión: {acc:.2f}%")
