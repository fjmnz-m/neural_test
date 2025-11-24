"""
Tests para las funciones de utilidad.
"""

import numpy as np
import pytest
from neural_network.utils import sigmoid, sigmoid_derivative, normalize, init_weights, init_bias


class TestSigmoid:
    """Tests para la función sigmoid."""
    
    def test_sigmoid_zero(self):
        """Sigmoid de 0 debe ser 0.5"""
        assert sigmoid(0) == 0.5
    
    def test_sigmoid_positive_large(self):
        """Sigmoid de número grande positivo debe estar cerca de 1"""
        result = sigmoid(10)
        assert result > 0.99
        assert result < 1.0
    
    def test_sigmoid_negative_large(self):
        """Sigmoid de número grande negativo debe estar cerca de 0"""
        result = sigmoid(-10)
        assert result < 0.01
        assert result > 0.0
    
    def test_sigmoid_array(self):
        """Sigmoid debe funcionar con arrays"""
        input_array = np.array([0, 1, -1])
        result = sigmoid(input_array)
        
        assert len(result) == 3
        assert result[0] == 0.5
        assert result[1] > 0.5
        assert result[2] < 0.5


class TestSigmoidDerivative:
    """Tests para la derivada de sigmoid."""
    
    def test_derivative_at_half(self):
        """La derivada en 0.5 debe ser 0.25"""
        result = sigmoid_derivative(0.5)
        assert np.isclose(result, 0.25)
    
    def test_derivative_at_extremes(self):
        """La derivada en 0 o 1 debe ser 0"""
        assert sigmoid_derivative(0.0) == 0.0
        assert sigmoid_derivative(1.0) == 0.0
    
    def test_derivative_array(self):
        """Derivada debe funcionar con arrays"""
        sigmoid_outputs = np.array([0.5, 0.7, 0.3])
        result = sigmoid_derivative(sigmoid_outputs)
        
        assert len(result) == 3
        assert all(result >= 0)  # Derivada siempre positiva


class TestNormalize:
    """Tests para normalización de datos."""
    
    def test_normalize_simple(self):
        """Test con array simple"""
        data = np.array([[0, 10], [5, 20], [10, 30]])
        result = normalize(data)
        
        # Los valores deben estar entre 0 y 1
        assert result.min() == 0.0
        assert result.max() == 1.0
    
    def test_normalize_single_column(self):
        """Test con una sola columna"""
        data = np.array([[1], [2], [3], [4], [5]])
        result = normalize(data)
        
        assert result[0, 0] == 0.0  # Mínimo
        assert result[4, 0] == 1.0  # Máximo
        assert result[2, 0] == 0.5  # Medio
    
    def test_normalize_preserves_shape(self):
        """La normalización no debe cambiar el shape"""
        data = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
        result = normalize(data)
        
        assert result.shape == data.shape


class TestInitialization:
    """Tests para inicialización de pesos y bias."""
    
    def test_init_weights_size(self):
        """Los pesos deben tener el tamaño correcto"""
        weights = init_weights(5, seed=42)
        assert len(weights) == 5
    
    def test_init_weights_small_values(self):
        """Los pesos deben ser pequeños"""
        weights = init_weights(100, seed=42)
        # La mayoría de valores deben estar entre -0.3 y 0.3
        assert np.abs(weights).mean() < 0.2
    
    def test_init_weights_reproducible(self):
        """Con misma semilla, debe dar mismos resultados"""
        w1 = init_weights(10, seed=42)
        w2 = init_weights(10, seed=42)
        
        assert np.allclose(w1, w2)
    
    def test_init_bias_is_scalar(self):
        """El bias debe ser un escalar"""
        bias = init_bias(seed=42)
        assert isinstance(bias, (int, float, np.number))
    
    def test_init_bias_small(self):
        """El bias debe ser pequeño"""
        bias = init_bias(seed=42)
        assert abs(bias) < 0.5


# Tests de integración
class TestUtilsIntegration:
    """Tests que combinan múltiples funciones."""
    
    def test_sigmoid_derivative_matches_actual(self):
        """La derivada calculada debe coincidir con la real"""
        x = 2.0
        sig_x = sigmoid(x)
        
        # Derivada calculada
        derivative = sigmoid_derivative(sig_x)
        
        # Derivada aproximada numéricamente
        epsilon = 1e-7
        numerical_derivative = (sigmoid(x + epsilon) - sigmoid(x - epsilon)) / (2 * epsilon)
        
        assert np.isclose(derivative, numerical_derivative, rtol=1e-5)
    
    def test_normalize_then_denormalize(self):
        """Normalizar y desnormalizar debe dar el original"""
        original = np.array([[10, 20], [30, 40], [50, 60]])
        
        # Normalizar
        normalized = normalize(original)
        
        # Desnormalizar (operación inversa)
        min_vals = original.min(axis=0)
        max_vals = original.max(axis=0)
        denormalized = normalized * (max_vals - min_vals) + min_vals
        
        assert np.allclose(original, denormalized)


if __name__ == "__main__":
    # Ejecutar tests
    pytest.main([__file__, "-v"])
