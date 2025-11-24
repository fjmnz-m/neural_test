"""
Tests para el modelo de red neuronal.
"""

import numpy as np
import pytest
from neural_network.model import SimpleNeuralNetwork


class TestModelInitialization:
    """Tests para la inicialización del modelo."""
    
    def test_model_creates_with_correct_weight_size(self):
        """El modelo debe crear pesos del tamaño correcto"""
        model = SimpleNeuralNetwork(input_size=3, seed=42)
        assert len(model.w) == 3
    
    def test_model_has_bias(self):
        """El modelo debe tener un bias"""
        model = SimpleNeuralNetwork(input_size=3, seed=42)
        assert hasattr(model, 'b')
        assert isinstance(model.b, (int, float, np.number))
    
    def test_model_reproducible_with_seed(self):
        """Con misma semilla, debe inicializar igual"""
        model1 = SimpleNeuralNetwork(input_size=5, seed=42)
        model2 = SimpleNeuralNetwork(input_size=5, seed=42)
        
        assert np.allclose(model1.w, model2.w)
        assert model1.b == model2.b


class TestModelPrediction:
    """Tests para las predicciones del modelo."""
    
    def test_predict_returns_probabilities(self):
        """Las predicciones deben estar entre 0 y 1"""
        model = SimpleNeuralNetwork(input_size=3, seed=42)
        x = np.array([[0.5, 0.3, 0.8], [0.2, 0.6, 0.4]])
        
        predictions = model.predict(x)
        
        assert np.all(predictions >= 0)
        assert np.all(predictions <= 1)
    
    def test_predict_shape_matches_input(self):
        """El número de predicciones debe igualar el número de muestras"""
        model = SimpleNeuralNetwork(input_size=3, seed=42)
        x = np.array([[0.1, 0.2, 0.3], 
                      [0.4, 0.5, 0.6],
                      [0.7, 0.8, 0.9]])
        
        predictions = model.predict(x)
        assert len(predictions) == 3
    
    def test_predict_single_sample(self):
        """Debe funcionar con una sola muestra"""
        model = SimpleNeuralNetwork(input_size=2, seed=42)
        x = np.array([[0.5, 0.5]])
        
        prediction = model.predict(x)
        assert len(prediction) == 1
        assert 0 <= prediction[0] <= 1


class TestModelLoss:
    """Tests para el cálculo de loss."""
    
    def test_perfect_predictions_zero_loss(self):
        """Predicciones perfectas deben dar loss ≈ 0"""
        model = SimpleNeuralNetwork(input_size=2, seed=42)
        y_true = np.array([1, 0, 1])
        y_pred = np.array([1.0, 0.0, 1.0])
        
        loss = model.calculate_loss(y_true, y_pred)
        assert np.isclose(loss, 0.0)
    
    def test_worst_predictions_high_loss(self):
        """Predicciones opuestas deben dar loss alto"""
        model = SimpleNeuralNetwork(input_size=2, seed=42)
        y_true = np.array([1, 0, 1])
        y_pred = np.array([0.0, 1.0, 0.0])
        
        loss = model.calculate_loss(y_true, y_pred)
        assert loss == 1.0  # Error cuadrático medio = 1
    
    def test_loss_always_positive(self):
        """El loss siempre debe ser no negativo"""
        model = SimpleNeuralNetwork(input_size=2, seed=42)
        y_true = np.array([1, 0, 1, 0])
        y_pred = np.array([0.7, 0.3, 0.6, 0.4])
        
        loss = model.calculate_loss(y_true, y_pred)
        assert loss >= 0


class TestModelAccuracy:
    """Tests para el cálculo de precisión."""
    
    def test_perfect_accuracy(self):
        """Predicciones perfectas deben dar 100%"""
        model = SimpleNeuralNetwork(input_size=2, seed=42)
        y_true = np.array([1, 0, 1, 0])
        y_pred = np.array([0.9, 0.1, 0.8, 0.2])  # > 0.5 = 1, < 0.5 = 0
        
        acc = model.accuracy(y_true, y_pred)
        assert acc == 100.0
    
    def test_zero_accuracy(self):
        """Predicciones totalmente incorrectas deben dar 0%"""
        model = SimpleNeuralNetwork(input_size=2, seed=42)
        y_true = np.array([1, 0, 1, 0])
        y_pred = np.array([0.1, 0.9, 0.2, 0.8])
        
        acc = model.accuracy(y_true, y_pred)
        assert acc == 0.0
    
    def test_fifty_percent_accuracy(self):
        """50% correcto debe dar 50%"""
        model = SimpleNeuralNetwork(input_size=2, seed=42)
        y_true = np.array([1, 0, 1, 0])
        y_pred = np.array([0.9, 0.9, 0.1, 0.1])  # 2 correctas, 2 incorrectas
        
        acc = model.accuracy(y_true, y_pred)
        assert acc == 50.0
    
    def test_boundary_case_threshold(self):
        """Predicción exactamente 0.5 debe clasificarse como 1"""
        model = SimpleNeuralNetwork(input_size=2, seed=42)
        y_true = np.array([1])
        y_pred = np.array([0.5])
        
        acc = model.accuracy(y_true, y_pred)
        assert acc == 100.0


class TestModelParameters:
    """Tests para obtener parámetros del modelo."""
    
    def test_get_params_returns_dict(self):
        """get_params debe retornar un diccionario"""
        model = SimpleNeuralNetwork(input_size=3, seed=42)
        params = model.get_params()
        
        assert isinstance(params, dict)
        assert 'weights' in params
        assert 'bias' in params
    
    def test_get_params_values_match(self):
        """Los parámetros retornados deben coincidir con los del modelo"""
        model = SimpleNeuralNetwork(input_size=3, seed=42)
        params = model.get_params()
        
        assert np.allclose(params['weights'], model.w)
        assert params['bias'] == model.b


class TestModelIntegration:
    """Tests de integración del modelo completo."""
    
    def test_model_learns_simple_pattern(self):
        """El modelo debe poder aprender un patrón simple"""
        # Datos simples: si x > 0.5 entonces y = 1
        model = SimpleNeuralNetwork(input_size=1, seed=42)
        x = np.array([[0.1], [0.2], [0.7], [0.8], [0.9]])
        y = np.array([0, 0, 1, 1, 1])
        
        # Predecir antes de entrenar
        initial_loss = model.calculate_loss(y, model.predict(x))
        
        # Entrenar manualmente (mini simulación)
        for _ in range(100):
            pred = model.predict(x)
            error = y - pred
            d_pred = error * pred * (1 - pred)  # sigmoid derivative
            model.w += 0.5 * np.dot(x.T, d_pred) / len(y)
            model.b += 0.5 * np.sum(d_pred) / len(y)
        
        # Predecir después
        final_loss = model.calculate_loss(y, model.predict(x))
        
        # El loss debe haber disminuido
        assert final_loss < initial_loss
    
    def test_model_with_real_data_shape(self):
        """El modelo debe manejar datos del formato del proyecto"""
        model = SimpleNeuralNetwork(input_size=3, seed=42)
        
        # Simular datos de diabetes (3 features)
        x = np.random.rand(10, 3)  # 10 muestras, 3 features
        
        predictions = model.predict(x)
        
        assert predictions.shape == (10,)
        assert np.all((predictions >= 0) & (predictions <= 1))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
