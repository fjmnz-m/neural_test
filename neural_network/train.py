"""
Funciones para entrenar la red neuronal.
"""

import numpy as np
from utils import sigmoid_derivative


def train(model, x, y, learning_rate=0.1, epochs=1000, verbose=True):
    """
    Entrena el modelo usando gradient descent.
    
    Args:
        model: Instancia de SimpleNeuralNetwork
        x: Datos de entrada normalizados
        y: Etiquetas
        learning_rate: Tasa de aprendizaje (default: 0.1)
        epochs: Número de iteraciones (default: 1000)
        verbose: Si True, imprime progreso
        
    Returns:
        list: Historia de losses
    """
    n_samples = len(y)
    loss_history = []
    
    if verbose:
        print("\n" + "="*50)
        print("ENTRENANDO...")
        print("="*50)
        print(f"Learning rate: {learning_rate}")
        print(f"Epochs: {epochs}")
        print("-"*50)
    
    for epoch in range(epochs):
        # 1. Forward pass
        predictions = model.predict(x)
        
        # 2. Calcular error
        error = y - predictions
        
        # 3. Backpropagation - calcular gradientes
        d_predictions = error * sigmoid_derivative(predictions)
        d_w = np.dot(x.T, d_predictions) / n_samples
        d_b = np.sum(d_predictions) / n_samples
        
        # 4. Gradient descent - actualizar parámetros
        model.w += learning_rate * d_w
        model.b += learning_rate * d_b
        
        # Calcular y guardar loss
        loss = model.calculate_loss(y, predictions)
        loss_history.append(loss)
        
        # Mostrar progreso
        if verbose and (epoch + 1) % 100 == 0:
            acc = model.accuracy(y, predictions)
            print(f"Epoch {epoch+1}/{epochs} - "
                  f"Loss: {loss:.4f} - Accuracy: {acc:.2f}%")
    
    if verbose:
        print("="*50)
        print("ENTRENAMIENTO COMPLETADO")
        print("="*50)
    
    return loss_history


def train_with_validation(model, x_train, y_train, x_val, y_val, 
                          learning_rate=0.1, epochs=1000):
    """
    Entrena con conjunto de validación.
    
    Args:
        model: Instancia de SimpleNeuralNetwork
        x_train, y_train: Datos de entrenamiento
        x_val, y_val: Datos de validación
        learning_rate: Tasa de aprendizaje
        epochs: Número de iteraciones
        
    Returns:
        dict: Historia con losses de train y validación
    """
    train_losses = []
    val_losses = []
    
    print("\n" + "="*50)
    print("ENTRENANDO CON VALIDACIÓN")
    print("="*50)
    
    for epoch in range(epochs):
        # Entrenar una época
        _ = train(model, x_train, y_train, learning_rate, 1, verbose=False)
        
        # Evaluar
        train_pred = model.predict(x_train)
        val_pred = model.predict(x_val)
        
        train_loss = model.calculate_loss(y_train, train_pred)
        val_loss = model.calculate_loss(y_val, val_pred)
        
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        
        if (epoch + 1) % 100 == 0:
            print(f"Epoch {epoch+1}/{epochs} - "
                  f"Train Loss: {train_loss:.4f} - Val Loss: {val_loss:.4f}")
    
    return {
        'train_losses': train_losses,
        'val_losses': val_losses
    }
