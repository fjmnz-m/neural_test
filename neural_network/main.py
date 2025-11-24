"""
Punto de entrada principal del programa.
Ejecuta el flujo completo de entrenamiento.
"""

from data import get_diabetes_data, print_dataset_info
from model import SimpleNeuralNetwork
from train import train


def main():
    """
    Función principal que ejecuta todo el pipeline.
    """
    print("="*50)
    print("RED NEURONAL - PREDICCIÓN DE DIABETES")
    print("="*50)
    
    # 1. Cargar datos
    x, y = get_diabetes_data()
    print_dataset_info(x, y)
    
    # 2. Crear modelo
    model = SimpleNeuralNetwork(input_size=x.shape[1], seed=42)
    
    print("\n" + "="*50)
    print("PARÁMETROS INICIALES")
    print("="*50)
    params = model.get_params()
    print(f"Pesos iniciales: {params['weights']}")
    print(f"Bias inicial: {params['bias']}")
    
    # 3. Predicciones antes del entrenamiento
    model.print_predictions(x, y, "PREDICCIONES INICIALES (sin entrenar)")
    
    # 4. Entrenar
    loss_history = train(
        model=model,
        x=x,
        y=y,
        learning_rate=0.1,
        epochs=1000,
        verbose=True
    )
    
    # 5. Resultados finales
    print("\n" + "="*50)
    print("PARÁMETROS FINALES")
    print("="*50)
    params = model.get_params()
    print(f"Pesos finales: {params['weights']}")
    print(f"Bias final: {params['bias']}")
    
    # 6. Predicciones después del entrenamiento
    model.print_predictions(x, y, "PREDICCIONES FINALES (después de entrenar)")
    
    # 7. Estadísticas finales
    final_loss = loss_history[-1]
    print(f"\nLoss final: {final_loss:.4f}")
    print(f"Mejora: {(loss_history[0] - final_loss):.4f}")


if __name__ == "__main__":
    main()
