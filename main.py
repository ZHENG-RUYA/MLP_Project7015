import torch
import matplotlib.pyplot as plt
from utils import create_dataloaders
from model import MLP, train_model
import numpy as np

def plot_results(train_losses, test_losses, train_accuracies, test_accuracies, model_name=""):
    # Plot loss curves
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='Training Loss')
    plt.plot(test_losses, label='Testing Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title(f'{model_name} - Training and Testing Loss')
    plt.legend()
    plt.grid(True)

    # Plot accuracy curves
    plt.subplot(1, 2, 2)
    plt.plot(train_accuracies, label='Training Accuracy')
    plt.plot(test_accuracies, label='Testing Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy (%)')
    plt.title(f'{model_name} - Training and Testing Accuracy')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.show()

def hyperparameter_tuning():
    # Define hyperparameter search space
    learning_rates = [0.0005, 0.001, 0.005]
    batch_sizes = [8, 16, 32]
    hidden_sizes = [(15, 8), (20, 10), (25, 12), (30, 15)]

    results = []

    for lr in learning_rates:
        for batch_size in batch_sizes:
            for hidden1, hidden2 in hidden_sizes:
                print(f"\nTesting: lr={lr}, batch_size={batch_size}, hidden=({hidden1},{hidden2})")

                try:
                    # Create data loaders
                    train_loader, test_loader, _ = create_dataloaders(
                        'Fetus_trainingdata.csv', 'Fetus_testingdata.csv', batch_size=batch_size
                    )

                    # Create model
                    model = MLP(input_size=16, hidden1_size=hidden1, hidden2_size=hidden2)

                    # Train model
                    train_losses, test_losses, train_accuracies, test_accuracies = train_model(
                        model, train_loader, test_loader, learning_rate=lr, epochs=150
                    )

                    final_test_accuracy = test_accuracies[-1]
                    results.append({
                        'learning_rate': lr,
                        'batch_size': batch_size,
                        'hidden1': hidden1,
                        'hidden2': hidden2,
                        'test_accuracy': final_test_accuracy
                    })

                    print(f"Final Test Accuracy: {final_test_accuracy:.2f}%")
                except Exception as e:
                    print(f"Error: {e}")
                    continue

    return results

def main():
    print("=== Fetus Dataset Classification - MLP Model ===")
    print("Dataset Info: 16 features, binary classification (Healthy/Preterm)")

    # Basic model training
    print("\n=== Basic Model Training ===")
    train_loader, test_loader, _ = create_dataloaders('Fetus_trainingdata.csv', 'Fetus_testingdata.csv')

    # Check data information
    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Testing samples: {len(test_loader.dataset)}")
    print(f"Feature dimensions: {train_loader.dataset.features.shape[1]}")

    model = MLP(input_size=16, hidden1_size=10, hidden2_size=5)
    print("\nModel Architecture:")
    print(model)

    # Calculate number of parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params}")

    train_losses, test_losses, train_accuracies, test_accuracies = train_model(
        model, train_loader, test_loader, learning_rate=0.001, epochs=100
    )

    # Plot results
    plot_results(train_losses, test_losses, train_accuracies, test_accuracies, "Basic Model")

    # Hyperparameter tuning
    print("\n=== Hyperparameter Tuning ===")
    results = hyperparameter_tuning()

    # Display all results
    print("\n=== All Hyperparameter Combinations Results ===")
    for i, result in enumerate(results, 1):
        print(f"{i}. lr={result['learning_rate']}, batch={result['batch_size']}, "
              f"hidden=({result['hidden1']},{result['hidden2']}), "
              f"acc={result['test_accuracy']:.2f}%")

    # Display best results
    if results:
        best_result = max(results, key=lambda x: x['test_accuracy'])
        print("\n=== Best Hyperparameter Combination ===")
        print(f"Learning Rate: {best_result['learning_rate']}")
        print(f"Batch Size: {best_result['batch_size']}")
        print(f"Hidden Layer 1 Size: {best_result['hidden1']}")
        print(f"Hidden Layer 2 Size: {best_result['hidden2']}")
        print(f"Test Accuracy: {best_result['test_accuracy']:.2f}%")

        # Retrain with best parameters and plot
        print("\n=== Retraining with Best Parameters ===")
        train_loader, test_loader, _ = create_dataloaders(
            'Fetus_trainingdata.csv', 'Fetus_testingdata.csv',
            batch_size=best_result['batch_size']
        )

        best_model = MLP(
            input_size=16,
            hidden1_size=best_result['hidden1'],
            hidden2_size=best_result['hidden2']
        )

        best_train_losses, best_test_losses, best_train_accuracies, best_test_accuracies = train_model(
            best_model, train_loader, test_loader,
            learning_rate=best_result['learning_rate'], epochs=100
        )

        plot_results(best_train_losses, best_test_losses, best_train_accuracies, best_test_accuracies, "Best Model")

        # Check for overfitting
        final_train_acc = best_train_accuracies[-1]
        final_test_acc = best_test_accuracies[-1]
        print(f"\n=== Overfitting Analysis ===")
        print(f"Final Training Accuracy: {final_train_acc:.2f}%")
        print(f"Final Testing Accuracy: {final_test_acc:.2f}%")
        print(f"Accuracy Gap: {abs(final_train_acc - final_test_acc):.2f}%")

        if abs(final_train_acc - final_test_acc) > 10:
            print("Warning: Potential overfitting detected (large gap between training and testing accuracy)")
        else:
            print("Model shows good generalization (small gap between training and testing accuracy)")

if __name__ == "__main__":
    main()