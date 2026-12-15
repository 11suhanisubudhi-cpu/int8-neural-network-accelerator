
import numpy as np
import os

from mnist_loader import load_mnist
from neural_network import NeuralNetwork

# Make results reproducible
np.random.seed(42)

# Load MNIST dataset
print("Loading MNIST dataset...")
X_train, y_train, X_test, y_test = load_mnist()

# Initialize neural network
model = NeuralNetwork(
    input_size=784,
    hidden_size=64,
    output_size=10
)

# Training settings
epochs = 5
batch_size = 64
learning_rate = 0.1

print("\nStarting training...")

for epoch in range(epochs):

    # Shuffle training data
    indices = np.random.permutation(X_train.shape[0])
    X_train = X_train[indices]
    y_train = y_train[indices]

    total_loss = 0

    # Process mini-batches
    for start in range(0, X_train.shape[0], batch_size):

        end = start + batch_size

        X_batch = X_train[start:end]
        y_batch = y_train[start:end]

        # Forward propagation
        model.forward(X_batch)

        # Calculate loss
        loss = model.compute_loss(y_batch)
        total_loss += loss

        # Backpropagation
        gradients = model.backward(X_batch, y_batch)

        # Update weights
        model.update_weights(gradients, learning_rate)

    average_loss = total_loss / (
        (X_train.shape[0] + batch_size - 1) // batch_size
    )

    # Measure test accuracy
    test_accuracy = model.accuracy(X_test, y_test)

    print(
        f"Epoch {epoch + 1}/{epochs} | "
        f"Loss: {average_loss:.4f} | "
        f"Test Accuracy: {test_accuracy * 100:.2f}%"
    )

# Save trained parameters
os.makedirs("models", exist_ok=True)

np.savez(
    "shared/models/mnist_model.npz",
    W1=model.W1,
    b1=model.b1,
    W2=model.W2,
    b2=model.b2
)

print("\nTraining complete!")
print("Trained model saved to shared/models/mnist_model.npz")
