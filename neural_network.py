
import numpy as np


class NeuralNetwork:

    def __init__(self, input_size=784,
                 hidden_size=64, output_size=10):

        # Initialize random weights
        self.W1 = np.random.randn(
            hidden_size, input_size
        ) * np.sqrt(2.0 / input_size)

        self.b1 = np.zeros(hidden_size)

        self.W2 = np.random.randn(
            output_size, hidden_size
        ) * np.sqrt(2.0 / hidden_size)

        self.b2 = np.zeros(output_size)

    # Forward propagation
    def forward(self, X):

        # Hidden layer
        self.Z1 = X @ self.W1.T + self.b1
        self.A1 = np.maximum(0, self.Z1)

        # Output layer
        self.Z2 = self.A1 @ self.W2.T + self.b2

        # Softmax
        exp_values = np.exp(
            self.Z2 - np.max(self.Z2, axis=1, keepdims=True)
        )

        self.probabilities = (
            exp_values / np.sum(exp_values, axis=1, keepdims=True)
        )

        return self.probabilities

    # Calculate cross-entropy loss
    def compute_loss(self, y):

        m = y.shape[0]

        correct_probabilities = self.probabilities[
            np.arange(m), y
        ]

        loss = -np.mean(
            np.log(correct_probabilities + 1e-12)
        )

        return loss

    # Backpropagation
    def backward(self, X, y):

        m = X.shape[0]

        # Output layer gradients
        dZ2 = self.probabilities.copy()

        dZ2[np.arange(m), y] -= 1
        dZ2 /= m

        dW2 = dZ2.T @ self.A1
        db2 = np.sum(dZ2, axis=0)

        # Hidden layer gradients
        dA1 = dZ2 @ self.W2

        dZ1 = dA1 * (self.Z1 > 0)

        dW1 = dZ1.T @ X
        db1 = np.sum(dZ1, axis=0)

        return dW1, db1, dW2, db2

    # Gradient descent
    def update_weights(self, gradients, learning_rate):

        dW1, db1, dW2, db2 = gradients

        self.W1 -= learning_rate * dW1
        self.b1 -= learning_rate * db1

        self.W2 -= learning_rate * dW2
        self.b2 -= learning_rate * db2

    # Make predictions
    def predict(self, X):

        probabilities = self.forward(X)

        return np.argmax(probabilities, axis=1)

    # Calculate accuracy
    def accuracy(self, X, y):

        predictions = self.predict(X)

        return np.mean(predictions == y)
