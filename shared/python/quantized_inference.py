
import numpy as np

from mnist_loader import load_mnist
from neural_network import NeuralNetwork


# --------------------------------------------------
# STEP 1: LOAD THE DATASET
# --------------------------------------------------

print("Loading MNIST test dataset...")

X_train, y_train, X_test, y_test = load_mnist()


# --------------------------------------------------
# STEP 2: LOAD THE FLOATING-POINT MODEL
# --------------------------------------------------

float_model = np.load("shared/models/mnist_model.npz")

model = NeuralNetwork()

model.W1 = float_model["W1"]
model.b1 = float_model["b1"]
model.W2 = float_model["W2"]
model.b2 = float_model["b2"]


# --------------------------------------------------
# STEP 3: LOAD THE QUANTIZED MODEL
# --------------------------------------------------

int8_model = np.load("shared/models/mnist_model_int8.npz")

W1 = int8_model["W1"].astype(np.int32)
b1 = int8_model["b1"].astype(np.int32)

W2 = int8_model["W2"].astype(np.int32)
b2 = int8_model["b2"].astype(np.int32)

input_scale = float(int8_model["input_scale"])
W1_scale = float(int8_model["W1_scale"])
hidden_scale = float(int8_model["hidden_scale"])
W2_scale = float(int8_model["W2_scale"])


# --------------------------------------------------
# STEP 4: FLOATING-POINT INFERENCE
# --------------------------------------------------

print("\nRunning floating-point inference...")

float_predictions = []

batch_size = 256

for start in range(0, X_test.shape[0], batch_size):

    X_batch = X_test[start:start + batch_size]

    predictions = model.predict(X_batch)

    float_predictions.append(predictions)

float_predictions = np.concatenate(float_predictions)

float_accuracy = np.mean(float_predictions == y_test) * 100


# --------------------------------------------------
# STEP 5: QUANTIZED INT8 INFERENCE
# --------------------------------------------------

print("\nRunning quantized inference...")

quantized_predictions = []

# Convert real hidden activations into their
# quantized integer representation.
hidden_multiplier = (
    input_scale * W1_scale / hidden_scale
)

for start in range(0, X_test.shape[0], batch_size):

    X_batch = X_test[start:start + batch_size]

    # Convert normalized pixels into integers.
    X_int = np.clip(
        np.round(X_batch / input_scale),
        0,
        127
    ).astype(np.int32)

    # First layer: integer MAC calculations.
    Z1_int = X_int @ W1.T + b1

    # Apply ReLU.
    A1_int = np.maximum(Z1_int, 0)

    # Convert hidden activations to INT8 range.
    A1_int = np.clip(
        np.round(A1_int * hidden_multiplier),
        0,
        127
    ).astype(np.int32)

    # Second layer: integer MAC calculations.
    Z2_int = A1_int @ W2.T + b2

    # Highest output score determines prediction.
    predictions = np.argmax(Z2_int, axis=1)

    quantized_predictions.append(predictions)

quantized_predictions = np.concatenate(quantized_predictions)

quantized_accuracy = (
    np.mean(quantized_predictions == y_test) * 100
)


# --------------------------------------------------
# STEP 6: COMPARE THE RESULTS
# --------------------------------------------------

matching_predictions = np.mean(
    float_predictions == quantized_predictions
) * 100

accuracy_difference = float_accuracy - quantized_accuracy

print("\n===================================")
print("       MODEL ACCURACY COMPARISON")
print("===================================")

print(f"Floating-point accuracy: {float_accuracy:.2f}%")
print(f"Quantized accuracy:      {quantized_accuracy:.2f}%")

print(f"Accuracy difference:    {accuracy_difference:.2f}%")

print(
    f"Matching predictions:   {matching_predictions:.2f}%"
)

print("===================================")
