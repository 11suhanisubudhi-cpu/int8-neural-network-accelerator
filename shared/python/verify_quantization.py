
import numpy as np

from mnist_loader import load_mnist
from neural_network import NeuralNetwork


# --------------------------------------------------
# 1. LOAD DATASET
# --------------------------------------------------

print("Loading MNIST test dataset...")

X_train, y_train, X_test, y_test = load_mnist()


# --------------------------------------------------
# 2. LOAD FLOATING-POINT MODEL
# --------------------------------------------------

model = NeuralNetwork()

float_params = np.load("shared/models/mnist_model.npz")

model.W1 = float_params["W1"]
model.b1 = float_params["b1"]
model.W2 = float_params["W2"]
model.b2 = float_params["b2"]


# --------------------------------------------------
# 3. LOAD QUANTIZED MODEL
# --------------------------------------------------

int8_params = np.load("shared/models/mnist_model_int8.npz")

W1_int = int8_params["W1"].astype(np.int32)
b1_int = int8_params["b1"].astype(np.int32)

W2_int = int8_params["W2"].astype(np.int32)
b2_int = int8_params["b2"].astype(np.int32)

input_scale = float(int8_params["input_scale"])
W1_scale = float(int8_params["W1_scale"])
hidden_scale = float(int8_params["hidden_scale"])


# --------------------------------------------------
# 4. FLOATING-POINT INFERENCE
# --------------------------------------------------

print("\nRunning floating-point inference...")

float_predictions = model.predict(X_test)

float_accuracy = np.mean(
    float_predictions == y_test
) * 100


# --------------------------------------------------
# 5. FIXED-POINT INT8 INFERENCE
# --------------------------------------------------

print("\nRunning fixed-point INT8 inference...")

# Convert input pixels into integers.
X_int = np.round(
    X_test / input_scale
).astype(np.int32)

X_int = np.clip(X_int, 0, 127)


# FIRST LAYER: 784 INPUTS -> 64 NEURONS

Z1_int = X_int @ W1_int.T + b1_int

# Apply ReLU.
A1_int = np.maximum(Z1_int, 0)


# --------------------------------------------------
# 6. FIXED-POINT RESCALING
# --------------------------------------------------

FIXED_POINT_SHIFT = 31

hidden_multiplier = (
    input_scale * W1_scale / hidden_scale
)

fixed_multiplier = round(
    hidden_multiplier * (1 << FIXED_POINT_SHIFT)
)

# IMPORTANT:
# Convert to int64 BEFORE multiplication.
# This prevents intermediate integer overflow.

A1_int = A1_int.astype(np.int64)

A1_int = (
    A1_int * fixed_multiplier + (1 << 30)
) >> FIXED_POINT_SHIFT

# Convert back to the activation range.
A1_int = np.clip(
    A1_int, 0, 127
).astype(np.int32)


# SECOND LAYER: 64 INPUTS -> 10 OUTPUTS

Z2_int = A1_int @ W2_int.T + b2_int

# Select the digit with the highest score.
int8_predictions = np.argmax(
    Z2_int, axis=1
)

int8_accuracy = np.mean(
    int8_predictions == y_test
) * 100


# --------------------------------------------------
# 7. COMPARE RESULTS
# --------------------------------------------------

prediction_agreement = np.mean(
    float_predictions == int8_predictions
) * 100

accuracy_difference = (
    float_accuracy - int8_accuracy
)

print("\n===================================")
print("       MODEL ACCURACY COMPARISON")
print("===================================")

print(
    f"Floating-point accuracy: {float_accuracy:.2f}%"
)

print(
    f"Fixed-point INT8 accuracy: {int8_accuracy:.2f}%"
)

print(
    f"Accuracy difference: {accuracy_difference:.2f}%"
)

print(
    f"Matching predictions: {prediction_agreement:.2f}%"
)

print("===================================")


# --------------------------------------------------
# 8. SAMPLE PREDICTIONS
# --------------------------------------------------

print("\nSAMPLE PREDICTIONS")
print("==================")

for i in range(5):

    print(
        f"Image {i + 1} | "
        f"Actual: {y_test[i]} | "
        f"Float: {float_predictions[i]} | "
        f"INT8: {int8_predictions[i]}"
    )


# --------------------------------------------------
# 9. ACCUMULATOR CHECK
# --------------------------------------------------

print("\nACCUMULATOR CHECK")
print("=================")

print(
    "Maximum absolute Z1 integer value:",
    np.max(np.abs(Z1_int))
)

print(
    "Maximum absolute Z2 integer value:",
    np.max(np.abs(Z2_int))
)

print("\nInference verification complete!")
