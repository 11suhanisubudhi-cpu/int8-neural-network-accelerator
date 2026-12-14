
import numpy as np
from pathlib import Path

from mnist_loader import load_mnist


# Load MNIST and quantized model
X_train, y_train, X_test, y_test = load_mnist()

params = np.load("models/mnist_model_int8.npz")

W1 = params["W1"].astype(np.int64)
b1 = params["b1"].astype(np.int64)

input_scale = float(params["input_scale"])

MULTIPLIER = 417232
SHIFT = 30

# Load the same test image used in our RTL verification
image = X_test[0]

image_int = np.clip(
    np.round(image / input_scale),
    0,
    127
).astype(np.int64)

# Calculate all 64 first-layer results
Z1 = image_int @ W1.T + b1

# Apply ReLU
A1 = np.maximum(Z1, 0)

# Fixed-point rescaling with round-to-nearest, ties-to-even
activations = []

for value in A1:
    product = int(value) * MULTIPLIER

    quotient, remainder = divmod(product, 1 << SHIFT)
    halfway = 1 << (SHIFT - 1)

    if remainder > halfway:
        quotient += 1

    elif remainder == halfway and quotient % 2 == 1:
        quotient += 1

    activations.append(min(127, max(0, quotient)))


activations = np.array(activations, dtype=np.uint8)

# Save expected activation values
Path("mem").mkdir(exist_ok=True)

with open("mem/expected_activations.mem", "w") as file:
    for value in activations:
        file.write(f"{int(value):02X}\n")


print("\nACTIVATION REFERENCE GENERATED")
print("================================")

print("Image label:", y_test[0])
print("Hidden neurons:", len(activations))

for i in range(5):
    print(
        f"Neuron {i} | Z1: {Z1[i]} | "
        f"INT8 activation: {activations[i]}"
    )

print("\nGenerated: mem/expected_activations.mem")
