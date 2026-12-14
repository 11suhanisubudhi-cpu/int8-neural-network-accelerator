
import numpy as np
from pathlib import Path

from mnist_loader import load_mnist


# Load MNIST dataset
X_train, y_train, X_test, y_test = load_mnist()

# Load quantized model
params = np.load("models/mnist_model_int8.npz")

W1 = params["W1"].astype(np.int64)
b1 = params["b1"].astype(np.int64)

input_scale = float(params["input_scale"])


# Select first test image
image = X_test[0]

# Convert pixels to integer values
image_int = np.round(
    image / input_scale
).astype(np.int32)

image_int = np.clip(image_int, 0, 127)


# Calculate expected Z1 for all 64 neurons
expected_z1 = np.sum(
    W1 * image_int.astype(np.int64),
    axis=1,
    dtype=np.int64
) + b1


# Create memory directory
Path("mem").mkdir(exist_ok=True)


# Save 784 input pixels
with open("mem/input.mem", "w") as file:
    for value in image_int:
        file.write(f"{int(value) & 0xFF:02X}\n")


# Save 64 expected neuron results
with open("mem/expected_z1.mem", "w") as file:
    for value in expected_z1:
        file.write(f"{int(value) & 0xFFFFFFFF:08X}\n")


print("\nFIRST LAYER REFERENCE DATA GENERATED")
print("====================================")

print("Image label:", y_test[0])
print("Input pixels:", len(image_int))
print("Hidden neurons:", len(expected_z1))

print("\nNeuron 0 expected Z1:", expected_z1[0])
print("Neuron 1 expected Z1:", expected_z1[1])
print("Neuron 2 expected Z1:", expected_z1[2])

print("\nGenerated:")
print("mem/input.mem")
print("mem/expected_z1.mem")
