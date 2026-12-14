
import numpy as np

# Load quantized model
model = np.load("models/mnist_model_int8.npz")

W2 = model["W2"].astype(np.int64)
b2 = model["b2"].astype(np.int64)

# Load first-layer activations
with open("mem/expected_activations.mem", "r") as f:
    values = f.read().split()

A1 = np.array(
    [int(value, 16) for value in values],
    dtype=np.int64
)

# Convert unsigned hex values to signed INT8
A1[A1 >= 128] -= 256

# Calculate second-layer outputs
Z2 = A1 @ W2.T + b2

# Generate 32-bit two's-complement hexadecimal file
with open("mem/expected_z2.mem", "w") as f:
    for value in Z2:
        hex_value = int(value) & 0xFFFFFFFF
        f.write(f"{hex_value:08x}\n")

# Display results
print("SECOND LAYER REFERENCE GENERATED")
print("================================")

for i, value in enumerate(Z2):
    print(f"Digit {i} | Expected Z2: {value}")

print("================================")
print("Predicted digit:", int(np.argmax(Z2)))
print("Generated: mem/expected_z2.mem")
