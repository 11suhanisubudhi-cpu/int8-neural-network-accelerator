
import numpy as np
from pathlib import Path


# --------------------------------------------------
# 1. LOAD QUANTIZED MODEL
# --------------------------------------------------

model_path = Path("shared/models/mnist_model_int8.npz")

if not model_path.exists():
    raise FileNotFoundError(
        "Quantized model not found: shared/models/mnist_model_int8.npz"
    )

params = np.load(model_path)

W1 = params["W1"]
b1 = params["b1"]

W2 = params["W2"]
b2 = params["b2"]


# --------------------------------------------------
# 2. VERIFY PARAMETER DIMENSIONS
# --------------------------------------------------

assert W1.shape == (64, 784)
assert b1.shape == (64,)

assert W2.shape == (10, 64)
assert b2.shape == (10,)

print("Quantized model loaded successfully!")

print("W1 shape:", W1.shape)
print("b1 shape:", b1.shape)
print("W2 shape:", W2.shape)
print("b2 shape:", b2.shape)


# --------------------------------------------------
# 3. CREATE MEMORY DIRECTORY
# --------------------------------------------------

memory_dir = Path("shared/mem")
memory_dir.mkdir(exist_ok=True)


# --------------------------------------------------
# 4. CONVERT INT8 VALUES TO 8-BIT HEXADECIMAL
# --------------------------------------------------

def save_int8_memory(array, filename):

    with open(memory_dir / filename, "w") as file:

        for value in array.flatten():

            # Convert signed INT8 to 8-bit two's complement.
            hex_value = int(value) & 0xFF

            file.write(f"{hex_value:02X}\n")


# --------------------------------------------------
# 5. CONVERT INT32 VALUES TO 32-BIT HEXADECIMAL
# --------------------------------------------------

def save_int32_memory(array, filename):

    with open(memory_dir / filename, "w") as file:

        for value in array.flatten():

            # Convert signed INT32 to 32-bit two's complement.
            hex_value = int(value) & 0xFFFFFFFF

            file.write(f"{hex_value:08X}\n")


# --------------------------------------------------
# 6. GENERATE ALL FOUR MEMORY FILES
# --------------------------------------------------

save_int8_memory(W1, "weights1.mem")
save_int32_memory(b1, "biases1.mem")

save_int8_memory(W2, "weights2.mem")
save_int32_memory(b2, "biases2.mem")


# --------------------------------------------------
# 7. DISPLAY GENERATION SUMMARY
# --------------------------------------------------

print("\nMEMORY FILES GENERATED SUCCESSFULLY!")

print("\nGenerated files:")

for filename in [
    "weights1.mem",
    "biases1.mem",
    "weights2.mem",
    "biases2.mem"
]:

    path = memory_dir / filename

    print(
        f"{filename} | "
        f"{path.stat().st_size} bytes"
    )

print("\nMemory generation complete!")
