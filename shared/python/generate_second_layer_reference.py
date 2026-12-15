
import numpy as np

# Load quantized model
model = np.load("shared/models/mnist_model_int8.npz")

W2 = model["W2"].astype(np.int64)
b2 = model["b2"].astype(np.int64)

NUM_IMAGES = 10

print("GENERATING SECOND LAYER REFERENCES")
print("===================================")

for image_index in range(NUM_IMAGES):

    # Load first-layer activations for this image
    input_file = f"shared/mem/expected_activations_{image_index}.mem"

    with open(input_file, "r") as f:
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
    output_file = f"shared/mem/expected_z2_{image_index}.mem"

    with open(output_file, "w") as f:
        for value in Z2:
            hex_value = int(value) & 0xFFFFFFFF
            f.write(f"{hex_value:08x}\n")

    # Display results
    print(
        f"Image {image_index} | "
        f"Predicted digit: {int(np.argmax(Z2))} | "
        f"Logits generated: {len(Z2)}"
    )

print("===================================")
print("SECOND LAYER REFERENCE GENERATION COMPLETE!")
print("Total images:", NUM_IMAGES)
print("Total expected logits:", NUM_IMAGES * 10)
