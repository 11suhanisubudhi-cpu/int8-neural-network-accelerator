
import numpy as np
from pathlib import Path

from mnist_loader import load_mnist


# Number of test images to verify
NUM_IMAGES = 10


# Load MNIST dataset
X_train, y_train, X_test, y_test = load_mnist()

# Load quantized model
params = np.load("shared/models/mnist_model_int8.npz")

W1 = params["W1"].astype(np.int64)
b1 = params["b1"].astype(np.int64)

input_scale = float(params["input_scale"])


# Create memory directory
Path("shared/mem").mkdir(exist_ok=True)


print("\nGENERATING MULTIPLE MNIST TEST INPUTS")
print("======================================")


for image_index in range(NUM_IMAGES):

    # Select test image
    image = X_test[image_index]

    # Convert pixels to INT8-compatible integer values
    image_int = np.round(
        image / input_scale
    ).astype(np.int32)

    image_int = np.clip(image_int, 0, 127)


    # Calculate expected first-layer results
    expected_z1 = np.sum(
        W1 * image_int.astype(np.int64),
        axis=1,
        dtype=np.int64
    ) + b1


    # Generate separate files for each image
    input_file = f"shared/mem/input_{image_index}.mem"
    z1_file = f"shared/mem/expected_z1_{image_index}.mem"


    # Save 784 input pixels
    with open(input_file, "w") as file:
        for value in image_int:
            file.write(f"{int(value) & 0xFF:02X}\n")


    # Save 64 expected neuron results
    with open(z1_file, "w") as file:
        for value in expected_z1:
            file.write(f"{int(value) & 0xFFFFFFFF:08X}\n")


    print(
        f"Image {image_index} | "
        f"Actual label: {y_test[image_index]} | "
        f"Input pixels: {len(image_int)} | "
        f"Expected Z1 values: {len(expected_z1)}"
    )


print("\nMULTI-IMAGE INPUT GENERATION COMPLETE!")
print(f"Total images generated: {NUM_IMAGES}")
