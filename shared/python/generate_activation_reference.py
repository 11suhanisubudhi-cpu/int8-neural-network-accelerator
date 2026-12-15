
import numpy as np
from pathlib import Path

from mnist_loader import load_mnist


# Number of test images
NUM_IMAGES = 10

# Fixed-point quantization parameters
MULTIPLIER = 417232
SHIFT = 30


# Load MNIST and quantized model
X_train, y_train, X_test, y_test = load_mnist()

params = np.load("shared/models/mnist_model_int8.npz")

W1 = params["W1"].astype(np.int64)
b1 = params["b1"].astype(np.int64)

input_scale = float(params["input_scale"])


Path("shared/mem").mkdir(exist_ok=True)


print("\nGENERATING ACTIVATION REFERENCES")
print("=================================")


for image_index in range(NUM_IMAGES):

    # Load the selected image
    image = X_test[image_index]

    # Convert input pixels to integer values
    image_int = np.clip(
        np.round(image / input_scale),
        0,
        127
    ).astype(np.int64)

    # Calculate first-layer outputs
    Z1 = image_int @ W1.T + b1

    # Apply ReLU
    A1 = np.maximum(Z1, 0)

    # Fixed-point rescaling with round-to-nearest,
    # ties-to-even
    activations = []

    for value in A1:

        product = int(value) * MULTIPLIER

        quotient, remainder = divmod(
            product,
            1 << SHIFT
        )

        halfway = 1 << (SHIFT - 1)

        if remainder > halfway:
            quotient += 1

        elif remainder == halfway and quotient % 2 == 1:
            quotient += 1

        activations.append(
            min(127, max(0, quotient))
        )

    activations = np.array(
        activations,
        dtype=np.uint8
    )

    # Save references separately for each image
    output_file = f"shared/mem/expected_activations_{image_index}.mem"

    with open(output_file, "w") as file:
        for value in activations:
            file.write(f"{int(value):02X}\n")

    print(
        f"Image {image_index} | "
        f"Label: {y_test[image_index]} | "
        f"Activations generated: {len(activations)}"
    )


print("\nACTIVATION REFERENCE GENERATION COMPLETE!")
print(f"Total images: {NUM_IMAGES}")
print(f"Total activation values: {NUM_IMAGES * 64}")
