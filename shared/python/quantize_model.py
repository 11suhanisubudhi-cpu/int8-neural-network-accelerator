
import numpy as np
import os

from mnist_loader import load_mnist

# --------------------------------------------------
# STEP 1: LOAD THE TRAINED MODEL
# --------------------------------------------------

saved_model = np.load("shared/models/mnist_model.npz")

W1 = saved_model["W1"]
b1 = saved_model["b1"]
W2 = saved_model["W2"]
b2 = saved_model["b2"]

print("Original model loaded!")

print("W1 shape:", W1.shape)
print("b1 shape:", b1.shape)
print("W2 shape:", W2.shape)
print("b2 shape:", b2.shape)


# --------------------------------------------------
# STEP 2: DEFINE INT8 QUANTIZATION
# --------------------------------------------------

def quantize_int8(values):

    max_value = np.max(np.abs(values))

    if max_value == 0:
        scale = 1.0
    else:
        scale = max_value / 127.0

    quantized = np.round(values / scale)

    quantized = np.clip(quantized, -127, 127)

    return quantized.astype(np.int8), scale


# --------------------------------------------------
# STEP 3: QUANTIZE THE WEIGHTS
# --------------------------------------------------

W1_int8, W1_scale = quantize_int8(W1)

W2_int8, W2_scale = quantize_int8(W2)


# --------------------------------------------------
# STEP 4: DETERMINE INPUT SCALE
# --------------------------------------------------

# MNIST pixels are normalized between 0 and 1.
# We represent this range using INT8 values 0 to 127.

input_scale = 1.0 / 127.0


# --------------------------------------------------
# STEP 5: CALIBRATE HIDDEN-LAYER ACTIVATIONS
# --------------------------------------------------

print("\nCalibrating hidden-layer activations...")

X_train, y_train, X_test, y_test = load_mnist()

max_hidden_activation = 0.0

# Process test images in batches to save memory.
for start in range(0, X_test.shape[0], 256):

    X_batch = X_test[start:start + 256]

    # First layer: weighted sum + bias
    Z1 = X_batch @ W1.T + b1

    # Apply ReLU
    A1 = np.maximum(0, Z1)

    batch_max = np.max(A1)

    max_hidden_activation = max(
        max_hidden_activation,
        batch_max
    )

# Scale for hidden-layer activations
if max_hidden_activation == 0:
    hidden_scale = 1.0
else:
    hidden_scale = max_hidden_activation / 127.0


# --------------------------------------------------
# STEP 6: QUANTIZE THE BIASES
# --------------------------------------------------

# Bias scales must match the corresponding
# layer's accumulator scale.

b1_scale = input_scale * W1_scale

b2_scale = hidden_scale * W2_scale

b1_int32 = np.round(b1 / b1_scale).astype(np.int32)

b2_int32 = np.round(b2 / b2_scale).astype(np.int32)


# --------------------------------------------------
# STEP 7: CALCULATE OUTPUT SCALE
# --------------------------------------------------

output_scale = hidden_scale * W2_scale


# --------------------------------------------------
# STEP 8: SAVE THE QUANTIZED MODEL
# --------------------------------------------------

os.makedirs("models", exist_ok=True)

np.savez(
    "shared/models/mnist_model_int8.npz",

    W1=W1_int8,
    b1=b1_int32,

    W2=W2_int8,
    b2=b2_int32,

    input_scale=input_scale,
    W1_scale=W1_scale,
    hidden_scale=hidden_scale,
    W2_scale=W2_scale,
    output_scale=output_scale
)


# --------------------------------------------------
# STEP 9: DISPLAY RESULTS
# --------------------------------------------------

print("\nQUANTIZATION COMPLETE!")

print("\nQuantized parameter information:")

print("W1:", W1_int8.dtype, W1_int8.shape)
print("b1:", b1_int32.dtype, b1_int32.shape)

print("W2:", W2_int8.dtype, W2_int8.shape)
print("b2:", b2_int32.dtype, b2_int32.shape)

print("\nScale factors:")

print("Input scale:", input_scale)
print("W1 scale:", W1_scale)
print("Hidden activation scale:", hidden_scale)
print("W2 scale:", W2_scale)
print("Output scale:", output_scale)

print("\nQuantized model saved to:")
print("shared/models/mnist_model_int8.npz")
