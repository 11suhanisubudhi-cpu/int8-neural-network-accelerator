
import numpy as np

params = np.load("shared/models/mnist_model_int8.npz")

input_scale = float(params["input_scale"])
W1_scale = float(params["W1_scale"])
hidden_scale = float(params["hidden_scale"])

SHIFT = 30

hidden_multiplier = (
    input_scale * W1_scale / hidden_scale
)

fixed_multiplier = round(
    hidden_multiplier * (1 << SHIFT)
)

print("FIXED-POINT PARAMETERS")
print("======================")

print("Hidden multiplier:", hidden_multiplier)
print("Fixed multiplier:", fixed_multiplier)
print("Shift:", SHIFT)

print("\nVerilog constants:")
print("MULTIPLIER =", fixed_multiplier)
print("SHIFT =", SHIFT)
