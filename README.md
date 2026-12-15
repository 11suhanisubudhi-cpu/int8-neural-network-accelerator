# INT8 Neural Network Accelerator

A Verilog-based INT8 neural network accelerator for MNIST digit classification.

## Neural Network
784 inputs -> 64 hidden neurons (ReLU) -> 10 output neurons.

## Architectures
- Architecture A: One reusable sequential MAC unit.
- Architecture B: Four parallel MAC units.

## Benchmark Results
| Metric | Architecture A | Architecture B |
|---|---:|---:|
| MAC units | 1 | 4 |
| Prediction | 7 | 7 |
| Cycles | 50,969 | 12,748 |

Architecture B achieves approximately 4x cycle-count speedup. These are RTL simulation cycles, not measured FPGA execution times.

## Benchmark Studio GUI
- MNIST image selection and preview.
- Custom handwritten image upload.
- Independent simulation of both architectures.
- Prediction and logits comparison.
- Performance graphs, history and CSV export.

## Run
Requirements: Python, NumPy, Pillow, Tkinter and Icarus Verilog.
Install: py -m pip install numpy pillow
Launch: py gui/accelerator_gui.py

## Repository Structure
- architecture_a/: Sequential MAC RTL and testbenches.
- architecture_b/: Parallel MAC RTL and testbench.
- gui/: Desktop GUI.
- shared/models/: Trained models.
- shared/mem/: Weights and biases.
- shared/python/: Python scripts.

## Project Status
- [x] INT8 quantization and Python reference model
- [x] Sequential MAC architecture
- [x] Four-MAC parallel architecture
- [x] RTL verification
- [x] Dual-architecture GUI
- [ ] Yosys synthesis and hardware resource comparison
