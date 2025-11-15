
Full CPU Pipeline Successfully Running on Béluga

This week focused on getting my full quantization comparison script (FP32 → PTQ → QAT → GPTQ) running properly on Compute Canada’s Béluga cluster. After several environment and backend issues, the entire script now executes end-to-end without errors on the CPU node.

1. Environment Fixes on Béluga

I encountered two major problems when running the script on Béluga:

a. NumPy/PyTorch Compatibility Issue

PyTorch failed to import due to an incompatibility between versions:

A module that was compiled using NumPy 1.x cannot be run in NumPy 2.x


Béluga’s PyTorch wheels are compiled for NumPy 1.26, but my virtual environment had been upgraded to NumPy 2.2.

Fix:

Downgraded to numpy==1.26.4

Reinstalled PyTorch so it links against the correct NumPy version

b. Incorrect PyTorch Installation

Standard PyPI wheels (pip install torch) are not compatible with Compute Canada. This caused import errors such as:

ModuleNotFoundError: No module named 'torch'


Fix: Installed the Compute Canada–compatible wheels:

pip install torch==2.1.1+computecanada -f https://compute-canada.github.io/wheels/whl
pip install torchvision==0.16.1+computecanada -f https://compute-canada.github.io/wheels/whl
pip install torchaudio==2.1.2+computecanada -f https://compute-canada.github.io/wheels/whl


After this, the environment loaded without any compatibility warnings.

2. Backend Selection Fix (Mac vs. Béluga)

The original script always forced:

torch.backends.quantized.engine = "qnnpack"


This works on my Mac (ARM64), but does not work on Béluga, where the correct backend is fbgemm.
This mismatch caused repeated QAT failures.

Fix: Replaced the entire block with clean system detection:

is_arm = platform.machine().lower() in ("arm64", "aarch64")
ENGINE = "qnnpack" if is_arm else "fbgemm"
torch.backends.quantized.engine = ENGINE
print(f"Quantization engine set to {ENGINE}.")


Now the script automatically chooses:

qnnpack on macOS (ARM)

fbgemm on Béluga (x86)

This resolved the remaining backend crashes during QAT.

3. Script Now Runs End-to-End on Béluga

After the environment and backend fixes, all quantization stages execute successfully:

FP32 baseline

PTQ (Post-Training Quantization)

QAT (fake-quant on CPU)

GPTQ (simulated)

The script completes without errors and generates accuracy, latency, and model-size metrics for each method.

Next Steps

Run QAT and potentially GPTQ on a GPU node using a Slurm job, enabling true int8 execution (not just fake-quant).

Refine the overall conclusion section using the new Béluga results.

Push updated code and documentation to the shared GitHub repository.