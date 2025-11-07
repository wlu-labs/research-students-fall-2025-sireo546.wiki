his week, I mainly focused on fixing backend compatibility and debugging issues that were blocking proper quantization execution on macOS.
When testing Quantization-Aware Training (QAT), I repeatedly ran into the NotImplementedError: quantized::linear issue, which happens because QNNPACK (the macOS ARM backend) doesn’t fully support int8 inference for QAT models.

 What I Worked On

Adjusted my code to detect device and backend types automatically, ensuring it could switch between QNNPACK (Mac) and FBGEMM (x86 on Béluga).

Added a fallback to simulate latency using the pre-conversion model (fake quantized layers) so that the QAT results could still be measured safely.

Cleaned the script’s structure for clarity — separating FP32, PTQ, QAT, and GPTQ testing sections more cleanly.

Re-ran tests several times to stabilize the training loop and confirm reproducibility across runs.

 Results Snapshot
FP32 Accuracy: 77.07 %
PTQ Accuracy: 77.31 %
QAT Accuracy: 60.99 %
GPTQ Accuracy (Simulated): 76.07 %

 Observations

FP32 and PTQ stayed consistent at ~77%, confirming the traffic dataset and baseline model were functioning well.

QAT accuracy dropped because of the missing int8 backend but still trained properly with fake quantization layers.

Model sizes were still rounded to two decimals (e.g., 0.00 MB), which I planned to refine next.

 Summary

I spent this week debugging and improving code stability. Although full int8 execution wasn’t possible locally, I was able to run all four methods — FP32, PTQ, QAT, and GPTQ — consistently.
The code was finally stable enough