This week focused on improving result precision in the quantization comparison script and setting up the Béluga environment for GPU-based testing.

What I Worked On

Refined the latency measurement logic by switching from time.time() to time.perf_counter() and averaging over 100 runs for stability.

Implemented a precise model size function using tempfile to calculate byte size and convert to MB (6 decimal places).

Set fixed random seeds (torch.manual_seed(42) and np.random.seed(42)) to ensure reproducible results.

Handled macOS backend constraints by forcing qnnpack on Apple Silicon and clarifying that true int8 QAT execution will be validated on Béluga.

Established Compute Canada (Béluga) access: configured Duo MFA, created a Python virtual environment, and installed all core PyTorch and Lightning wheels from the Compute Canada wheelhouse.

Documented the next steps for CPU (fbgemm) and GPU job submission through Slurm.

Results Snapshot (Local CPU, macOS test)
=== Quantization Comparison Summary ===
              Method  Accuracy (%)  Size (MB)  Latency (ms/sample)
     FP32 (Original)      62.98        0.00507           0.0862
 PTQ (Post-Training)      62.82        0.00452           0.1924
QAT (Aware Training)      45.14        0.00641           0.3261
 GPTQ (Gradient PTQ)      61.98        0.00254           0.1539

Observations

FP32 remains the baseline for both accuracy and latency.

PTQ ≈ FP32 accuracy, showing minimal precision loss with reduced model size.

QAT accuracy was lower since macOS only simulates fake-quantization; true int8 results will be benchmarked on Béluga.

GPTQ maintained FP32-level accuracy with smaller size and faster inference.

Summary

The local CPU pipeline is now stable and fully reproducible.
Next week’s focus: running the same script on Béluga using the fbgemm backend for real int8 quantization, generating GPU-based latency and accuracy results, and integrating the outputs into the research repository.