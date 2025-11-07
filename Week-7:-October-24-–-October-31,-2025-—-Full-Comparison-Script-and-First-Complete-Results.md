
This was the first week I ran a complete end-to-end test of all quantization methods using my compare_script.py. The script automatically printed results for accuracy, size, and latency for FP32, PTQ, QAT, and GPTQ — the first time I had a full comparison table without crashes.

 What I Worked On

Finalized the compare_script.py with structured sections for training, post-training quantization, QAT, and GPTQ simulation.

Added detailed explanation comments for each method and automatic result summaries at the end of the run.

Verified that model training converged steadily (loss decreased consistently across 8 epochs).

Tested the latency measurement function and confirmed that results were being recorded (though still rounded due to short timing intervals).

 Results Snapshot (Oct 31, 2025)
=== Quantization Comparison Summary ===
              Method  Accuracy (%)  Size (MB)  Latency (ms/sample)
     FP32 (Original)         77.07       0.01                 0.00
 PTQ (Post-Training)         77.31       0.00                 0.00
QAT (Aware Training)         60.99       0.01                 0.00
 GPTQ (Gradient PTQ)         76.07       0.00                 0.00

 Observations

FP32 and PTQ produced nearly identical accuracy, confirming PTQ’s effectiveness.

QAT performance remained lower, as expected on macOS.

GPTQ results were simulated, showing how it would likely perform with real gradient-based tuning.

The script ran fully from start to finish with no backend or syntax errors for the first time.

🔹Summary

The quantization comparison script was now functional and stable.
I shared these results with my professor during the October 31 meeting and planned to refine model size precision and latency reporting the following week.