1. Integrating the Traffic Dataset
This week, I started working with my actual dataset (trafficdata.csv). I cleaned the data by dropping missing rows and defining congestion levels (low, medium, high) using percentiles. I then split it into train/test sets and normalized all features using StandardScaler.

 2. Building the Baseline Model
I created a small neural network called TrafficNet with two linear layers (7 → 64 → 3) and ReLU activation. It was trained using the Adam optimizer and CrossEntropyLoss for 8 epochs.
Average accuracy: ~77 % before quantization.
Loss decreased steadily each epoch, confirming that the data pipeline and training loop were correct.

For PTQ, I used:

ptq_model = quantize_dynamic(base_cpu, {nn.Linear}, dtype=torch.qint8)

 3. Implementing Post-Training Quantization (PTQ)
I used torch.ao.quantization.quantize_dynamic() to apply 8-bit quantization on the nn.Linear layers.
I ran into a NoQEngine warning on macOS, which I fixed by setting the quantization backend to QNNPACK (torch.backends.quantized.engine = "qnnpack").

At this stage, my QAT implementation was written but still being debugged, as the qnnpack backend on macOS didn’t fully support int8 inference.
I left comments in my code to handle this later on Béluga (which uses fbgemm).

Even though I couldn’t yet finalize QAT results, I had a working script structure that automated accuracy, size, and latency testing for each quantization method.
After conversion, the quantized model was noticeably smaller while maintaining accuracy within ~1 %.

 4. Results Snapshot

FP32 Accuracy: 77.07 %  |  Size: 0.01 MB  
PTQ Accuracy: 77.31 %  |  Size: 0.00 MB


The results confirmed that PTQ can shrink models drastically with minimal accuracy loss. The size is rounded quite a bit

 5. Next Steps
Next week I plan to start integrating Quantization-Aware Training (QAT) to test how retraining under simulated quantization affects performance. **Code files worked on this week: compare_script.py (for baseline + PTQ) and TrafficNet model integration — both committed to the GitHub repo except for the local dataset (trafficdata.csv)**