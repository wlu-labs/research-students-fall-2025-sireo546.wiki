
This week, I focused on improving the consistency of quantization across devices.
I added automatic backend detection using:

if platform.machine() == "arm64":
    torch.backends.quantized.engine = "qnnpack"
else:
    torch.backends.quantized.engine = "fbgemm"

This ensured my script would run both locally (Mac ARM) and on Béluga (x86).

I retrained the QAT model with fake quantization layers and ran 8 epochs to test convergence:

Epoch 1: loss = 1.0727
Epoch 2: loss = 1.0567
Epoch 3: loss = 1.0412
Epoch 4: loss = 1.0260
Epoch 5: loss = 1.0112
Epoch 6: loss = 0.9968
Epoch 7: loss = 0.9828
Epoch 8: loss = 0.9691


This confirmed QAT training worked properly.
After training, I printed out the quantized model summary:

QAT → Acc: 29.70% | Latency: 0.21 ms | Size: 0.01 MB
GPTQ → Acc: 63.33% | Latency: 0.12 ms | Size: 0.00 MB


I also updated my latency function to use:

return (time.time() - start) / len(data) * 1000  # milliseconds per sample


This gave me more readable timing results compared to earlier runs that were rounding to 0.