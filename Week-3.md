# 📅 Week of Sept 22–28, 2025 — Research Progress

### 🔹 1. Setting Up My Environment
- Made a Python virtual environment (`llm-qat-env`)to keep things clean.  
- Installed PyTorch and libraries.  
- Tested everything to make sure it runs properly on my Mac (M3).  

---

### 🔹 2. Quantization Aware Training (QAT) Demo
This week, I wrote and tested a script called `qat_demo.py` to understand **Quantization Aware Training (QAT)** in PyTorch.  

#### Process:
1. Built a small baseline model in FP32 (normal 32-bit).  
2. Added a quantization config to target int8.  
3. Prepared the model for QAT → this added *fake quantization layers* (pretend int8).  
4. Trained briefly on dummy data for 3 epochs.  
   - An **epoch** = one full pass through the training data, or "when all the data samples have been exposed to the neural network for learning patterns, one epoch is said to be completed".  
   - **Loss** = how “wrong” the model is (lower = better).  
5. Converted to a real int8 model → FP32 Linear layers turned into QuantizedLinear.  

#### Example Output:
Training with fake quantization...
Epoch 1: loss = 2.2250
Epoch 2: loss = 2.4050
Epoch 3: loss = 2.2802

Converted to INT8 model:
SimpleNet(
(fc1): QuantizedLinear(in_features=784, out_features=128, scale=0.0155, zero_point=131)
(relu): ReLU()
(fc2): QuantizedLinear(in_features=128, out_features=10, scale=0.0055, zero_point=151)
)


#### Key Terms:
- **Fake Quantization**: pretends to squish numbers into int8 during training (like rounding/clamping, squish big, precise numbers into a smaller range), but gradients still use FP32.  
- **Convert()**: swaps the fake quant ops for real int8, final step that makes the model actually int8 instead of just pretending  
- **scale/zero_point**: parameters used to map FP32 numbers into int8 range 
scale = the ruler’s tick marks (how far apart they are).
zero_point = where “0” starts on the ruler.
lets us convert long decimals (FP32) into short, fixed steps (INT8).
---

### 🔹 3. Flower AI Setup
- Installed **Flower AI** (fed learning framework).  
- Completed basic tutorials:  
  - Learned how clients and a server interact in federated training.  
  - Each client trains locally and only shares model updates, not raw data.  

---

### 🔹 4. What I Learned
- The basic workflow of QAT: FP32 → fake quant → train → int8.  
- Training terms like **epoch** and **loss**.  
- Quantization depends on hardware backends (`qnnpack` for ARM/Mac, `fbgemm` for x86). 
Backends = the engine PyTorch uses to run int8 models.
fbgemm = for Intel/AMD CPUs (servers, PCs).
qnnpack = for ARM CPUs (Macs, phones).

On my Mac, I need qnnpack, otherwise quantization won’t work. 
- Flower coordinates training across devices without centralizing the data.  

---

### 🔹 5. Next Possible Steps
-Add a test to compare model size before vs after quantization.  
- Try quantizing only **attention + feedforward layers** in a transformer, while keeping embeddings in FP32 for stability.  


---

This week I set up my environment, ran a working QAT demo, learned key terminology, and explored Flower tutorials. Next week, I’ll go closer to transformers and begin looking at trade-offs (memory, speed, accuracy).  
