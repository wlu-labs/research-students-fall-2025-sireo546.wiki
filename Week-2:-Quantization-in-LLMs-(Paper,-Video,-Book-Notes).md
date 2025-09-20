# Week 2: Quantization and LLM Foundations

This week’s focus was on **quantization techniques for large language models** and a deeper look into the **foundations of LLMs**.  
I explored three main sources: the *LLM-QAT paper*, a *YouTube crash course on quantization*, and *Chapter 1 of the LLM Book (Build a Large Language Model from Scratch)*.

---

## 1. Paper: LLM-QAT – Data-Free Quantization Aware Training

### Overview
LLM-QAT focuses on making large language models smaller and faster by quantizing weights, activations, and KV caches into a few bits. This saves memory and computation while keeping model quality high. Unlike other methods, it does not need access to the original training data.

The key idea is **Quantization-Aware Training (QAT)**, where the model learns to operate under quantization during training or fine-tuning.

---

### Data-Free Knowledge Distillation (DFKD)
- A **teacher model** (full-precision LLaMA-7B) generates ~100,000 synthetic samples, up to 2,048 tokens long.  
- A **hybrid sampling strategy** is used:  
  - First 3–5 tokens → always pick the most likely token (for stability).  
  - Remaining tokens → sample stochastically (for diversity).  
- The synthetic dataset is then used to train a smaller **student model** to imitate the teacher.

---

### Why Symmetric Quantization Without Clipping?
- LLMs have extreme outliers in weights/activations.  
- Clipping these values creates high perplexity and unrecoverable information loss.  
- Instead, they use **symmetric MinMax scaling** with no clipping, which preserved distributions best in tests.  

---

### Quantization Details
- **Weights (W):**  
  - Per-channel symmetric MinMax.  
  - Each channel gets its own scale.  
  - Keeps outliers but compresses into fewer bits.  

- **Activations (A):**  
  - Per-token symmetric MinMax.  
  - A fresh scale is calculated for each token’s activations.  

- **KV-Cache (K/V):**  
  - Stores attention memory.  
  - Quantized during training so the model adapts to smaller numbers.  
  - Uses per-token scaling for efficient storage.  

**Analogy:**  
- Weights = photo albums (each album compressed separately).  
- Activations = photos being edited (compressed per photo).  
- KV-cache = recently used thumbnails (compressed carefully since reused often).  

---

### Training Setup
- **Distillation:** logit distillation (student matches teacher probabilities).  
- **Optimizer:** AdamW.  
- **Learning rate:** 0.00002.  
- **Batch size:** 1 per GPU.  
- **Schedule:** cosine decay.  
- **Hardware:** single machine with 8× A100 80GB GPUs.  

---

### Evaluation
- **Zero-shot tasks:** BoolQ, PIQA, SIQA, HellaSwag, WinoGrande, ARC (easy & hard), OpenBookQA.  
- **Language modeling:** C4, WikiText-2.  
- **Few-shot tasks:** MMLU, TriviaQA.  
- **Efficiency metric:** OPs = MACs × weight bits × activation bits at sequence length 2,048.  

---

### Conclusion
By combining **data-free knowledge distillation** with **quantization-aware training**, the authors showed that LLMs can be compressed into efficient, accurate, smaller models without using original datasets.  

---

## 2. Video: LLM Quantization Crash Course (YouTube)

This video explained the fundamentals of quantization in a simple way.  

### Why Quantization?
- Not everyone has racks of GPUs like T4s or L4s.  
- Quantization shrinks model size and speeds up computation.  
- Floating-point values can be converted into lower-precision integers.  

**Advantages:**  
- Less computational overhead.  
- Faster inference.  
- Lower energy use.  

---

### Common Techniques
- **Post-Training Quantization (PTQ):** quantize after training. Easy, but can lose accuracy.  
- **Quantization-Aware Training (QAT):** quantization is integrated into training. Used by groups like OpenAI and Meta.  
- **Dynamic Quantization:** weights quantized ahead of time, activations quantized on the fly. Balances performance and flexibility.  

---

### Example
The video showed a small neural network to illustrate how numbers can be reduced in precision while still allowing the model to work effectively.  

---

## 3. Book: Build a Large Language Model (From Scratch) – Chapter 1

### What Are Large Language Models?
- LLMs are deep neural networks trained on massive text datasets.  
- Earlier models failed at detailed instructions and context.  
- Modern LLMs succeed thanks to transformers and data scale.  
- They now handle many tasks like translation, sentiment analysis, and Q&A.  

---

### Machine Learning vs Deep Learning
- **Machine learning:** relies on human-designed features (e.g., “prize,” “win” in spam filters).  
- **Deep learning:** extracts features automatically through deep neural networks.  
- Deep learning removes the need for manual feature engineering.  

---

### Why “Large”?
- Refers to both the number of **parameters** (billions) and the **dataset size**.  
- Parameters are weights that get optimized to predict the next word.  

---

### Pretraining and Finetuning
- **Pretraining:** train on massive, diverse text (e.g., GPT-3).  
- **Finetuning:** adapt to a narrower task or domain.  
  - Instruction finetuning: query–response pairs.  
  - Classification finetuning: labeled examples.  
- Domain-specific models (like BloombergGPT) can beat general ones.  

---

### Transformer Architecture
- Two key parts:  
  - **Encoder:** processes input into representations.  
  - **Decoder:** generates output from those representations.  
- Core mechanism: **self-attention** → allows the model to weigh relationships between tokens.  
- Enables long-range context handling.  

---

### Transformer Variants
- **BERT:** encoder-only, predicts missing words.  
- **GPT:** decoder-only, generates sequences.  
- Both expand on the original *Attention Is All You Need* (2017) transformer design.  

---

### Transformers vs LLMs
- Most LLMs use transformers, but:  
  - Transformers also power computer vision.  
  - Some LLMs use recurrent or convolutional networks instead for efficiency.  

---

### Tokens
- LLMs process text in **tokens** (words, subwords, punctuation).  
- Tokenization = breaking text into these units.  

---

### Open Source and Building Models
- Many pretrained LLMs are open-source and can be reused.  
- Book highlights building educational models on consumer hardware.  
- Covers pretraining code and later reusing pretrained weights for finetuning.  

---

## Reflection
This week gave me three different perspectives:  
- **The LLM-QAT paper** → showed how quantization-aware training and knowledge distillation can shrink large models while preserving accuracy.  
- **The crash course video** → simplified quantization basics and compared common techniques (PTQ, QAT, Dynamic).  
- **The LLM book (Chapter 1)** → provided a foundational overview of how LLMs work, why transformers are important, and how pretraining/finetuning fit into the process.  

Together, these sources helped me connect **practical optimization methods** with **theoretical foundations**. I now have a clearer sense of *what makes LLMs powerful* and *how quantization can make them efficient in real-world use*.
