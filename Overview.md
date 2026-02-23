## **Building Native LLM Foundations: 6-Session Workshop Series**
**Presenter:** Rahimanuddin Shaik  
**Audience:** 2nd-4th year CSE, AI/ML, ECE students at IIIT RGUKT Nuzvid

---

### **SESSION 1: Foundations - From Words to Vectors**
**Theory Session (2 hours)**

*Learning Objectives:* Understand the fundamental building blocks of language models

**Topics:**
- The LLM landscape: What are we building and why?
- Text preprocessing pipeline: tokenization, cleaning, normalization
- Word embeddings: Word2Vec, GloVe intuition
- Introduction to transformer architecture (high-level)
- The data pipeline: collecting, cleaning, preparing training data

**Hands-on Session (3 hours)**

*Projects:*
1. Build a custom tokenizer from scratch (BPE algorithm)
2. Train Word2Vec embeddings on a small corpus (Wikipedia subset)
3. Visualize embeddings using t-SNE/PCA
4. Create a text preprocessing pipeline

*Deliverable:* Working tokenizer + embedding visualization

**Pre-session Setup:**
- Python 3.8+, PyTorch, NumPy, pandas, matplotlib, sklearn
- Download small text corpus (50MB Wikipedia dump)

---

### **SESSION 2: Attention Mechanism - The Heart of Transformers**
**Theory Session (2 hours)**

*Learning Objectives:* Deep dive into self-attention and multi-head attention

**Topics:**
- Problems with RNNs and LSTMs
- Attention mechanism intuition (queries, keys, values)
- Scaled dot-product attention mathematics
- Multi-head attention: why parallel attention matters
- Position encoding: giving models a sense of order
- Attention visualization and interpretation

**Hands-on Session (3 hours)**

*Projects:*
1. Implement single-head attention from scratch (NumPy only)
2. Build multi-head attention layer in PyTorch
3. Experiment with different position encoding schemes
4. Visualize attention patterns on sample sentences
5. Compare attention weights for different sentence structures

*Deliverable:* Functioning multi-head attention module with visualization

---

### **SESSION 3: Building the Transformer Block**
**Theory Session (2 hours)**

*Learning Objectives:* Assemble complete transformer encoder/decoder blocks

**Topics:**
- Transformer architecture deep dive
- Layer normalization vs batch normalization
- Feed-forward networks in transformers
- Residual connections: why they matter
- Encoder-only vs decoder-only vs encoder-decoder models
- GPT architecture focus (decoder-only for language generation)

**Hands-on Session (3 hours)**

*Projects:*
1. Build a complete transformer encoder block
2. Build a decoder block with masked attention
3. Stack multiple blocks to create a small model
4. Implement layer normalization and residual connections
5. Test forward pass with sample data

*Deliverable:* 6-layer mini-transformer (≈10M parameters)

---

### **SESSION 4: Training Your First LLM**
**Theory Session (2 hours)**

*Learning Objectives:* Understand training dynamics and optimization

**Topics:**
- Language modeling objective: next-token prediction
- Loss functions for language models (cross-entropy)
- Optimization algorithms: Adam, AdamW, learning rate schedules
- Training at scale: gradient accumulation, mixed precision (theory)
- Monitoring training: perplexity, loss curves, learning rate scheduling
- CPU training strategies and limitations
- Efficient training techniques for resource-constrained environments

**Hands-on Session (3 hours)**

*Projects:*
1. Prepare training dataset (small story corpus or code dataset)
2. Implement training loop with gradient accumulation
3. Train mini-LLM on CPU (target: 5-10M parameters)
4. Implement checkpointing and resume training
5. Monitor and visualize training metrics
6. Generate first text samples (even if not perfect)

*Deliverable:* Trained mini-LLM checkpoint with training logs

**Note for students:** Training will be slow on CPU. We'll train a small model overnight or use pre-computed checkpoints for next session.

---

### **SESSION 5: Inference, Sampling & Model Behavior**
**Theory Session (2 hours)**

*Learning Objectives:* Master text generation and model control

**Topics:**
- Inference mechanics: autoregressive generation
- Sampling strategies: greedy, beam search, top-k, top-p (nucleus), temperature
- Controlling generation: repetition penalty, length penalty
- Prompt engineering fundamentals
- Model evaluation: perplexity, BLEU, ROUGE (brief)
- Understanding model failures and biases

**Hands-on Session (3 hours)**

*Projects:*
1. Implement different sampling strategies
2. Build an interactive text generation interface
3. Experiment with temperature and top-p parameters
4. Compare generation quality across strategies
5. Create a simple prompt template system
6. Test model on various tasks (story completion, Q&A, code)

*Deliverable:* Interactive chatbot/text generator with your trained model

---

### **SESSION 6: Practical Deployment & Real-World Applications**
**Theory Session (2 hours)**

*Learning Objectives:* Bridge theory to production-ready systems

**Topics:**
- Model compression: quantization, pruning (CPU-friendly inference)
- GGUF format and llama.cpp for efficient CPU inference
- Model hosting options: local, HuggingFace, cloud APIs
- Building applications: RAG (Retrieval Augmented Generation) basics
- Fine-tuning vs prompt engineering vs RAG
- Ethical considerations: bias, safety, responsible deployment
- Career paths and next steps in LLM engineering

**Hands-on Session (3 hours)**

*Projects:*
1. Quantize your model to INT8 for faster CPU inference
2. Export model to GGUF format
3. Build a simple RAG system using your model
4. Create a domain-specific chatbot (e.g., campus FAQ bot)
5. Deploy via Gradio/Streamlit web interface
6. Document your model: model card, usage guide

*Final Deliverable:* Deployed application with your custom LLM + complete documentation

---

## **Overall Learning Trajectory**

**Progressive Complexity:**
- Sessions 1-2: Building blocks (embeddings → attention)
- Sessions 3-4: Assembly and training (transformer → trained model)
- Sessions 5-6: Applications and deployment (inference → production)

**Key Differentiators for Mixed Ability:**
- **Beginners:** Follow along with guided notebooks, focus on understanding concepts
- **Advanced students:** Extended challenges (implement from paper, optimize code, experiment with architectures)
- **All students:** Everyone builds the same core model but at their own depth

---

## **Resource Requirements (Optimized for CPU)**

**Software Stack:**
- Python 3.8+, PyTorch (CPU), NumPy, pandas, matplotlib, seaborn
- HuggingFace Transformers (for reference), Gradio/Streamlit
- Optional: llama.cpp, GGUF tools

**Dataset Recommendations (CPU-friendly):**
- TinyStories dataset (50MB-500MB)
- Small Wikipedia subset
- Programming code snippets (The Stack subset)
- Total: <2GB storage per student

**Model Scale (CPU-feasible):**
- Target: 5-20M parameters
- Context length: 256-512 tokens
- Vocabulary: 8K-16K tokens
- Training time: 6-12 hours on modern CPU with gradient accumulation

---

## **Support Materials to Provide**

**Before Session 1:**
1. Setup guide with all installation instructions
2. Pre-reading: "Attention Is All You Need" paper (with annotations)
3. Python/PyTorch refresher notebook

**Throughout Series:**
1. Starter code notebooks with TODOs for hands-on
2. Complete reference implementations (for those who get stuck)
3. "Challenge problems" document for advanced students
4. Debugging guide for common errors

**Post-Series:**
1. Complete codebase on GitHub
2. Recorded sessions (if possible)
3. Next steps guide: papers to read, projects to try
4. Alumni network for continued learning

---

## **Assessment & Milestones**

**Session Checkpoints:**
- Each hands-on should produce working code
- Students commit to personal GitHub repos
- Peer code review in final session

**Final Project Options (choose one):**
1. Extend model with novel architecture modification
2. Fine-tune on domain-specific task (legal, medical, Telugu language)
3. Build complete application using the trained model
4. Write technical blog post explaining architecture

---

## **Tips for Success with This Audience**

1. **Bridge the gap:** Start each theory session connecting to familiar concepts (RNNs for CSE, signal processing for ECE)

2. **Pair programming:** Mix experienced and beginner students during hands-on

3. **Checkpoint strategy:** Provide pre-trained checkpoints at each stage so no one falls behind due to CPU constraints

4. **Real-world motivation:** Show applications relevant to India/Andhra Pradesh (multilingual models, local language processing)

5. **Encourage questions:** Create a Discord/Slack channel for between-session support

6. **Celebrate small wins:** First successful attention calculation, first generated sentence, first deployed app
