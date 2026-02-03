# 🤖 ShortSum SLM: Minimalist Document Summarizer

This project creates a **Small Language Model (SLM)** based on T5-small that "trains itself" on your documents to produce the most concise summaries possible.

## ✨ Features
- **Self-Training**: Feed it a document, and it uses a teacher-student distillation process to learn how to summarize that specific context.
- **User-Defined Logic**: Uses your preferred T5 configuration (`max_length=150`, `min_length=40`, `length_penalty=2.0`).
- **Small Footprint**: Based on `t5-small` (~60M parameters), it runs efficiently on most modern CPUs.
- **Streamlit Interface**: A full-featured dashboard (no Gradio requirement).

## 🚀 Getting Started

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the UI (Recommended)
```bash
streamlit run app.py
```

### 3. CLI Training
If you prefer the command line:
```bash
python train.py your_document.txt
```

### 4. CLI Summarization
```bash
python summarize.py "Your long text here" ./trained_model
```

## 🧠 How it works
1. **Teacher Model**: A larger model (`T5-base`) reads your document chunks and creates high-quality summaries.
2. **Distillation**: The `T5-small` model is fine-tuned to replicate the teacher's summaries but with even stricter length constraints.
3. **Optimized Decoding**: During inference, the model uses beam search with a high length penalty to prioritize brevity without losing core meaning.
