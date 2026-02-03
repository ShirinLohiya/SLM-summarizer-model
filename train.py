import os
import torch
from transformers import T5ForConditionalGeneration, T5Tokenizer, Trainer, TrainingArguments
from datasets import Dataset
import nltk
from model import ShortSumModel

# Download necessary NLTK data
nltk.download('punkt')

def prepare_dataset(document_path, teacher_model_name="facebook/bart-large-cnn"):
    """
    Creates a training dataset from a document.
    Uses a teacher model to generate high-quality short summaries.
    """
    print(f"Loading document from {document_path}...")
    with open(document_path, 'r', encoding='utf-8') as f:
        text = f.read()

    # Split text into chunks (e.g., paragraphs or sentences)
    sentences = nltk.sent_tokenize(text)
    chunks = []
    chunk_size = 5 # sentences per chunk
    for i in range(0, len(sentences), chunk_size):
        chunks.append(" ".join(sentences[i:i + chunk_size]))

    print(f"Split document into {len(chunks)} chunks.")
    
    # Load teacher model for pseudo-labeling
    print("Loading teacher model for pseudo-labeling...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    teacher_tokenizer = T5Tokenizer.from_pretrained("t5-base")
    teacher_model = T5ForConditionalGeneration.from_pretrained("t5-base").to(device)

    data = {"input_text": [], "target_text": []}
    
    print("Generating pseudo-labels (summaries)...")
    for chunk in chunks:
        # Generate a VERY short summary
        inputs = teacher_tokenizer.encode("summarize: " + chunk, return_tensors="pt", max_length=512, truncation=True).to(device)
        # We force the teacher to be brief
        outputs = teacher_model.generate(inputs, max_length=20, min_length=5, length_penalty=1.0)
        summary = teacher_tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        data["input_text"].append("summarize: " + chunk)
        data["target_text"].append(summary)

    return Dataset.from_dict(data)

def train_model(document_path, output_dir="./trained_slm"):
    dataset = prepare_dataset(document_path)
    
    model_name = "t5-small"
    tokenizer = T5Tokenizer.from_pretrained(model_name)
    model = T5ForConditionalGeneration.from_pretrained(model_name)

    def tokenize_function(examples):
        model_inputs = tokenizer(examples["input_text"], max_length=512, truncation=True, padding="max_length")
        with tokenizer.as_target_tokenizer():
            labels = tokenizer(examples["target_text"], max_length=20, truncation=True, padding="max_length")
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    tokenized_dataset = dataset.map(tokenize_function, batched=True)

    training_args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=4,
        num_train_epochs=3,
        save_steps=100,
        save_total_limit=2,
        logging_steps=10,
        learning_rate=5e-5,
        weight_decay=0.01,
        push_to_hub=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
    )

    print("Starting training...")
    trainer.train()
    
    # Save the final model
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"Training complete. Model saved to {output_dir}")

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        # Create a dummy file if not provided
        with open("sample_doc.txt", "w") as f:
            f.write("Artificial intelligence (AI) is intelligence demonstrated by machines, as opposed to the natural intelligence displayed by animals including humans. AI research has been defined as the field of study of intelligent agents, which refers to any system that perceives its environment and takes actions that maximize its chance of achieving its goals. The various sub-fields of AI research are centered around particular goals and the use of particular tools. The traditional goals of AI research include reasoning, knowledge representation, planning, learning, natural language processing, perception, and the ability to move and manipulate objects. General intelligence (the ability to solve any arbitrary problem) is among the field's long-term goals.")
        doc_path = "sample_doc.txt"
    else:
        doc_path = sys.argv[1]
    
    train_model(doc_path)
