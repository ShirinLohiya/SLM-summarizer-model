import torch
from transformers import T5ForConditionalGeneration, T5Tokenizer

class ShortSumModel:
    def __init__(self, model_name="t5-small"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = T5Tokenizer.from_pretrained(model_name)
        self.model = T5ForConditionalGeneration.from_pretrained(model_name).to(self.device)

    def summarize(self, text):
        inputs = self.tokenizer.encode("summarize: " + text, return_tensors="pt", max_length=1024, truncation=True).to(self.device)
        summary_ids = self.model.generate(
            inputs, 
            max_length=150, 
            min_length=40, 
            length_penalty=2.0, 
            num_beams=4, 
            early_stopping=True
        )
        return self.tokenizer.decode(summary_ids[0], skip_special_tokens=True)

    def save(self, path):
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)

    @classmethod
    def load(cls, path):
        obj = cls.__new__(cls)
        obj.device = "cuda" if torch.cuda.is_available() else "cpu"
        obj.tokenizer = T5Tokenizer.from_pretrained(path)
        obj.model = T5ForConditionalGeneration.from_pretrained(path).to(obj.device)
        return obj
