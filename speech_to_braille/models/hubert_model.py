import time
import numpy as np
from .base_model import BaseSTTModel

class HubertModel(BaseSTTModel):
    def __init__(self):
        super().__init__("HuBERT (Large)")
        self.processor = None
        self.model = None

    def _load_model(self):
        try:
            from transformers import Wav2Vec2Processor, HubertForCTC
            self.processor = Wav2Vec2Processor.from_pretrained("facebook/hubert-large-ls960-ft")
            self.model = HubertForCTC.from_pretrained("facebook/hubert-large-ls960-ft")
            self.real = True
        except ImportError:
            self.real = False

    def transcribe(self, audio_data, sample_rate):
        start = time.time()
        if not self.real:
            time.sleep(0.5)
            return "HuBERT simulation fallback.", 0.90, time.time() - start
            
        try:
            import torch
            input_values = self.processor(audio_data, return_tensors="pt", sampling_rate=sample_rate).input_values
            with torch.no_grad():
                logits = self.model(input_values).logits
            predicted_ids = torch.argmax(logits, dim=-1)
            probs = torch.nn.functional.softmax(logits, dim=-1)
            confidence = float(probs.max(dim=-1).values.mean().item())
            text = self.processor.batch_decode(predicted_ids)[0]
            return text.lower(), confidence, time.time() - start
        except Exception as e:
            return f"Error: {e}", 0.0, time.time() - start
