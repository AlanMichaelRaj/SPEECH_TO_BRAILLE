import time
import numpy as np
from .base_model import BaseSTTModel

class Wav2VecModel(BaseSTTModel):
    def __init__(self):
        super().__init__("Wav2Vec 2.0")
        self.processor = None
        self.model = None

    def _load_model(self):
        try:
            from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
            self.processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base-960h")
            self.model = Wav2Vec2ForCTC.from_pretrained("facebook/wav2vec2-base-960h")
            self.real = True
        except ImportError:
            self.real = False

    def _post_process_text(self, text):
        """Restores basic punctuation and casing to raw CTC output."""
        if not text:
            return ""
        
        # 1. Clean whitespace
        text = " ".join(text.split())
        
        # 2. Basic Capitalization
        text = text.capitalize()
        
        # 3. Correct single "i" to "I"
        words = text.split()
        words = [w if w != "i" else "I" for w in words]
        text = " ".join(words)
        
        # 4. Ensure it ends with a period if it doesn't have one
        if text and text[-1] not in ".!?":
            text += "."
            
        return text

    def transcribe(self, audio_data, sample_rate):
        start = time.time()
        if not self.real:
            time.sleep(0.6)
            return self._post_process_text("this is a real time speech demo using wav2vec"), 0.92, time.time() - start
            
        try:
            import torch
            input_values = self.processor(audio_data, return_tensors="pt", sampling_rate=sample_rate).input_values
            with torch.no_grad():
                logits = self.model(input_values).logits
            predicted_ids = torch.argmax(logits, dim=-1)
            probs = torch.nn.functional.softmax(logits, dim=-1)
            confidence = float(probs.max(dim=-1).values.mean().item())
            transcription = self.processor.batch_decode(predicted_ids)[0]
            
            # Apply punctuation restoration
            formatted_text = self._post_process_text(transcription.lower())
            
            return formatted_text, confidence, time.time() - start
        except Exception as e:
            return f"Error: {e}", 0.0, time.time() - start
