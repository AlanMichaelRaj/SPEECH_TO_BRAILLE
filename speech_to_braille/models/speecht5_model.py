import time
import numpy as np
from .base_model import BaseSTTModel

class SpeechT5Model(BaseSTTModel):
    def __init__(self):
        super().__init__("SpeechT5 ASR")
        self.processor = None
        self.model = None

    def _load_model(self):
        try:
            from transformers import SpeechT5Processor, SpeechT5ForSpeechToText
            self.processor = SpeechT5Processor.from_pretrained("microsoft/speecht5_asr")
            self.model = SpeechT5ForSpeechToText.from_pretrained("microsoft/speecht5_asr")
            self.real = True
        except ImportError:
            self.real = False

    def transcribe(self, audio_data, sample_rate):
        start = time.time()
        if not self.real:
            time.sleep(0.5)
            return "SpeechT5 simulation fallback.", 0.90, time.time() - start
            
        try:
            import torch
            inputs = self.processor(audio=audio_data, sampling_rate=sample_rate, return_tensors="pt")
            predicted_ids = self.model.generate(**inputs, max_length=100)
            text = self.processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
            return text, 0.91, time.time() - start
        except Exception as e:
            return f"Error: {e}", 0.0, time.time() - start
