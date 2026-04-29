import time
import numpy as np
from .base_model import BaseSTTModel

class DistilWhisperModel(BaseSTTModel):
    def __init__(self):
        super().__init__("Distil-Whisper")
        self.pipe = None

    def _load_model(self):
        try:
            from transformers import pipeline
            self.pipe = pipeline("automatic-speech-recognition", model="distil-whisper/distil-small.en")
            self.real = True
        except ImportError:
            self.real = False

    def transcribe(self, audio_data, sample_rate):
        start = time.time()
        if not self.real:
            time.sleep(0.5)
            return "Distil-Whisper simulation fallback.", 0.90, time.time() - start
            
        try:
            # Pipeline accepts dict with raw numpy and sampling rate
            result = self.pipe({"raw": audio_data, "sampling_rate": sample_rate})
            return result["text"].strip(), 0.97, time.time() - start
        except Exception as e:
            return f"Error: {e}", 0.0, time.time() - start
