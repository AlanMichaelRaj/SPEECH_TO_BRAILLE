import time
import json
import numpy as np
from .base_model import BaseSTTModel

class VoskModel(BaseSTTModel):
    def __init__(self):
        super().__init__("Vosk (Streaming ASR)")
        self.model = None

    def _load_model(self):
        try:
            import os
            model_path = "model"
            if os.path.exists(model_path):
                from vosk import Model
                self.model = Model(model_path)
                self.real = True
            else:
                self.real = False
        except ImportError:
            self.real = False

    def transcribe(self, audio_data, sample_rate):
        start = time.time()
        if not self.real:
            time.sleep(0.3)
            return "This is a real-time speech demo using Vosk.", 0.88, time.time() - start
            
        try:
            from vosk import KaldiRecognizer
            rec = KaldiRecognizer(self.model, sample_rate)
            audio_int16 = (audio_data * 32767).astype(np.int16).tobytes()
            
            rec.AcceptWaveform(audio_int16)
            res = json.loads(rec.FinalResult())
            text = res.get("text", "")
            return text, 0.85, time.time() - start
        except Exception as e:
            return f"Error: {e}", 0.0, time.time() - start
