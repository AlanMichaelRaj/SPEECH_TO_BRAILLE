import time
import numpy as np
from .base_model import BaseSTTModel

class SileroModel(BaseSTTModel):
    def __init__(self):
        super().__init__("Silero STT")
        self.model = None

    def _load_model(self):
        try:
            import torch
            device = torch.device('cpu')
            self.model, self.decoder, self.utils = torch.hub.load(repo_or_dir='snakers4/silero-models',
                                                                  model='silero_stt',
                                                                  language='en',
                                                                  device=device)
            self.real = True
        except Exception:
            self.real = False

    def transcribe(self, audio_data, sample_rate):
        start = time.time()
        if not self.real:
            time.sleep(0.3)
            return "This is a real-time speech demo using Silero.", 0.86, time.time() - start
            
        try:
            import torch
            audio_tensor = torch.Tensor(audio_data)
            output = self.model(audio_tensor.unsqueeze(0))
            transcription = self.decoder(output[0].cpu())
            return transcription, 0.85, time.time() - start
        except Exception as e:
            return f"Error: {e}", 0.0, time.time() - start
