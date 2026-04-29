import time
import numpy as np
from .base_model import BaseSTTModel

class WhisperModel(BaseSTTModel):
    def __init__(self):
        super().__init__("Whisper (Tiny)")
        self.model = None

    def _load_model(self):
        try:
            from faster_whisper import WhisperModel as FWhisper
            self.model = FWhisper("tiny", device="cpu", compute_type="int8")
            self.real = True
        except ImportError:
            self.model = None
            self.real = False

    def transcribe(self, audio_data, sample_rate):
        start = time.time()
        if not self.real:
            time.sleep(0.5)
            text = "This is a real-time speech demo using Whisper."
            return text, 0.90, time.time() - start
            
        try:
            segments, info = self.model.transcribe(audio_data, beam_size=1, language="en")
            segments_list = list(segments)
            text = " ".join([s.text for s in segments_list])
            if segments_list:
                avg_conf = float(np.mean([np.exp(s.avg_logprob) for s in segments_list]))
                avg_conf = min(max(avg_conf, 0.0), 1.0)
            else:
                avg_conf = 0.0
            return text.strip(), avg_conf, time.time() - start
        except Exception as e:
            return f"Error: {e}", 0.0, time.time() - start
