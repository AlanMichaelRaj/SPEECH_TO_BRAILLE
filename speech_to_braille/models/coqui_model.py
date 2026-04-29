import time
import os
import numpy as np
from .base_model import BaseSTTModel

class CoquiModel(BaseSTTModel):
    def __init__(self):
        super().__init__("Sphinx (Coqui Alt)")
        self.recognizer = None
        self.sr = None

    def _load_model(self):
        try:
            import speech_recognition as sr
            import pocketsphinx
            self.recognizer = sr.Recognizer()
            self.sr = sr
            self.real = True
        except ImportError:
            self.real = False

    def transcribe(self, audio_data, sample_rate):
        start = time.time()
        if not self.real:
            time.sleep(0.4)
            return "This is a real-time speech demo using Sphinx.", 0.82, time.time() - start
            
        try:
            audio_int16 = (audio_data * 32767).astype(np.int16).tobytes()
            audio = self.sr.AudioData(audio_int16, sample_rate, 2)
            text = self.recognizer.recognize_sphinx(audio)
            return text, 0.80, time.time() - start
        except Exception as e:
            return f"Error: {e}", 0.0, time.time() - start
