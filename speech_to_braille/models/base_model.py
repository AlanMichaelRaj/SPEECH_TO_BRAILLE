from abc import ABC, abstractmethod
import time

class BaseSTTModel(ABC):
    def __init__(self, name):
        self.name = name
        self.is_loaded = False
        self.load_time = 0.0
        
    def load(self):
        if self.is_loaded: return
        start = time.time()
        self._load_model()
        self.load_time = time.time() - start
        self.is_loaded = True
        
    @abstractmethod
    def _load_model(self):
        pass
        
    @abstractmethod
    def transcribe(self, audio_data, sample_rate):
        """
        Transcribe audio data (numpy array).
        Returns a tuple/dict: (transcription_text, confidence, latency)
        """
        pass
