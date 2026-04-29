import sys
import os

# Add the project directory to sys.path to import models
sys.path.append(os.getcwd())
sys.path.append(os.path.join(os.getcwd(), 'speech_to_braille'))

try:
    from speech_to_braille.models import (
        WhisperModel, Wav2VecModel, DistilWhisperModel, 
        GoogleModel, HubertModel, SpeechT5Model
    )
except ImportError as e:
    print(f"Import Error: {e}")
    sys.exit(1)

models = {
    "Whisper (Tiny)": WhisperModel(),
    "Wav2Vec 2.0": Wav2VecModel(),
    "Distil-Whisper": DistilWhisperModel(),
    "Google API": GoogleModel(),
    "HuBERT (Large)": HubertModel(),
    "SpeechT5 ASR": SpeechT5Model()
}

print("=== ASR Model Diagnostic Report ===")
print(f"{'Model Name':<20} | {'Status':<10} | {'Load Time':<10}")
print("-" * 45)

for name, model in models.items():
    try:
        model.load()
        # Check 'real' attribute if it exists, otherwise check internal state
        is_real = getattr(model, 'real', False)
        status = "REAL" if is_real else "SIMULATED"
        print(f"{name:<20} | {status:<10} | {model.load_time:.2f}s")
    except Exception as e:
        print(f"{name:<20} | ERROR      | {str(e)[:20]}...")

print("-" * 45)
print("Note: 'REAL' means the actual AI model weights are loaded and ready.")
print("'SIMULATED' means a demo fallback is active (likely missing dependencies).")
