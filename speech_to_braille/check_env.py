# -*- coding: utf-8 -*-
import sys, os

print("=== Environment Diagnostic ===")
print("Python: " + sys.version)
print("CWD: " + os.getcwd())
print()

checks = {}

def try_import(name, import_stmt):
    try:
        exec(import_stmt, {"checks": checks})
        if name not in checks:
            checks[name] = "OK"
    except Exception as e:
        checks[name] = "FAIL: " + str(e)

try_import("faster_whisper", "from faster_whisper import WhisperModel")
try_import("transformers",   "import transformers; checks['transformers'] = 'OK v' + transformers.__version__")
try_import("torch",          "import torch; checks['torch'] = 'OK v' + torch.__version__")
try_import("torchaudio",     "import torchaudio; checks['torchaudio'] = 'OK v' + torchaudio.__version__")
try_import("speech_recognition", "import speech_recognition; checks['speech_recognition'] = 'OK v' + speech_recognition.__version__")
try_import("vosk",           "from vosk import Model, KaldiRecognizer")
try_import("soundfile",      "import soundfile")
try_import("numpy",          "import numpy; checks['numpy'] = 'OK v' + numpy.__version__")
try_import("streamlit",      "import streamlit; checks['streamlit'] = 'OK v' + streamlit.__version__")

print("=== Package Status ===")
for k, v in checks.items():
    status = "[OK]" if v.startswith("OK") else "[FAIL]"
    print("  " + status + " " + k + ": " + v)

print()
print("=== Vosk Model Directory ===")
model_path = os.path.join(os.getcwd(), "model")
if os.path.exists(model_path):
    print("  EXISTS: " + model_path)
    try:
        print("  Contents: " + str(os.listdir(model_path)[:5]))
    except Exception as e:
        print("  Error listing: " + str(e))
else:
    print("  MISSING: " + model_path)
    print("  NOTE: Vosk requires a model folder. Download from https://alphacephei.com/vosk/models")

print()
print("=== Quick Model Load Test ===")
print("  (Skipping heavy models like Wav2Vec/HuBERT/SpeechT5 to avoid long download)")
print()

sys.path.insert(0, os.getcwd())

# Test Whisper (fast, ~40MB)
print("--- Whisper (Tiny) ---")
try:
    from models.whisper_model import WhisperModel
    m = WhisperModel()
    m.load()
    is_real = getattr(m, 'real', False)
    print("  Status: " + ("REAL (faster-whisper loaded)" if is_real else "SIMULATED (faster-whisper missing)"))
    print("  Load time: " + str(round(m.load_time, 2)) + "s")
except Exception as e:
    print("  ERROR: " + str(e))

# Test Google API (no download needed)
print()
print("--- Google API ---")
try:
    from models.google_model import GoogleModel
    m = GoogleModel()
    m.load()
    is_real = getattr(m, 'real', False)
    print("  Status: " + ("REAL (SpeechRecognition loaded)" if is_real else "SIMULATED (SpeechRecognition missing)"))
    print("  Load time: " + str(round(m.load_time, 2)) + "s")
except Exception as e:
    print("  ERROR: " + str(e))

# Test Vosk (needs local model dir)
print()
print("--- Vosk ---")
try:
    from models.vosk_model import VoskModel
    m = VoskModel()
    m.load()
    is_real = getattr(m, 'real', False)
    print("  Status: " + ("REAL (Vosk model dir found)" if is_real else "SIMULATED (model/ dir missing or vosk not installed)"))
    print("  Load time: " + str(round(m.load_time, 2)) + "s")
except Exception as e:
    print("  ERROR: " + str(e))

print()
print("--- DistilWhisper (will try HuggingFace pipeline) ---")
try:
    from models.distil_whisper_model import DistilWhisperModel
    m = DistilWhisperModel()
    m.load()
    is_real = getattr(m, 'real', False)
    print("  Status: " + ("REAL (pipeline loaded)" if is_real else "SIMULATED (transformers import failed)"))
    print("  Load time: " + str(round(m.load_time, 2)) + "s")
except Exception as e:
    print("  ERROR: " + str(e))

print()
print("=== Summary ===")
print("  Whisper (Tiny)  -> Uses faster-whisper, downloads ~40MB on first run")
print("  Wav2Vec 2.0     -> Uses HuggingFace, downloads ~377MB on first run")
print("  Distil-Whisper  -> Uses HuggingFace pipeline, downloads ~166MB on first run")
print("  Google API      -> Uses SpeechRecognition + internet, no download needed")
print("  HuBERT (Large)  -> Uses HuggingFace, downloads ~1.2GB on first run")
print("  SpeechT5 ASR    -> Uses HuggingFace, downloads ~300MB on first run")
print("  Vosk            -> Needs manual model download to ./model/")
print()
print("  All models fall back to simulated output if deps/models are missing.")
