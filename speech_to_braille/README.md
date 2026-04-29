# AI Speech-to-Braille Conversion System

A complete, real-time AI-powered Speech-to-Braille System featuring a Hybrid Model Comparison Dashboard across 6 state-of-the-art ASR models.

## Features
- **Real-Time Processing**: Uses Streamlit's new `audio_input` for microphone streaming and conversion.
- **6 Optimized ASR Models**: Integrated modules for Whisper (Tiny), Wav2Vec 2.0, Vosk, Google STT, Coqui STT, and Silero.
- **Hybrid AI Engine**: Combines the output of two models using Majority Voting, Confidence Selection, or Rule-Based Fusion.
- **Dashboard & Evaluation**: Computes 20 metrics spanning Accuracy, Performance, Braille quality, and Robustness with interactive Radar and Bar Charts.
- **Braille Conversion**: Custom Grade-1 Braille Unicode conversion module.

## Setup Instructions

1. **Install Dependencies**
   It's recommended to use a virtual environment:
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the Application**
   ```bash
   streamlit run app.py
   ```
   
3. **Model Weights Note**
   - **Vosk/Coqui**: The code expects a local `model` directory or `model.tflite` respectively. If not found, the system gracefully falls back to simulated offline demonstrations so the app remains crash-free during an event or live demo.
   - **Whisper/Wav2Vec/Silero**: Models will automatically download their weightings from HuggingFace / Torch Hub upon first execution.

## Testing Data
To evaluate the system, upload diverse audio files (.wav):
- Clean speech in a quiet room
- Noisy environmental speech
- Fast-paced and accented recordings

## Output Forms
Use the "Download CSV" and "Download Script" buttons in the UI to keep records of metric benchmarks and braille outputs.
