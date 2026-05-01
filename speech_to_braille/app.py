import streamlit as st
import pandas as pd
import numpy as np
import time
import io
import json
import plotly.express as px
import plotly.graph_objects as go
import soundfile as sf

st.set_page_config(page_title="Speech-to-Braille AI", layout="wide", page_icon="🎙️")

# Custom CSS for Premium Design
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&family=Outfit:wght@400;600;800&display=swap');
    
    html, body, [class*="css"]  {
        font-family: 'Inter', sans-serif;
    }
    h1, h2, h3 {
        font-family: 'Outfit', sans-serif;
        color: #4facfe;
    }
    .stButton>button {
        background-image: linear-gradient(to right, #4facfe 0%, #00f2fe 100%);
        color: white;
        border: none;
        border-radius: 8px;
        transition: 0.3s;
        font-weight: 600;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 15px rgba(79, 172, 254, 0.4);
    }
    .metric-container {
        padding: 20px;
        border-radius: 12px;
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.1);
        margin-bottom: 10px;
    }
    .braille-text {
        font-size: 28px;
        letter-spacing: 2px;
        color: #e0e0e0;
        background: #2a2a2a;
        padding: 10px;
        border-radius: 8px;
        margin-top: 10px;
        font-family: monospace;
    }
    .highlight-best {
        color: #4CAF50;
        font-weight: bold;
    }
    .highlight-worst {
        color: #F44336;
    }
</style>
""", unsafe_allow_html=True)

from braille_converter import BrailleConverter
from hybrid_engine import HybridEngine
from models import WhisperModel, Wav2VecModel, Wav2VecRobustModel, DistilWhisperModel, GoogleModel, HubertModel, SpeechT5Model, VoskModel, SileroModel, CoquiModel

# Force reload to clear cache
@st.cache_resource
def load_components():
    return {
        "Whisper": WhisperModel(),
        "Wav2Vec (High-Acc)": Wav2VecModel(),
        "Wav2Vec (Robust)": Wav2VecRobustModel(),
        "Distil-Whisper": DistilWhisperModel(),
        "Google": GoogleModel(),
        "HuBERT": HubertModel(),
        "SpeechT5": SpeechT5Model(),
        "Vosk": VoskModel(),
        "Silero": SileroModel(),
        "Sphinx": CoquiModel(),
        "braille": BrailleConverter(),
    }

components = load_components()
engine = HybridEngine(components["braille"])

st.sidebar.title("🎙️ Navigation")
page = st.sidebar.radio("Go to", ["🏠 Home Page", "🤖 Hybrid Model Studio"])

def read_audio(upload_file):
    try:
        upload_file.seek(0)
        # Try soundfile first (supports wav, flac, ogg and newer mp3)
        data, samplerate = sf.read(io.BytesIO(upload_file.read()))
    except Exception:
        try:
            # Fallback to pydub for robust MP3/alternative format support
            from pydub import AudioSegment
            upload_file.seek(0)
            audio = AudioSegment.from_file(io.BytesIO(upload_file.read()))
            samplerate = audio.frame_rate
            # Normalize to float32
            data = np.array(audio.get_array_of_samples()).astype(np.float32)
            if audio.sample_width == 2:
                data /= 32768.0
            elif audio.sample_width == 1:
                data = (data - 128.0) / 128.0
            
            if audio.channels > 1:
                data = data.reshape((-1, audio.channels)).mean(axis=1)
        except Exception as e:
            st.error(f"Error reading audio file: {e}. Please ensure ffmpeg is installed for MP3 support.")
            return None, None
            
    try:
        # Convert to mono if stereo (already handled in fallback but good for sf path)
        if len(data.shape) > 1:
            data = data.mean(axis=1)
        
        # Resample to 16kHz - Critical for transformers models
        target_sr = 16000
        if samplerate != target_sr:
            duration = len(data) / samplerate
            num_samples = int(duration * target_sr)
            data = np.interp(
                np.linspace(0, duration, num_samples),
                np.linspace(0, duration, len(data)),
                data
            )
            samplerate = target_sr
            
        return data, samplerate
    except Exception as e:
        st.error(f"Error processing audio: {e}")
        return None, None

def render_radarchart(metrics):
    categories = ['Word Error Rate (WER)', 'Sentence Accuracy', 'Real-Time Factor', 'Braille Trans. Accuracy', 'Avg Confidence Score']
    fig = go.Figure()
    
    for model_name, m in metrics.items():
        # normalize to 0-100 for radar
        values = [
            max(0, 100 - m['Word Error Rate (WER)']), 
            m['Sentence Accuracy'], 
            max(0, 100 - m['Real-Time Factor'] * 10), # 10x real-time = 0 score
            m['Braille Trans. Accuracy'], 
            m['Avg Confidence Score']
        ]
        fig.add_trace(go.Scatterpolar(
            r=values,
            theta=categories,
            fill='toself',
            name=model_name
        ))

    fig.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 100])), showlegend=True, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
    return fig

if page == "🏠 Home Page":
    st.title("Live Speech-to-Braille Conversion")
    st.markdown("Convert spoken language directly into Grade 1 Braille using State-of-the-Art ASR models.")
    
    model_choice = st.selectbox("Select ASR Model", list(components.keys())[:-1])
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("🎤 Input Audio")
        # Support both file upload and new experimental audio input
        audio_value = st.audio_input("Record Live Audio")
        audio_file = st.file_uploader("Or Upload Audio File", type=['wav', 'mp3', 'ogg', 'flac'])
        
        target_audio = audio_value if audio_value else audio_file
    
    with col2:
        st.subheader("📝 Transcription & Braille")
        if target_audio:
            with st.spinner(f"Transcribing with {model_choice}..."):
                audio_data, sr = read_audio(target_audio)
                if audio_data is not None:
                    model = components[model_choice]
                    model.load()
                    text, conf, lat = model.transcribe(audio_data, sr)
                    braille_text = components["braille"].convert_to_braille(text)
                    
                    st.markdown("### English Text")
                    st.info(text)
                    
                    st.markdown("### Braille Output (Unicode)")
                    st.markdown(f'<div class="braille-text">{braille_text}</div>', unsafe_allow_html=True)
                    
                    st.caption(f"⏱️ Latency: {lat:.2f}s | 🎯 Confidence: {conf*100:.1f}%")
                    
                    # Provide download
                    st.download_button("Download Transcript", data=f"Text: {text}\nBraille: {braille_text}", file_name="transcript.txt")

elif page == "🤖 Hybrid Model Studio":
    st.title("Hybrid Model Comparison Dashboard")
    st.markdown("Fuse two ASR models and evaluate across 12 core parameters.")
    
    col_a, col_b, col_strat = st.columns(3)
    models_list = list(components.keys())[:-1]
    
    with col_a: model_A_name = st.selectbox("Select Model A", models_list, index=0)
    with col_b: model_B_name = st.selectbox("Select Model B", models_list, index=1)
    with col_strat: strategy = st.selectbox("Hybrid Strategy", ["Majority Voting", "Confidence Selection", "Rule-Based Fusion", "Sequential Error Correction"])
    
    st.subheader("Input Audio")
    audio_value = st.audio_input("Record Audio for Evaluation")
    audio_file = st.file_uploader("Or Upload File to Benchmark", type=['wav', 'mp3', 'ogg', 'flac'])
    target_audio = audio_value if audio_value else audio_file

    st.subheader("Reference Text (Ground Truth)")
    ref_text = st.text_area("Paste the ground-truth transcript here for accurate WER / CER computation. Leave blank to use cross-model consensus.", value="", height=80)
    
    if target_audio:
        if st.button("Run Comprehensive Evaluation", use_container_width=True):
            audio_data, sr = read_audio(target_audio)
            if audio_data is not None:
                with st.spinner("Running models in parallel..."):
                    m_A = components[model_A_name]
                    m_B = components[model_B_name]
                    m_A.load(); m_B.load()
                    
                    text_a, conf_a, lat_a = m_A.transcribe(audio_data, sr)
                    text_b, conf_b, lat_b = m_B.transcribe(audio_data, sr)
                    
                    audio_duration = len(audio_data) / sr if sr else None
                    out_a = {"text": text_a, "latency": lat_a, "confidence": conf_a, "braille": components["braille"].convert_to_braille(text_a), "load_time": m_A.load_time}
                    out_b = {"text": text_b, "latency": lat_b, "confidence": conf_b, "braille": components["braille"].convert_to_braille(text_b), "load_time": m_B.load_time}
                    
                    hybrid_out = engine.generate_hybrid_output(text_a, conf_a, text_b, conf_b, strategy)
                    # Inject real pipeline timing: both model inferences + fusion
                    hybrid_out["latency"] = lat_a + lat_b + hybrid_out["latency"]
                    hybrid_out["load_time"] = m_A.load_time + m_B.load_time
                    metrics = engine.calculate_metrics(out_a, out_b, hybrid_out, ref_text=ref_text if ref_text.strip() else None, audio_duration=audio_duration)
                    
                st.markdown("---")
                # 3-Column Results Layout
                c1, c2, c3 = st.columns(3)
                
                def display_card(col, title, out, metric):
                    with col:
                        st.markdown(f"### {title}")
                        st.markdown(f"<div class='metric-container'><b>Text:</b> {out['text']}<br><b>Braille:</b> <span style='font-family: monospace; font-size: 20px;'>{out['braille']}</span></div>", unsafe_allow_html=True)
                        st.metric("Overall Score", f"{metric['Overall Score']:.1f}/100")
                        st.metric("Latency", f"{out['latency']:.2f}s")
                
                display_card(c1, f"Model A: {model_A_name}", out_a, metrics["Model A"])
                display_card(c2, f"Model B: {model_B_name}", out_b, metrics["Model B"])
                display_card(c3, "Hybrid Model 🏆", hybrid_out, metrics["Hybrid"])
                
                st.markdown("---")
                def highlight_best(row):
                    low_is_better = ['Word Error Rate (WER)', 'Character Error Rate (CER)', 'Processing Time (s)', 'Real-Time Factor', 'CPU Usage (%)', 'Memory Usage (MB)', 'Model Load Time (s)', 'Braille Symbol Error Rate']
                    if row.name in low_is_better:
                        is_best = row == row.min()
                    else:
                        is_best = row == row.max()
                    return ['background-color: #1b5e20' if v else '' for v in is_best]

                df = pd.DataFrame(metrics).T
                display_df = df.T
                st.dataframe(display_df.style.apply(highlight_best, axis=1).format("{:.2f}"))
                
                # Visualizations
                v_col1, v_col2 = st.columns(2)
                with v_col1:
                    st.plotly_chart(render_radarchart(metrics), use_container_width=True)
                with v_col2:
                    st.plotly_chart(px.bar(df, y=['Word Error Rate (WER)', 'Sentence Accuracy', 'Braille Trans. Accuracy'], barmode='group', title="Key Accuracy Comparison"), use_container_width=True)
                
                csv = df.to_csv().encode('utf-8')
                st.download_button("Download Report (CSV)", csv, "evaluation_report.csv", "text/csv")
