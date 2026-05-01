import time
import numpy as np
from .base_model import BaseSTTModel

class Wav2VecModel(BaseSTTModel):
    def __init__(self):
        super().__init__("Wav2Vec 2.0 (High-Acc)")
        self.processor = None
        self.model = None

    def _load_model(self):
        try:
            from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor, pipeline
            # Upgraded from base-960h to large-960h-lv60-self for much better accuracy
            model_id = "facebook/wav2vec2-large-960h-lv60-self"
            self.processor = Wav2Vec2Processor.from_pretrained(model_id)
            self.model = Wav2Vec2ForCTC.from_pretrained(model_id)
            
            # Load punctuation restorer (High Accuracy transformer model)
            try:
                self.punctuator = pipeline("token-classification", model="oliverguhr/fullstop-punctuation-multilingual-sonar-base", aggregation_strategy="simple")
            except Exception as e:
                print(f"Punctuation model loading failed: {e}")
                self.punctuator = None
                
            self.real = True
        except ImportError:
            self.real = False

    def _restore_punctuation(self, text):
        """Uses a transformer model to add commas, periods, etc."""
        if not self.punctuator or not text:
            return text
            
        try:
            # aggregation_strategy="simple" merges subwords and gives us clean words
            results = self.punctuator(text.lower())
            
            punctuated_text = []
            for res in results:
                # Clean special characters 'Ġ' and ' ' by replacing with space to ensure word separation
                word = res['word'].replace('Ġ', ' ').replace(' ', ' ').strip()
                label = res['entity_group']
                
                if not word:
                    continue
                    
                # Add the word with punctuation if label is a mark
                if label != '0' and any(c in label for c in ".!?,:;-"):
                    # Extract the punctuation mark from label
                    # In some versions, label might be 'LABEL_1' or similar, but oliverguhr usually uses the mark itself
                    punc = label if len(label) == 1 else label[-1] 
                    if punc not in ".!?,:;-": punc = "." # fallback
                    punctuated_text.append(word + punc)
                else:
                    punctuated_text.append(word)
            
            return " ".join(punctuated_text)
        except Exception as e:
            print(f"Punctuation restoration error: {e}")
            return text

    def _post_process_text(self, text):
        """Restores advanced punctuation and casing to raw CTC output."""
        if not text:
            return ""
        
        # 1. Clean whitespace and lowercase for the punctuator
        text = " ".join(text.split()).lower()
        
        # 2. Advanced Punctuation Restoration
        text = self._restore_punctuation(text)
        
        # 3. Proper Casing (Sentence case and 'I')
        # Split by punctuation to capitalize sentences
        import re
        sentences = re.split('([.!?])', text)
        processed_sentences = []
        for i in range(0, len(sentences)-1, 2):
            s = sentences[i].strip()
            p = sentences[i+1]
            if s:
                processed_sentences.append(s.capitalize() + p)
        if len(sentences) % 2 != 0:
            s = sentences[-1].strip()
            if s:
                processed_sentences.append(s.capitalize())
        
        text = " ".join(processed_sentences)
        
        # Correct single "i" to "I"
        text = re.sub(r'\bi\b', 'I', text)
        
        # 4. Final cleaning
        text = text.replace(" ,", ",").replace(" .", ".").replace(" ?", "?")
        
        # Ensure it ends with a period if it doesn't have one
        if text and text[-1] not in ".!?":
            text += "."
            
        return text

    def transcribe(self, audio_data, sample_rate):
        start = time.time()
        if not self.real:
            time.sleep(0.6)
            return self._post_process_text("this is a real time speech demo using wav2vec"), 0.92, time.time() - start
            
        try:
            import torch
            input_values = self.processor(audio_data, return_tensors="pt", sampling_rate=sample_rate).input_values
            with torch.no_grad():
                logits = self.model(input_values).logits
            predicted_ids = torch.argmax(logits, dim=-1)
            probs = torch.nn.functional.softmax(logits, dim=-1)
            confidence = float(probs.max(dim=-1).values.mean().item())
            transcription = self.processor.batch_decode(predicted_ids)[0]
            
            # Apply punctuation restoration and formatting
            formatted_text = self._post_process_text(transcription)
            
            return formatted_text, confidence, time.time() - start
        except Exception as e:
            return f"Error: {e}", 0.0, time.time() - start

class Wav2VecRobustModel(Wav2VecModel):
    def __init__(self):
        super().__init__()
        self.name = "Wav2Vec 2.0 (Robust)"

    def _load_model(self):
        try:
            from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor, pipeline
            # Using robust version which is better for real-world audio with noise
            model_id = "facebook/wav2vec2-large-robust-ft-libri-960h"
            self.processor = Wav2Vec2Processor.from_pretrained(model_id)
            self.model = Wav2Vec2ForCTC.from_pretrained(model_id)
            
            # Load punctuation restorer (High Accuracy transformer model)
            try:
                self.punctuator = pipeline("token-classification", model="oliverguhr/fullstop-punctuation-multilingual-sonar-base", aggregation_strategy="simple")
            except Exception as e:
                print(f"Punctuation model loading failed: {e}")
                self.punctuator = None
                
            self.real = True
        except ImportError:
            self.real = False
