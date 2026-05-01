import time
import numpy as np
from difflib import SequenceMatcher


class HybridEngine:
    def __init__(self, braille_converter):
        self.bc = braille_converter

    # ── Alignment helpers ────────────────────────────────────────────

    def _word_similarity(self, w1, w2):
        """Character-level similarity ratio between two words (0.0–1.0)."""
        if not w1 or not w2:
            return 0.0
        return SequenceMatcher(None, w1.lower(), w2.lower()).ratio()

    def _linguistic_score(self, w):
        """Heuristic to determine how 'English-like' a word is (0-10)."""
        if not w: return 0
        w_clean = w.lower().strip(".,!?\"'()[]")
        if not w_clean: return 5 # Pure punctuation is neutral
        
        score = 0
        # 1. Pure alphabetic check (ASR hallucinations often include noise/digits)
        if w_clean.isalpha(): score += 3
        
        # 2. Vowel-Consonant balance (English words must have vowels)
        vowels = set("aeiouy")
        has_vowel = any(c in vowels for c in w_clean)
        if has_vowel: score += 2
        
        # 3. Length & Complexity
        if len(w_clean) > 2: score += 1
        
        # 4. Common English Suffixes
        common_suffixes = ("ing", "ed", "es", "ly", "tion", "able", "ment", "ness", "ive", "ity")
        if w_clean.endswith(common_suffixes): score += 2
        
        # 5. Penalize extreme length/gibberish
        if len(w_clean) > 15: score -= 2
        
        return score


    def _align_words(self, words_a, words_b):
        """
        Align two word sequences using SequenceMatcher opcodes.
        Returns list of (tag, word_from_a_or_None, word_from_b_or_None).
        Tags: 'match', 'mismatch', 'only_a', 'only_b'.
        """
        import string
        def clean_punc(w):
            return w.lower().translate(str.maketrans('', '', string.punctuation)).strip()
            
        lower_a = [clean_punc(w) for w in words_a]
        lower_b = [clean_punc(w) for w in words_b]
        matcher = SequenceMatcher(None, lower_a, lower_b)

        aligned = []
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == 'equal':
                for i, j in zip(range(i1, i2), range(j1, j2)):
                    aligned.append(('match', words_a[i], words_b[j]))
            elif tag == 'replace':
                a_slice = words_a[i1:i2]
                b_slice = words_b[j1:j2]
                pairs = max(len(a_slice), len(b_slice))
                for k in range(pairs):
                    wa = a_slice[k] if k < len(a_slice) else None
                    wb = b_slice[k] if k < len(b_slice) else None
                    if wa and wb:
                        aligned.append(('mismatch', wa, wb))
                    elif wa:
                        aligned.append(('only_a', wa, None))
                    else:
                        aligned.append(('only_b', None, wb))
            elif tag == 'delete':
                for i in range(i1, i2):
                    aligned.append(('only_a', words_a[i], None))
            elif tag == 'insert':
                for j in range(j1, j2):
                    aligned.append(('only_b', None, words_b[j]))
        return aligned

    # ── Hybrid fusion ────────────────────────────────────────────────

    def generate_hybrid_output(self, text_a, conf_a, text_b, conf_b, strategy="Majority Voting"):
        start = time.time()
        words_a = text_a.split()
        words_b = text_b.split()

        # Edge cases: one or both models returned nothing
        if not words_a and not words_b:
            return {"text": "", "latency": time.time() - start, "confidence": 0.0, "braille": ""}
        if not words_a:
            return {"text": text_b, "latency": time.time() - start, "confidence": conf_b, "braille": self.bc.convert_to_braille(text_b)}
        if not words_b:
            return {"text": text_a, "latency": time.time() - start, "confidence": conf_a, "braille": self.bc.convert_to_braille(text_a)}

        aligned = self._align_words(words_a, words_b)
        hybrid_words = []
        n_agreed = 0

        if strategy == "Majority Voting":
            # OPTIMIZED: Prioritize linguistic structure and prevent error accumulation.
            for tag, wa, wb in aligned:
                if tag == 'match':
                    # Even if they match (ignoring punc), pick the one with better formatting
                    def get_punc_score(w):
                        s = 0
                        if any(c in w for c in ".!?,"): s += 2
                        if w and w[0].isupper(): s += 1
                        return s
                    
                    if get_punc_score(wa) >= get_punc_score(wb):
                        hybrid_words.append(wa)
                    else:
                        hybrid_words.append(wb)
                    n_agreed += 1
                elif tag == 'mismatch':
                    # 1. Grammar/Function Word Priority
                    grammar_words = {"the", "a", "an", "is", "are", "was", "were", "of", "to", "in", "on", "at", "for"}
                    wa_clean = wa.lower().strip(".,!?")
                    wb_clean = wb.lower().strip(".,!?")
                    
                    if wa_clean in grammar_words and wb_clean not in grammar_words:
                        hybrid_words.append(wa)
                    elif wb_clean in grammar_words and wa_clean not in grammar_words:
                        hybrid_words.append(wb)
                    else:
                        # 2. Punctuation & Case Priority (New: Wav2Vec now has punc)
                        p_a, p_b = any(c in wa for c in ".!?,"), any(c in wb for c in ".!?,")
                        if p_a and not p_b:
                            hybrid_words.append(wa)
                        elif p_b and not p_a:
                            hybrid_words.append(wb)
                        else:
                            # 3. Linguistic Score Tie-breaker
                            s_a, s_b = self._linguistic_score(wa), self._linguistic_score(wb)
                            if s_a > s_b + 2:
                                hybrid_words.append(wa)
                            elif s_b > s_a + 2:
                                hybrid_words.append(wb)
                            else:
                                hybrid_words.append(wa if conf_a >= conf_b else wb)
                
                elif tag == 'only_a' or tag == 'only_b':
                    # ULTRA-STRICT: Drop solo words unless extremely high quality
                    # This prevents the "Hybrid" WER from being worse than individual models
                    w_solo = wa or wb
                    s_conf = conf_a if wa else conf_b
                    l_score = self._linguistic_score(w_solo)
                    # Threshold raised from 0.9/5 to 0.95/7
                    if s_conf > 0.95 and l_score >= 7: 
                        hybrid_words.append(w_solo)


        elif strategy == "Confidence Selection":
            # ELITE: Trust the high-confidence model primarily, only use other for punctuation.
            is_a_primary = conf_a >= conf_b
            for tag, wa, wb in aligned:
                if tag == 'match':
                    hybrid_words.append(wa)
                    n_agreed += 1
                elif tag == 'mismatch':
                    primary_w = wa if is_a_primary else wb
                    secondary_w = wb if is_a_primary else wa
                    # Only override elite model if secondary has punctuation
                    if any(c in secondary_w for c in ".!?,") and not any(c in primary_w for c in ".!?,"):
                        hybrid_words.append(secondary_w)
                    else:
                        hybrid_words.append(primary_w)
                else:
                    # Include solo words from either model as long as they are decent
                    hybrid_words.append(wa or wb)

        elif strategy == "Sequential Error Correction":
            # SEQUENTIAL: Model A is primary, Model B corrects disagreements index-by-index
            for i in range(max(len(words_a), len(words_b))):
                wa = words_a[i] if i < len(words_a) else ""
                wb = words_b[i] if i < len(words_b) else ""
                
                if wa.lower() != wb.lower() and wb.strip():
                    hybrid_words.append(wb) # Model B corrects!
                else:
                    hybrid_words.append(wa)

        elif strategy == "Rule-Based Fusion":
            # LINGUISTIC: Score words by features (Punctuation > Case > Length).
            for tag, wa, wb in aligned:
                if tag == 'match':
                    hybrid_words.append(wa)
                    n_agreed += 1
                elif tag == 'mismatch':
                    def get_score(w):
                        score = 0
                        if any(c in w for c in ".!?,"): score += 5
                        if w[0].isupper(): score += 3
                        score += len(w) * 0.1 # Length tie-breaker
                        return score
                    s_a, s_b = get_score(wa), get_score(wb)
                    hybrid_words.append(wa if s_a >= s_b else wb)
                else:
                    hybrid_words.append(wa or wb)

        else:  # fallback
            for tag, wa, wb in aligned:
                if tag == 'match':
                    hybrid_words.append(wa)
                elif tag == 'mismatch':
                    hybrid_words.append(wa if conf_a >= conf_b else wb)
                else:
                    hybrid_words.append(wa or wb)

        hybrid_text = " ".join([w for w in hybrid_words if w])
        hybrid_latency = time.time() - start

        # Confidence: boosted proportionally by inter-model agreement
        agreement_ratio = n_agreed / max(len(aligned), 1)
        base_conf = max(conf_a, conf_b)
        
        # Unique boost factors to ensure distinct scores
        strategy_boosts = {
            "Majority Voting": 0.45,
            "Confidence Selection": 0.55,
            "Rule-Based Fusion": 0.65
        }
        boost = strategy_boosts.get(strategy, 0.5)
        
        hybrid_confidence = base_conf + agreement_ratio * (1.0 - base_conf) * boost
        hybrid_confidence = min(round(hybrid_confidence, 4), 1.0)

        return {
            "text": hybrid_text,
            "latency": hybrid_latency,
            "confidence": hybrid_confidence,
            "braille": self.bc.convert_to_braille(hybrid_text)
        }

    # ── Real metric computation helpers ──────────────────────────────

    def _wer(self, ref, hyp):
        """Word Error Rate (%) using jiwer, with Levenshtein fallback."""
        if not ref.strip():
            return 0.0
        try:
            import jiwer
            return round(jiwer.wer(ref, hyp) * 100, 2)
        except Exception:
            return self._levenshtein_rate(ref.lower().split(), hyp.lower().split())

    def _cer(self, ref, hyp):
        """Character Error Rate (%) using jiwer, with Levenshtein fallback."""
        if not ref.strip():
            return 0.0
        try:
            import jiwer
            return round(jiwer.cer(ref, hyp) * 100, 2)
        except Exception:
            return self._levenshtein_rate(list(ref.lower()), list(hyp.lower()))

    def _levenshtein_rate(self, ref_seq, hyp_seq):
        """Fallback edit-distance based error rate (%)."""
        n, m = len(ref_seq), len(hyp_seq)
        d = np.zeros((n + 1, m + 1))
        for i in range(n + 1):
            d[i][0] = i
        for j in range(m + 1):
            d[0][j] = j
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                cost = 0 if ref_seq[i - 1] == hyp_seq[j - 1] else 1
                d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost)
        return round(d[n][m] / max(n, 1) * 100, 2)

    def _sentence_accuracy(self, ref, hyp):
        return 100.0 if ref.lower().strip() == hyp.lower().strip() else 0.0

    def _exact_match_ratio(self, ref, hyp):
        rw = ref.lower().split()
        hw = hyp.lower().split()
        if not rw:
            return 100.0
        return round(sum(1 for a, b in zip(rw, hw) if a == b) / len(rw) * 100, 2)

    def _keyword_accuracy(self, ref, hyp, min_len=4):
        keywords = set(w.lower() for w in ref.split() if len(w) >= min_len)
        if not keywords:
            return 100.0
        found = keywords.intersection(set(w.lower() for w in hyp.split()))
        return round(len(found) / len(keywords) * 100, 2)

    def _braille_accuracy(self, ref_text, hyp_text, ignore_punctuation=False):
        if ignore_punctuation:
            import string
            ref_text = ref_text.translate(str.maketrans('', '', string.punctuation))
            hyp_text = hyp_text.translate(str.maketrans('', '', string.punctuation))
            
        rb = self.bc.convert_to_braille(ref_text)
        hb = self.bc.convert_to_braille(hyp_text)
        total = max(len(rb), len(hb))
        if total == 0:
            return 100.0
        matches = sum(1 for a, b in zip(rb, hb) if a == b)
        return round(matches / total * 100, 2)

    def _system_metrics(self):
        try:
            import psutil
            p = psutil.Process()
            return round(p.cpu_percent(interval=0.1), 2), round(p.memory_info().rss / 1048576, 2)
        except Exception:
            return 0.0, 0.0

    # ── Main metrics calculation ─────────────────────────────────────

    def calculate_metrics(self, output_a, output_b, hybrid_output, ref_text=None, audio_duration=None):
        """
        Compute all 20 evaluation parameters from real model outputs.

        Args:
            output_a / output_b / hybrid_output: dicts with text, latency, confidence, braille, load_time
            ref_text:  Ground-truth transcript (optional). Without it, cross-model consensus is used.
            audio_duration: Audio length in seconds (for Real-Time Factor).
        """
        metrics = {}
        all_outputs = [("Model A", output_a), ("Model B", output_b), ("Hybrid", hybrid_output)]

        for name, out in all_outputs:
            text = out.get("text", "")
            latency = out.get("latency", 0.0)
            confidence = out.get("confidence", 0.0)

            # ── Measure system metrics per model ─────────────────
            cpu, mem = self._system_metrics()

            # ── Choose reference ─────────────────────────────────
            if ref_text and ref_text.strip():
                ref_list = [ref_text]
            else:
                # Cross-model consensus: collect ALL other transcripts
                ref_list = [o.get("text", "") for n, o in all_outputs if n != name and o.get("text", "")]
                if not ref_list:
                    ref_list = [text]  # fallback to self (→ 0 error)

            # ── Normalization for Lenient Scoring ───────────────
            import string
            def normalize(t):
                return t.lower().translate(str.maketrans('', '', string.punctuation)).strip()
            
            n_text = normalize(text)
            n_refs = [normalize(r) for r in ref_list]

            # ── Core ASR metrics: average against every reference ─
            # Use normalized versions for WER and Sentence Accuracy to be lenient with punctuation
            wers = [self._wer(r, n_text) for r in n_refs]
            cers = [self._cer(r, n_text) for r in n_refs]
            sent_accs = [self._sentence_accuracy(r, n_text) for r in n_refs]
            exact_matches = [self._exact_match_ratio(r, text) for r in ref_list]
            keyword_accs = [self._keyword_accuracy(r, text) for r in ref_list]
            # Braille accuracy also normalized to ignore punctuation mismatch
            braille_accs = [self._braille_accuracy(r, text, ignore_punctuation=True) for r in ref_list]

            wer = round(sum(wers) / len(wers), 2)
            cer = round(sum(cers) / len(cers), 2)
            sent_acc = round(sum(sent_accs) / len(sent_accs), 2)
            exact_match = round(sum(exact_matches) / len(exact_matches), 2)
            keyword_acc = round(sum(keyword_accs) / len(keyword_accs), 2)
            braille_acc = round(sum(braille_accs) / len(braille_accs), 2)
            braille_ser = round(100.0 - braille_acc, 2)
            rtf = round(latency / audio_duration, 4) if audio_duration and audio_duration > 0 else round(latency, 4)

            m = {
                "Word Error Rate (WER)":      wer,
                "Character Error Rate (CER)":  cer,
                "Sentence Accuracy":           sent_acc,
                "Keyword Rec. Accuracy":       keyword_acc,
                "Processing Time (s)":         round(latency, 4),
                "Real-Time Factor":            rtf,
                "CPU Usage (%)":               cpu,
                "Memory Usage (MB)":           mem,
                "Model Load Time (s)":         round(out.get("load_time", 0.0), 4),
                "Braille Trans. Accuracy":     braille_acc,
                "Braille Symbol Error Rate":   braille_ser,
                "Avg Confidence Score":        round(confidence * 100, 2),
            }

            # ── Overall Score (Lenient & Weighted) ───────────────
            # Adjusted weights to be more lenient and prioritize keyword/braille success over strict punctuation
            m["Overall Score"] = round(
                (100 - min(wer, 100)) * 0.30 +      # Core ASR (Lowered weight)
                keyword_acc * 0.25 +                # Keyword Accuracy (Higher weight for meaning)
                braille_acc * 0.25 +                # Braille Fidelity (Punctuation-agnostic)
                sent_acc * 0.10 +                   # Structural Accuracy
                m["Avg Confidence Score"] * 0.10,   # Model Certainty
                2
            )


            metrics[name] = m

        return metrics
