import os
import urllib.request
import threading
import re
from typing import Optional, Dict, Any

try:
    import fasttext
except ImportError:
    fasttext = None

MODEL_URL = "https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin"
MODEL_PATH = os.path.join(os.path.dirname(__file__), "lid.176.bin")

_model = None
_model_lock = threading.Lock()

# ---------------------------------------------------------------------------
# Lexicons & Patterns for Hinglish Heuristics
# ---------------------------------------------------------------------------

HINGLISH_WORDS = {
    "mujhe", "muje", "mujhko", "mujko", "mera", "meri", "mere", "tum", "aap", "hum", "ham",
    "hamara", "tera", "teri", "unka", "isko", "usko", "ye", "woh", "kya", "kyu", "kyon",
    "kaise", "kab", "kahan", "haan", "ha", "hn", "nahi", "nai", "ni", "acha", "theek",
    "thoda", "zyada", "bahut", "abhi", "kal", "aaj", "raat", "subah", "shaam", "bhai",
    "yaar", "yar", "please", "matlab", "sirf", "koi"
}

HINGLISH_VERBS = {
    "hona", "karna", "krna", "khana", "peena", "sona", "uthna", "chalna", "baithna",
    "dekhna", "sunna", "lagna", "aana", "jana", "rehna", "rukna", "ho", "hai", "hun",
    "hoon", "tha", "thi", "the", "raha", "rha", "rahi", "rhi", "rahe", "rhe", "kar",
    "kr", "karo", "kiya", "gaya", "gayi", "aa"
}

MEDICAL_HINGLISH = {
    "bukhar", "bukhaar", "dard", "khansi", "khasi", "sardi", "ulti", "pet", "sir", "sar",
    "chakkar", "kamjori", "jalan", "sujan", "thakan", "saans", "behoshi", "ghabrahat",
    "kabz", "dast", "zukaam"
}

MEDICAL_ENGLISH = {
    "fever", "cold", "cough", "infection", "pain", "headache", "migraine", "vomiting",
    "diarrhea", "gas", "acidity", "bp", "sugar", "thyroid", "tablet", "medicine",
    "doctor", "hospital", "report", "test", "scan"
}

POSTPOSITIONS = {"me", "mein", "se", "ko", "ka", "ki", "ke", "par", "tak", "liye"}

# ---------------------------------------------------------------------------
# Core Functions
# ---------------------------------------------------------------------------

def _download_model() -> None:
    if not os.path.exists(MODEL_PATH):
        try:
            print(f"Downloading fasttext model to {MODEL_PATH}...")
            urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
            print("Download complete.")
        except Exception as e:
            print(f"Failed to download fasttext model: {e}")

def _get_model():
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                _download_model()
                try:
                    if fasttext is not None and os.path.exists(MODEL_PATH):
                        _model = fasttext.load_model(MODEL_PATH)
                except Exception as e:
                    print(f"Failed to load fasttext model: {e}")
                    _model = None
    return _model

def preprocess_text(text: str) -> str:
    """Normalize text for detection."""
    text = text.lower()
    text = re.sub(r'[\r\n]+', ' ', text)
    text = re.sub(r'[^\w\s]', ' ', text)
    # Remove excessive repeated characters (e.g. bukharrrr -> bukhar)
    text = re.sub(r'(.)\1{2,}', r'\1\1', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def detect_script(text: str) -> str:
    """Detect dominant script (Devanagari vs Latin)."""
    devanagari_chars = len(re.findall(r'[\u0900-\u097F]', text))
    latin_chars = len(re.findall(r'[a-zA-Z]', text))
    
    if devanagari_chars > 0 and devanagari_chars >= latin_chars:
        return 'devanagari'
    elif latin_chars > 0 and devanagari_chars > 0:
        return 'mixed'
    else:
        return 'latin'

def calculate_hinglish_score(text: str) -> int:
    """Heuristic scoring engine for Hinglish."""
    score = 0
    words = text.split()
    word_set = set(words)
    
    # 1. Lexicon Matches
    for word in words:
        if word in HINGLISH_WORDS:
            score += 3
        if word in HINGLISH_VERBS:
            score += 2
        if word in MEDICAL_HINGLISH:
            score += 4
        if word in POSTPOSITIONS:
            score += 2

    # 2. Grammar Pattern Detection
    continuous_tenses = [r'ho raha', r'ho rahi', r'kar raha', r'kar rahi', r'aa raha', r'lag raha', r'ho rha', r'aa rha']
    for pattern in continuous_tenses:
        if re.search(pattern, text):
            score += 8
            
    question_patterns = [r'kya ho', r'aisa kyu', r'kab se', r'kya karu', r'kya karun']
    for pattern in question_patterns:
        if re.search(pattern, text):
            score += 6
            
    negation_patterns = [r'nahi ho', r'ni ho', r'theek nahi', r'nahi aa']
    for pattern in negation_patterns:
        if re.search(pattern, text):
            score += 7
            
    experience_patterns = [r'lag raha', r'mehsoos', r'aisa lagta', r'pain ho', r'dard ho']
    for pattern in experience_patterns:
        if re.search(pattern, text):
            score += 7

    # 3. Code-Mixing Detection (English Med + Hindi Grammar)
    has_eng_med = any(word in MEDICAL_ENGLISH for word in word_set)
    has_hindi_verb = any(word in HINGLISH_VERBS for word in word_set)
    has_postposition = any(word in POSTPOSITIONS for word in word_set)
    
    if has_eng_med and has_hindi_verb:
        score += 10
    if has_eng_med and has_postposition:
        score += 6

    # 4. Sentence Structure
    structure_phrases = [r'pet me', r'sir me', r'kal se', r'raat ko']
    for pattern in structure_phrases:
        if re.search(pattern, text):
            score += 6
            
    return score

def detect_language_style(text: str) -> Dict[str, Any]:
    """
    Advanced detection pipeline returning structured metadata.
    """
    clean_text = preprocess_text(text)
    if not clean_text:
        return {
            "lang": "en",
            "style": "english",
            "script": "latin",
            "confidence": 1.0,
            "response_mode": "english"
        }

    script = detect_script(text)
    
    if script == 'devanagari':
        return {
            "lang": "hi",
            "style": "hindi",
            "script": "devanagari",
            "confidence": 0.99,
            "response_mode": "hindi"
        }

    # Base fasttext prediction
    model = _get_model()
    fasttext_lang = "en"
    if model is not None:
        try:
            # Predict k=1
            predictions = model.predict(clean_text, k=1)
            fasttext_lang = predictions[0][0].replace('__label__', '').lower()
        except Exception:
            fasttext_lang = "en"

    # Hinglish Heuristic Layer
    hinglish_score = calculate_hinglish_score(clean_text)
    
    # If script is mixed or score crosses threshold, override to Hinglish
    is_hinglish = False
    if script == 'mixed':
        is_hinglish = True
    elif hinglish_score >= 12:
        is_hinglish = True
    elif fasttext_lang == 'hi' and script == 'latin':
        is_hinglish = True

    if is_hinglish:
        return {
            "lang": "hi", # base ISO
            "style": "hinglish",
            "script": "latin",
            "confidence": min(0.7 + (hinglish_score * 0.02), 0.99),
            "response_mode": "hinglish"
        }

    return {
        "lang": fasttext_lang,
        "style": "english" if fasttext_lang == "en" else "standard",
        "script": script,
        "confidence": 0.85,
        "response_mode": "english" if fasttext_lang == "en" else "standard"
    }

def detect_language(text: str) -> str:
    """
    Backward-compatible language detection.
    Returns 'hinglish' if Hinglish is detected, else the ISO code.
    """
    if not text or len(text.strip()) < 5:
        return 'en'
        
    result = detect_language_style(text)
    if result["response_mode"] == "hinglish":
        return "hinglish"
    return result["lang"]
