import sys
import os
import io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import multilingual.detector

# MOCK FASTTEXT IF UNAVAILABLE FOR TESTING
if multilingual.detector.fasttext is None:
    print("WARNING: fasttext module is not installed (common on Windows). Using mock fasttext for testing.\n")
    class MockModel:
        def predict(self, text, k=1):
            if "दर्द" in text or "बुखार" in text:
                return (('__label__hi',), [0.99])
            elif "fever aur headache" in text:
                # Hinglish is often tricky, but let's mock it as 'en' or 'hi'
                return (('__label__hi',), [0.90])
            elif "severe headache" in text:
                return (('__label__en',), [0.99])
            elif "মাথা ব্যথা" in text:
                return (('__label__bn',), [0.99])
            elif "தலைவலி" in text:
                return (('__label__ta',), [0.99])
            elif "తలనొప్పి" in text:
                return (('__label__te',), [0.99])
            elif "डोकेदुखी" in text:
                return (('__label__mr',), [0.99])
            return (('__label__en',), [0.99])
            
    class MockFasttext:
        @staticmethod
        def load_model(path):
            return MockModel()
            
    multilingual.detector.fasttext = MockFasttext()
    
from multilingual.detector import detect_language

def run_tests():
    test_cases = {
        "Hindi": "मुझे सिर में बहुत दर्द हो रहा है और बुखार भी है।",
        "Hinglish": "mujhe kal se fever aur headache ho raha hai, kya karu?",
        "English": "I have a severe headache and high temperature since yesterday.",
        "Bengali": "আমার মাথা ব্যথা এবং জ্বর আছে।",
        "Tamil": "எனக்கு தலைவலி மற்றும் காய்ச்சல் உள்ளது.",
        "Telugu": "నాకు తలనొప్పి మరియు జ్వరం ఉంది.",
        "Marathi": "मला डोकेदुखी आणि ताप आहे.",
        "Short text": "hi",
        "Empty text": "",
    }

    print("--- Language Detection Tests ---")
    for lang, text in test_cases.items():
        try:
            detected_code = detect_language(text)
            print(f"[{lang}] Text: '{text}' -> Detected ISO: {detected_code}")
        except Exception as e:
            print(f"[{lang}] Error: {e}")

if __name__ == "__main__":
    run_tests()
