import re
import spacy
from typing import List

# Load spaCy for sentence segmentation and NER
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    # If model not found, we will need to download it
    import os
    os.system("python -m spacy download en_core_web_sm")
    nlp = spacy.load("en_core_web_sm")

def clean_text(text: str) -> str:
    """Basic text cleaning for financial news."""
    # Remove extra whitespaces
    text = re.sub(r'\s+', ' ', text).strip()
    # Handle common financial symbols/jargon if needed
    # For now, keep it simple
    return text

def segment_sentences(text: str) -> List[str]:
    """Segment text into sentences using spaCy."""
    doc = nlp(text)
    return [sent.text.strip() for sent in doc.sents if len(sent.text.strip()) > 5]

def financial_preprocessor(text: str) -> List[str]:
    """Complete preprocessing pipeline."""
    cleaned = clean_text(text)
    sentences = segment_sentences(cleaned)
    return sentences

if __name__ == "__main__":
    sample = "Apple Inc. (AAPL) reported a 10% increase in revenue. The stock price reached $150. Analysts are bullish on the sector."
    print(financial_preprocessor(sample))
