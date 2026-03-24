import spacy
from typing import List, Dict

# Load spaCy
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    nlp = None # Will be handled in the app

# Common Financial Jargon
FINANCIAL_JARGON = {
    "bullish", "bearish", "ebitda", "liquidity", "short-selling", "diversification",
    "asset-allocation", "market-cap", "dividend", "yield", "fiscal", "leverage",
    "margin", "arbitrage", "recession", "inflation", "volatility", "equity",
    "commodity", "derivative", "portfolio", "hedge-fund", "blue-chip", "capital-gains",
    "bottom-line", "p/e ratio", "ipo", "sec", "fed", "central-bank", "treasury", "index-fund"
}

def extract_entities(text: str) -> Dict[str, List[str]]:
    """Extract financial entities (ORG, MONEY, GPE, DATE)."""
    if nlp is None:
        return {}
    
    doc = nlp(text)
    entities = {
        "Organizations": [],
        "Money": [],
        "GPE": [],
        "Dates": []
    }
    
    for ent in doc.ents:
        if ent.label_ == "ORG":
            entities["Organizations"].append(ent.text)
        elif ent.label_ == "MONEY":
            entities["Money"].append(ent.text)
        elif ent.label_ == "GPE":
            entities["GPE"].append(ent.text)
        elif ent.label_ == "DATE":
            entities["Dates"].append(ent.text)
            
    # De-duplicate
    for key in entities:
        entities[key] = list(set(entities[key]))
        
    return entities

def extract_keywords(text: str, top_n: int = 10) -> List[str]:
    """Extract top keywords using spaCy token analysis (simple frequency/importance)."""
    if nlp is None:
        return []
        
    doc = nlp(text)
    # Filter for nouns and proper nouns, excluding stopwords
    keywords = [token.text.lower() for token in doc 
                if token.pos_ in ["NOUN", "PROPN"] and not token.is_stop and len(token.text) > 2]
    
    # Simple frequency count
    from collections import Counter
    counts = Counter(keywords)
    return [word for word, count in counts.most_common(top_n)]

def extract_jargon(text: str) -> List[str]:
    """Extract common financial jargon from the text."""
    text_lower = text.lower()
    found_jargon = []
    
    # Simple check for each jargon term
    for term in FINANCIAL_JARGON:
        if term in text_lower:
            found_jargon.append(term)
            
    return sorted(found_jargon)

if __name__ == "__main__":
    sample = "The market is bullish on tech stocks despite high inflation and low ebitda."
    print("Entities:", extract_entities(sample))
    print("Keywords:", extract_keywords(sample))
    print("Jargon:", extract_jargon(sample))
