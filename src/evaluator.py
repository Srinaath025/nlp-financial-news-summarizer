from rouge_score import rouge_scorer
from typing import Dict

def calculate_rouge(reference: str, candidate: str) -> Dict[str, float]:
    """Calculate ROUGE scores between reference and candidate texts."""
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    scores = scorer.score(reference, candidate)
    
    return {
        "ROUGE-1": scores['rouge1'].fmeasure,
        "ROUGE-2": scores['rouge2'].fmeasure,
        "ROUGE-L": scores['rougeL'].fmeasure
    }

if __name__ == "__main__":
    ref = "Apple released a new iPhone today."
    cand = "Apple launched its latest iPhone."
    print(calculate_rouge(ref, cand))
