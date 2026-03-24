import networkx as nx
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
from transformers import pipeline
from typing import List, Tuple

# Load models
# Extractive model
extractive_model = SentenceTransformer('all-MiniLM-L6-v2')

# Abstractive model (lazy loading)
_abstractive_pipeline = None

def get_abstractive_pipeline():
    global _abstractive_pipeline
    if _abstractive_pipeline is None:
        _abstractive_pipeline = pipeline("summarization", model="facebook/bart-large-cnn")
    return _abstractive_pipeline

def extractive_summarize(sentences: List[str], top_n: int = 5) -> List[Tuple[str, float]]:
    """Extractive summarization using Sentence-BERT and TextRank."""
    if not sentences:
        return []
    
    if len(sentences) <= top_n:
        return [(s, 1.0) for s in sentences]
    
    # Generate embeddings
    embeddings = extractive_model.encode(sentences)
    
    # Compute similarity matrix
    sim_matrix = cosine_similarity(embeddings)
    
    # Create graph and apply TextRank (PageRank)
    nx_graph = nx.from_numpy_array(sim_matrix)
    scores = nx.pagerank(nx_graph)
    
    # Sort sentences by score
    ranked_sentences = sorted(((sentences[i], scores[i]) for i in range(len(sentences))), 
                              key=lambda x: x[1], reverse=True)
    
    return ranked_sentences[:top_n]

def abstractive_summarize(text: str, max_length: int = 200, min_length: int = 50) -> str:
    """Abstractive summarization using BART."""
    pipe = get_abstractive_pipeline()
    # Handle long text by chunking if necessary (BART has a max input length of 1024 tokens)
    # Simple truncation for now, or we could summarize chunks
    summary = pipe(text, max_length=max_length, min_length=min_length, do_sample=False)
    return summary[0]['summary_text']

def multi_doc_summarize(texts: List[str], method: str = 'extractive', top_n: int = 5) -> str:
    """Summarize multiple documents."""
    combined_text = "\n".join(texts)
    if method == 'extractive':
        from .preprocessing import segment_sentences
        sentences = segment_sentences(combined_text)
        ranked = extractive_summarize(sentences, top_n=top_n)
        return " ".join([s[0] for s in ranked])
    else:
        return abstractive_summarize(combined_text)

if __name__ == "__main__":
    sents = ["Apple is a great company.", "They released a new iPhone.", "The stock market is up.", "Financial news is important."]
    print("Extractive:", extractive_summarize(sents, 2))
