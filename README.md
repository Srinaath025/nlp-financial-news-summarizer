# Financial News Summarizer for Market Intelligence

An advanced NLP project for extracting and synthesizing market intelligence from financial news.

## Features
- **Extractive Summarization**: S-BERT embeddings + TextRank.
- **Abstractive Summarization**: BART-based generation.
- **NER Dashboard**: Identification of ORG, MONEY, DATE, and GPE.
- **Trend Keywords**: Keyword extraction for market sentiment tracking.
- **Evaluation**: Integrated ROUGE scoring.
- **Multi-Document Support**: Summarize multiple articles simultaneously.

## Recommended Datasets
For testing and training, you can use the following datasets:
1. **Kaggle: Financial News** ([BhavikJikadara/financial-news](https://www.kaggle.com/datasets/bhavikjikadara/financial-news)) - Comprehensive collection of articles.
2. **Kaggle: Daily Financial News for 6000+ Stocks** ([miguelaenlle/massive-stock-news-analysis-db](https://www.kaggle.com/datasets/miguelaenlle/massive-stock-news-analysis-db)).
3. **Sentiment Analysis for Financial News** ([ankurzing/sentiment-analysis-for-financial-news](https://www.kaggle.com/datasets/ankurzing/sentiment-analysis-for-financial-news)).
4. **Manual Extraction**: You can also copy-paste news from **Reuters**, **Bloomberg**, or **Yahoo Finance** directly into the dashbaord.

## Installation & Run Commands

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
2. **Download spaCy model**:
   ```bash
   python -m spacy download en_core_web_sm
   ```
3. **Launch the dashboard**:
   ```bash
   streamlit run app.py
   ```

## Structure
- `app.py`: Streamlit UI.
- `src/`: Core NLP logic.
  - `preprocessing.py`: Text cleaning and segmentation.
  - `summarizer.py`: Extractive and Abstractive algorithms.
  - `ner_keywords.py`: Entity and keyword extraction.
  - `evaluator.py`: ROUGE scores.
- `data/`: Folder for sample financial documents.
