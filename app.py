import streamlit as st
import pandas as pd
from src.preprocessing import financial_preprocessor
from src.summarizer import extractive_summarize
from src.ner_keywords import extract_entities, extract_keywords, extract_jargon
from src.evaluator import calculate_rouge
import io

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Financial Summarizer Pro",
    layout="wide",
)

# ---------------- GLOBAL CLEAN CSS ----------------
st.markdown("""
<style>

/* REMOVE TOP SPACE */
.block-container {
    padding-top: 0.8rem !important;
    padding-bottom: 1rem !important;
}

/* REMOVE STREAMLIT HEADER */
header[data-testid="stHeader"] {
    display: none;
}

/* REMOVE ALL DEFAULT WHITE BOXES */
div[data-testid="stVerticalBlock"] > div:empty {
    display: none;
}

/* REMOVE TAB BACKGROUND */
div[data-testid="stTabs"] {
    background: transparent !important;
    box-shadow: none !important;
}

div[data-testid="stTabsContent"] {
    background: transparent !important;
    padding: 0 !important;
}

/* FONT */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;900&display=swap');
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* BACKGROUND */
.stApp {
    background: #f8fafc;
}

/* HERO (MINIMAL) */
.hero {
    padding: 0.3rem 0 0.6rem 0;
}
.hero-title {
    font-size: 2rem;
    font-weight: 800;
}
.hero-sub {
    color: #6b7280;
    font-size: 0.9rem;
}

/* CARD (ONLY FOR INPUT) */
.card {
    background: white;
    padding: 1.4rem;
    border-radius: 10px;
    border: 1px solid #f1f5f9;
    margin-bottom: 1rem;
}

/* BUTTON */
.stButton>button {
    width: 100%;
    background: #4f46e5;
    color: white;
    font-weight: 600;
    border-radius: 8px;
    height: 40px;
}
.stButton>button:hover {
    background: #4338ca;
}

/* METRICS */
[data-testid="stMetricValue"] {
    font-size: 1.2rem !important;
    font-weight: 700;
}

</style>
""", unsafe_allow_html=True)

# ---------------- HERO ----------------
st.markdown("""
<div class="hero">
    <div class="hero-title">Financial News Intelligence</div>
</div>
""", unsafe_allow_html=True)

# ---------------- INPUT + CONFIG ----------------
col1, col2 = st.columns([2,1])

with col1:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("Input Data")

    input_type = st.radio("Select Input Type", ["Text", "File"], horizontal=True)

    if input_type == "Text":
        input_text = st.text_area("Paste Financial News", height=180)
    else:
        file = st.file_uploader("Upload .txt file", type=["txt"])
        input_text = io.StringIO(file.getvalue().decode("utf-8")).read() if file else ""

    st.markdown('</div>', unsafe_allow_html=True)

with col2:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("Configuration")

    num_sentences = st.slider("Summary Length", 1, 15, 5)

    process_btn = st.button("Generate Summary")

    st.markdown('</div>', unsafe_allow_html=True)

# ---------------- PROCESS ----------------
if process_btn and input_text:

    with st.spinner("Analyzing financial content..."):
        sentences = financial_preprocessor(input_text)
        entities = extract_entities(input_text)
        keywords = extract_keywords(input_text)
        jargon = extract_jargon(input_text)
        ranked = extractive_summarize(sentences, top_n=num_sentences)
        summary = " ".join([s[0] for s in ranked])
        metrics = calculate_rouge(input_text, summary)

    st.markdown("### Results")

    tab1, tab2, tab3 = st.tabs(["Summary", "Insights", "Metrics"])

    # -------- SUMMARY --------
    with tab1:
        for sent, score in ranked:
            st.write(f"• {sent}")
        st.download_button("Download Summary", summary, "summary.txt")

    # -------- INSIGHTS --------
    with tab2:
        st.subheader("Entities")
        for label, names in entities.items():
            if names:
                st.write(f"{label}: {', '.join(names[:5])}")

        st.subheader("Keywords")
        st.write(", ".join(keywords[:10]))

        st.subheader("Jargon")
        st.write(", ".join(jargon[:10]))

    # -------- METRICS --------
    with tab3:
        c1, c2, c3 = st.columns(3)
        c1.metric("ROUGE-1", f"{metrics['ROUGE-1']:.2f}")
        c2.metric("ROUGE-2", f"{metrics['ROUGE-2']:.2f}")
        c3.metric("ROUGE-L", f"{metrics['ROUGE-L']:.2f}")

elif process_btn:
    st.warning("Please provide input data.")

