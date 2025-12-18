import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter
import yake
from transformers import pipeline

# -- UI helpers --
def color_sentiment(label):
    colors = {"POSITIVE": "green", "NEGATIVE": "red"}
    emojis = {"POSITIVE": "🟢", "NEGATIVE": "🔴"}
    color = colors.get(label, "orange")
    emoji = emojis.get(label, "🟡")
    return f"<span style='color:{color}'>{emoji} {label.title()}</span>"

# Load models with caching for efficiency
@st.cache_resource
def load_sentiment_model():
    return pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")

sentiment_model = load_sentiment_model()
kw_extractor = yake.KeywordExtractor()

# Sidebar instructions
with st.sidebar:
    st.header("Instructions")
    st.write("""
        - Enter text or upload CSV files containing text data.  
        - Analyze sentiment and extract keywords easily.  
        - Supports single text or batch CSV analysis.
    """)

st.title("Sentiment & Keyword Extraction Web App")

tab1, tab2 = st.tabs(["Single Text Analysis", "Batch CSV Analysis"])

with tab1:
    st.header("Analyze one text at a time")
    col1, col2 = st.columns(2)

    with col1:
        text = st.text_area("Enter text here:")

    with col2:
        if text:
            with st.spinner("Analyzing..."):
                result = sentiment_model(text)[0]
                label = result['label']
                score = result['score']
                keywords = kw_extractor.extract_keywords(text)
                kw_list = [kw[0] for kw in keywords[:10]]

            if text.strip().endswith('?'):
                st.info("Note: Input is a question; sentiment classification may be less certain.")

            st.markdown(f"**Sentiment:** {color_sentiment(label)}", unsafe_allow_html=True)
            st.write(f"Confidence: {score:.2f}")

            if score < 0.6:
                st.warning("Sentiment unclear or ambiguous.")

            st.write(f"Keywords: {', '.join(kw_list)}")

with tab2:
    st.header("Analyze multiple texts from a CSV file")
    uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        st.write("Preview of uploaded file:")
        st.dataframe(df.head())

        text_column = st.selectbox("Select the text column", df.columns)

        if st.button("Analyze"):
            with st.spinner("Analyzing batch..."):
                texts = df[text_column].astype(str).tolist()
                sentiments = sentiment_model(texts, batch_size=16)
                sent_labels = [res['label'] for res in sentiments]
                sent_scores = [res['score'] for res in sentiments]
                sent_counts = Counter(sent_labels)

                st.subheader("Sentiment Distribution")
                st.bar_chart(sent_counts)

                all_keywords = []
                for t in texts:
                    kws = kw_extractor.extract_keywords(t)
                    all_keywords.extend([kw[0] for kw in kws[:5]])  # top 5 per text

                top_keywords = Counter(all_keywords).most_common(20)
                if top_keywords:
                    keywords, counts = zip(*top_keywords)
                    fig, ax = plt.subplots(figsize=(8,6))
                    ax.barh(keywords, counts, color='skyblue')
                    plt.gca().invert_yaxis()
                    plt.xlabel("Frequency")
                    plt.title("Top Keywords in Dataset")
                    st.pyplot(fig)
                else:
                    st.write("No keywords extracted.")
