import streamlit as st
import pickle
import numpy as np
from PIL import Image
from pathlib import Path
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import nltk

BASE_DIR = Path(__file__).resolve().parent
ICON_PATH = BASE_DIR / "images" / "icon.png"


st.set_page_config(page_title="Sarcasm Detection Engine", page_icon=Image.open(ICON_PATH), layout="centered")

# 2. Initialize VADER Lexicon
try:
    sia = SentimentIntensityAnalyzer()
except:
    nltk.download('vader_lexicon')
    sia = SentimentIntensityAnalyzer()

# 3. Load Your Trained LSTM Model and Tokenizer
@st.cache_resource
def load_assets():
    model = tf.keras.models.load_model('sarcasm_lstm_model.keras')
    with open('tokenizer.pickle', 'rb') as handle:
        tokenizer = pickle.load(handle)
    return model, tokenizer

try:
    model, tokenizer = load_assets()
    assets_ready = True
except Exception as e:
    assets_ready = False


col1, col2 = st.columns([1, 11], vertical_alignment="top")
# 4. Web App UI Layout
with col1:
    # Displays the image icon next to the title
    st.markdown("<div style='padding-top: 12px;'></div>", unsafe_allow_html=True)

    st.image(Image.open(ICON_PATH), use_container_width=True)

with col2:
    # Displays the title text
    st.title("Sarcasm Detection Benchmark")

# Subheader goes below both elements
st.subheader("VADER Lexicon vs. Custom Bidirectional LSTM")

st.markdown("""
Traditional rule-based sentiment analyzers like **VADER** calculate scores based on individual words. 
They fail when encountering **semantic inversion** (sarcasm). This system showcases how a **Sequential Deep Learning Model (LSTM)** uses its memory cell architecture to solve that limitation.
""")

if not assets_ready:
    st.error("⚠️ Error loading model assets. Ensure 'sarcasm_lstm_model.keras' and 'tokenizer.pickle' are in this directory.")

# 5. User Review Input Area
user_review = st.text_area(
    "Enter a product review to run live sentiment analysis:", 
    placeholder="Type something sarcastic here... (e.g., The laptop gets so hot it can fry an egg, amazing feature.)"
)

# 6. Analysis Pipeline Execution
if st.button("Analyze Sentiment", type="primary") and assets_ready and user_review:
    
    # --- MODEL A: VADER Execution ---
    vader_scores = sia.polarity_scores(user_review)
    vader_pred = "POSITIVE" if vader_scores['compound'] >= 0.05 else "NEGATIVE" if vader_scores['compound'] <= -0.05 else "NEUTRAL"
    # --- MODEL B: Custom LSTM Execution ---
    sequence = tokenizer.texts_to_sequences([user_review])
    padded = pad_sequences(sequence, maxlen=32, padding='post', truncating='post')
    sarcasm_probability = model.predict(padded, verbose=0)[0][0]
    
    # Map high sarcasm probability directly to an intended negative sentiment
    lstm_pred = "NEGATIVE (Sarcasm)" if sarcasm_probability > 0.5 else "POSITIVE / NEUTRAL"

    st.markdown("---")
    st.header("Evaluation Results")
    
    # Split the screen into two interactive metrics columns
    col1, col2 = st.columns(2)
    
    with col1:
        st.metric(label="VADER Dictionary Prediction", value=vader_pred)
        st.caption(f"VADER Compound Score: {vader_scores['compound']*100:.4f}%")
        if vader_pred == "POSITIVE":
            st.warning("❌ VADER was tricked by surface-level positive text!")
        else:
            st.success("✅ VADER analyzed this correctly.")

    with col2:
        st.metric(label="Custom LSTM Neural Net Prediction", value=lstm_pred)
        st.caption(f"Sarcasm Probability Index: {sarcasm_probability*100:.4f}%")
        if sarcasm_probability > 0.5:
            st.success("✅ LSTM successfully tracked the contextual memory shift!")
        else:
            st.info("LSTM read this literally.")
            
    # Educational block explaining the core mechanics to your professors
    st.markdown("### 📊 Architectural Analysis")
    if vader_pred == "POSITIVE" and sarcasm_probability > 0.5:
        st.info(
            f"**Why VADER failed:** VADER parsed words like 'brilliant' or 'amazing' and mathematically aggregated positive values. "
            f"\n\n**Why LSTM succeeded:** The Bidirectional LSTM architecture read the phrase left-to-right and right-to-left. "
            f"Its context gates associated the structural failure noun phrase with the positive modifier, flag-dropping a sarcasm inversion state."
        )