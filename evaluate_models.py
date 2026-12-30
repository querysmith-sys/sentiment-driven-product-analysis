import pickle
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import nltk

try:
    sia = SentimentIntensityAnalyzer()
except:
    nltk.download('vader_lexicon')
    sia = SentimentIntensityAnalyzer()

# 1. Load the Custom LSTM Model and Tokenizer
model = tf.keras.models.load_model('sarcasm_lstm_model.keras')

with open('tokenizer.pickle', 'rb') as handle:
    tokenizer = pickle.load(handle)

with open('datasets/test.jsonl', 'r', encoding='utf-8') as handle:
    test_rows = [json.loads(line) for line in handle]

test_reviews = []
for label in (1, 0):
    test_reviews.extend([
        {"text": row["headline"], "label": row["is_sarcastic"]}
        for row in test_rows
        if row["is_sarcastic"] == label
    ][:4])

def get_lstm_prediction(text):
    
    sequence = tokenizer.texts_to_sequences([text])
    padded = pad_sequences(sequence, maxlen=32, padding='post', truncating='post')
    
    # Predict probability (0 = Literal, 1 = Sarcastic)
    prob = model.predict(padded, verbose=0)[0][0]
    
    # If model thinks it's sarcastic (prob > 0.5), the intended sentiment is NEGATIVE
    return "NEGATIVE (Sarcasm)" if prob > 0.5 else "POSITIVE/NEUTRAL"

def get_vader_prediction(text):
    score = sia.polarity_scores(text)
    # VADER compound score > 0.05 means positive
    return "POSITIVE" if score['compound'] >= 0.05 else "NEGATIVE"

# 5. Run the Side-by-Side Comparison Matrix
print("\n" + "="*80)
print(f"{'REVIEW TEXT':<45} | {'VADER':<12} | {'LSTM':<18}")
print("="*80)

for item in test_reviews:
    text = item['text']
    vader_pred = get_vader_prediction(text)
    lstm_pred = get_lstm_prediction(text)
    
    display_text = text[:42] + "..." if len(text) > 42 else text
    print(f"{display_text:<45} | {vader_pred:<12} | {lstm_pred:<18}")

print("="*80 + "\n")