import pickle
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import nltk

# Ensure VADER lexicon is downloaded
try:
    sia = SentimentIntensityAnalyzer()
except:
    nltk.download('vader_lexicon')
    sia = SentimentIntensityAnalyzer()

# 1. Load the Custom LSTM Model and Tokenizer
model = tf.keras.models.load_model('sarcasm_lstm_model.keras')

with open('tokenizer.pickle', 'rb') as handle:
    tokenizer = pickle.load(handle)

# 2. Define the Evaluation Dataset (Sarcastic Reviews)
# 1 = Sarcastic (True sentiment is Negative), 0 = Literal/Normal
test_reviews = [
    {"text": "The phone battery lasts a whole 10 minutes, absolutely brilliant.", "label": 1},
    {"text": "It crashed three times during my first use. Truly a masterpiece of engineering.", "label": 1},
    {"text": "The customer service team was so helpful, they hung up on me twice!", "label": 1},
    {"text": "Waited two weeks for shipping just to get a broken item. Wonderful experience.", "label": 1},
    {"text": "The laptop gets so hot it can fry an egg, amazing feature.", "label": 1},
    {"text": "I love how the software updates completely delete all my files. Spectacular.", "label": 1},
    {"text": "The shirt shrunk to doll-size after one wash. Outstanding quality.", "label": 1},
    {"text": "The headphones snap in half if you look at them wrong. Simply fantastic.", "label": 1}
]

# 3. Helper function to get LSTM prediction
def get_lstm_prediction(text):
    # Preprocess the text exactly like training
    sequence = tokenizer.texts_to_sequences([text])
    padded = pad_sequences(sequence, maxlen=32, padding='post', truncating='post')
    
    # Predict probability (0 = Literal, 1 = Sarcastic)
    prob = model.predict(padded, verbose=0)[0][0]
    
    # If model thinks it's sarcastic (prob > 0.5), the intended sentiment is NEGATIVE
    return "NEGATIVE (Sarcasm)" if prob > 0.5 else "POSITIVE/NEUTRAL"

# 4. Helper function to get VADER prediction
def get_vader_prediction(text):
    score = sia.polarity_scores(text)
    # VADER compound score > 0.05 means positive
    return "POSITIVE" if score['compound'] >= 0.05 else "NEGATIVE"

# 5. Run the Side-by-Side Comparison Matrix
print("\n" + "="*80)
print(f"{'REVIEW TEXT':<45} | {'VADER':<12} | {'YOUR LSTM':<18}")
print("="*80)

for item in test_reviews:
    text = item['text']
    vader_pred = get_vader_prediction(text)
    lstm_pred = get_lstm_prediction(text)
    
    # Shorten text clip just for neat console printing
    display_text = text[:42] + "..." if len(text) > 42 else text
    print(f"{display_text:<45} | {vader_pred:<12} | {lstm_pred:<18}")

print("="*80 + "\n")