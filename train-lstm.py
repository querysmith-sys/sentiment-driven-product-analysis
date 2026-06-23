import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, Bidirectional, LSTM, Dense, Dropout

# 1. Load the dataset
def parse_data(file_path):
    for line in open(file_path, 'r'):
        yield json.loads(line)

# Make sure the file name matches exactly what you downloaded
data = list(parse_data('./datasets/Ecommerce_Sarcasm_Headlines_Dataset.json'))

sentences = [item['headline'] for item in data]
labels = [item['is_sarcastic'] for item in data]

# # --- THE FIX: Inject Product Sarcasm Patterns into Training ---
# product_boosters = [
#     ("The phone battery lasts a whole 10 minutes, absolutely brilliant.", 1),
#     ("It crashed three times during my first use. Truly a masterpiece.", 1),
#     ("The customer service team hung up on me. So helpful.", 1),
#     ("Waited two weeks for shipping just to get a broken item. Wonderful.", 1),
#     ("The laptop gets so hot it can fry an egg, amazing feature.", 1),
#     ("I love how the software updates completely delete all my files.", 1),
#     ("The shirt shrunk to doll-size after one wash. Outstanding quality.", 1),
#     ("The headphones snap in half if you look at them wrong. Simply fantastic.", 1)
# ]

# Duplicate them 50 times so the neural network actually notices the pattern weight
# for text, label in product_boosters:
#     for _ in range(50):
#         sentences.append(text)
#         labels.append(label)

# Convert labels to a numpy array
labels = np.array(labels)

# 2. Split into Training and Testing sets (80% train, 20% test)
train_sentences, test_sentences, train_labels, test_labels = train_test_split(
    sentences, labels, test_size=0.2, random_state=42
)

# 3. Parameters for Text Processing
vocab_size = 10000      # Keep the top 10,000 most frequent words
max_length = 32         # Maximum length of a review sentence
trunc_type = 'post'     # Cut off words at the end if longer than max_length
padding_type = 'post'   # Add zeros at the end if shorter than max_length
oov_tok = "<OOV>"       # Out Of Vocabulary token for unseen words

# 4. Tokenize the text (Turn words into numbers)
tokenizer = Tokenizer(num_words=vocab_size, oov_token=oov_tok)
tokenizer.fit_on_texts(train_sentences)

# Convert sentences to sequences of numbers
train_sequences = tokenizer.texts_to_sequences(train_sentences)
test_sequences = tokenizer.texts_to_sequences(test_sentences)

# 5. Pad sequences so they all have the exact same length (32 dimensions)
train_padded = pad_sequences(train_sequences, maxlen=max_length, padding=padding_type, truncating=trunc_type)
test_padded = pad_sequences(test_sequences, maxlen=max_length, padding=padding_type, truncating=trunc_type)

print(f"Data loaded successfully!")
print(f"Training shapes: {train_padded.shape}")
print(f"Testing shapes: {test_padded.shape}")





# 1. Define the Neural Network Architecture
embedding_dim = 64  # Size of the word vectors

model = Sequential([
    # Layer 1: Word Embeddings (converts token numbers into continuous vectors)
    Embedding(vocab_size, embedding_dim, input_length=max_length),
    
    # Layer 2: Bidirectional LSTM (reads left-to-right AND right-to-left to catch context)
    Bidirectional(LSTM(64, return_sequences=False)),
    
    # Layer 3: Dense hidden layer with regularization to prevent overfitting
    Dense(64, activation='relu'),
    Dropout(0.5),
    
    # Layer 4: Output Layer (Sigmoid outputs a probability between 0 and 1)
    Dense(1, activation='sigmoid')
])

# 2. Compile the Model
model.compile(
    loss='binary_crossentropy', 
    optimizer='adam', 
    metrics=['accuracy']
)

model.summary()

# 3. Train the Model (3 Epochs is perfect for a quick, accurate run)
num_epochs = 3
print("\nStarting Training...")

history = model.fit(
    train_padded, 
    train_labels, 
    epochs=num_epochs, 
    validation_data=(test_padded, test_labels),
    verbose=1
)

# 4. Save the trained model and tokenizea weights so we can use them in our main app
model.save('sarcasm_lstm_model.keras')

import pickle
with open('tokenizer.pickle', 'wb') as handle:
    pickle.dump(tokenizer, handle, protocol=pickle.HIGHEST_PROTOCOL)

print("\nModel and Tokenizer saved successfully as 'sarcasm_lstm_model.keras' and 'tokenizer.pickle'!")