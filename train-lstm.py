import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, Bidirectional, LSTM, Dense, Dropout

"""
This script trains a Bidirectional LSTM model to detect sarcasm in product reviews.
it uses Keras a library for building and training deep learning models. The model is trained on a dataset of sarcastic and non-sarcastic product reviews, and it learns to classify new reviews as either sarcastic or not.
step 1: Load the dataset
step 2: processing the text data first by tokenizing where we use tokenizer.fit_on_texts to create a word index based on the frquency of words, it involves cleaning, removing punctuation, and converting to lowercase. Then we convert the text into sequences of integers using tokenizer.texts_to_sequences. 
step 3: neural networks require the input to be of fixed length, so we use pad to have the input of same length
step 4: embedding layer to make the similar words to be in same dimension, it converts sequence of number in to vector
step 5: bi-LSTM learns from the vector to infer the meaning of the text review
step 6: the summary from LSTM goes to dense layer where it compress 128dim into 64, converts negative signal to 0 which helps in understanding complex logic,it deactivates the 50% of neurons to spred its claws over broader board  not in a single piece.
step 7: output layer it converts the 64dim in to single numeric value which is then further compress to give 0 or 1 as probability
step 8: model compiling - we can choose diff algo like adamw-Adam with Weight Decay use when deal with deep network, transformer.
sgd -Stochastic Gradient Descent use when building high stake production model, rmsprop -Root Mean Squared Propagation suitable for text series, can be used as alternate in LSTM intead of adam
step 9:  train and save
"""


# 1. Load the dataset
def parse_data(file_path):
    for line in open(file_path, 'r'):
        yield json.loads(line)

data = list(parse_data('./datasets/Ecommerce_Sarcasm_Headlines_Dataset.json'))

sentences = [item['headline'] for item in data]
labels = [item['is_sarcastic'] for item in data]


# Convert labels to a numpy array
labels = np.array(labels)

# 2. split 80-20 rule
train_sentences, test_sentences, train_labels, test_labels = train_test_split(
    sentences, labels, test_size=0.2, random_state=42
)

# 3. Parameters for Text Processing
vocab_size = 10000      # Keep the top 10,000 most frequent words
max_length = 32         # Maximum length of a review sentence
trunc_type = 'post'     # Cut off words at the end if longer than max_length
padding_type = 'post'   # Add zeros at the end if shorter than max_length
oov_tok = "<OOV>"       # Out Of Vocabulary token for unseen words


tokenizer = Tokenizer(num_words=vocab_size, oov_token=oov_tok)
tokenizer.fit_on_texts(train_sentences)


train_sequences = tokenizer.texts_to_sequences(train_sentences)
test_sequences = tokenizer.texts_to_sequences(test_sentences)


train_padded = pad_sequences(train_sequences, maxlen=max_length, padding=padding_type, truncating=trunc_type)
test_padded = pad_sequences(test_sequences, maxlen=max_length, padding=padding_type, truncating=trunc_type)

print(f"Data loaded successfully!")
print(f"Training shapes: {train_padded.shape}")
print(f"Testing shapes: {test_padded.shape}")





# 1. Define the Neural Network Architecture
embedding_dim = 64 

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

# 3. Train the Model 
num_epochs = 3
print("\nStarting Training...")

history = model.fit(
    train_padded, 
    train_labels, 
    epochs=num_epochs, 
    validation_data=(test_padded, test_labels),
    verbose=1
)


model.save('sarcasm_lstm_model.keras')

import pickle
with open('tokenizer.pickle', 'wb') as handle:
    pickle.dump(tokenizer, handle, protocol=pickle.HIGHEST_PROTOCOL)

print("\nModel and Tokenizer saved successfully as 'sarcasm_lstm_model.keras' and 'tokenizer.pickle'!")