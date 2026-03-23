import numpy as np
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Load trained model
model = load_model("language_model.h5")

# Load tokenizer
tokenizer = pickle.load(open("tokenizer.pkl","rb"))

max_seq_len = model.input_shape[1] + 1


def predict_top_words(seed_text, model, tokenizer, max_seq_len, top_k=5):

    token_list = tokenizer.texts_to_sequences([seed_text])[0]

    token_list = pad_sequences(
        [token_list],
        maxlen=max_seq_len-1,
        padding='pre'
    )

    predicted = model.predict(token_list, verbose=0)[0]

    top_indices = predicted.argsort()[-top_k:][::-1]

    words = []

    for idx in top_indices:
        words.append(tokenizer.index_word.get(idx, ""))

    return words


# Testing prediction
while True:

    text = input("Enter sentence: ")

    results = predict_top_words(text, model, tokenizer, max_seq_len)

    print("Top Predictions:", results)