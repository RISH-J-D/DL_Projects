import numpy as np
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

def load_and_preprocess_data(path):

    text = open(path).read().lower()

    tokenizer = Tokenizer()
    tokenizer.fit_on_texts([text])

    total_words = len(tokenizer.word_index) + 1

    input_sequences = []

    for line in text.split("\n"):
        token_list = tokenizer.texts_to_sequences([line])[0]

        for i in range(1, len(token_list)):
            n_gram = token_list[:i+1]
            input_sequences.append(n_gram)

    max_seq_len = max(len(x) for x in input_sequences)

    input_sequences = np.array(
        pad_sequences(input_sequences, maxlen=max_seq_len, padding='pre')
    )

    X = input_sequences[:, :-1]
    y = input_sequences[:, -1]

    from tensorflow.keras.utils import to_categorical
    y = to_categorical(y, num_classes=total_words)

    return X, y, max_seq_len, total_words, tokenizer