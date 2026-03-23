from tensorflow import keras

# Load word index
word_index = keras.datasets.imdb.get_word_index()

def encode_text(text):
    words = text.lower().split()
    encoded = [word_index.get(word, 2) for word in words]
    padded = keras.preprocessing.sequence.pad_sequences([encoded], maxlen=200)
    return padded