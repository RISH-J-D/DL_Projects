from tensorflow.keras.callbacks import EarlyStopping
from preprocessing import load_and_preprocess_data
from model import build_model
import pickle

DATA_PATH = "dataset/text_corpus.txt"

X, y, max_seq_len, total_words, tokenizer = load_and_preprocess_data(DATA_PATH)

model = build_model(total_words, max_seq_len)

early_stop = EarlyStopping(
    monitor='loss',
    patience=3,
    restore_best_weights=True
)

history = model.fit(
    X,
    y,
    epochs=50,
    batch_size=32,
    callbacks=[early_stop]
)

model.save("language_model.h5")

pickle.dump(tokenizer, open("tokenizer.pkl", "wb"))