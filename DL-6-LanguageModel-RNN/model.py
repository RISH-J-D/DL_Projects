from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, Dense, Bidirectional, LSTM, Dropout

def build_model(total_words, max_seq_len):

    model = Sequential()

    model.add(Embedding(total_words, 128, input_length=max_seq_len-1))

    model.add(Bidirectional(LSTM(128, return_sequences=True)))

    model.add(Dropout(0.3))

    model.add(Bidirectional(LSTM(128)))

    model.add(Dense(128, activation='relu'))

    model.add(Dense(total_words, activation='softmax'))

    model.compile(
        loss='categorical_crossentropy',
        optimizer='adam',
        metrics=['accuracy']
    )

    return model