from preprocess import encode_text
import tkinter as tk
from tensorflow import keras
from preprocess import encode_text

# Load model
model = keras.models.load_model("../model/sentiment_model.h5")

def predict_sentiment():
    text = entry.get()
    if text.strip() == "":
        result_label.config(text="Please enter text")
        return
    
    data = encode_text(text)
    pred = model.predict(data)[0][0]

    if pred > 0.5:
        result_label.config(text="Positive 😊")
    else:
        result_label.config(text="Negative 😞")

# UI
root = tk.Tk()
root.title("Sentiment Analyzer")
root.geometry("400x200")

tk.Label(root, text="Enter Text:", font=("Arial", 12)).pack(pady=10)

entry = tk.Entry(root, width=40)
entry.pack(pady=5)

tk.Button(root, text="Analyze", command=predict_sentiment).pack(pady=10)

result_label = tk.Label(root, text="", font=("Arial", 14))
result_label.pack(pady=10)

root.mainloop()
# Run GUI directly