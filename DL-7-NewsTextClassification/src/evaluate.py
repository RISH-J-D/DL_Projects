import joblib
import pandas as pd

from sklearn.metrics import classification_report

from preprocess import load_data

texts, labels = load_data("../dataset/news.csv")

model = joblib.load("../model/news_model.pkl")

vectorizer = joblib.load("../model/vectorizer.pkl")

X = vectorizer.transform(texts)

pred = model.predict(X)

print(classification_report(labels, pred))