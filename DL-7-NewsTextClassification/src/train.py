import pandas as pd
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from preprocess import load_data


print("Loading dataset...")

texts, labels = load_data("dataset/news.csv")

print("Splitting dataset...")

X_train, X_test, y_train, y_test = train_test_split(
    texts, labels, test_size=0.2
)

print("Creating TF-IDF features...")

vectorizer = TfidfVectorizer()

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

print("Training model...")

model = MultinomialNB()

model.fit(X_train_vec, y_train)

print("Evaluating model...")

predictions = model.predict(X_test_vec)

accuracy = accuracy_score(y_test, predictions)

print("Accuracy:", accuracy)

print("Saving model...")

joblib.dump(model, "model/news_model.pkl")
joblib.dump(vectorizer, "model/vectorizer.pkl")

print("Training completed.")