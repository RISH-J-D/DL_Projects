import joblib

model = joblib.load("../model/news_model.pkl")

vectorizer = joblib.load("../model/vectorizer.pkl")

text = input("Enter news text: ")

text_vec = vectorizer.transform([text])

prediction = model.predict(text_vec)

print("Predicted Category:", prediction[0])