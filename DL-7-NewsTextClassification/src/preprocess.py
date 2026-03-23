import pandas as pd

def load_data(path):

    data = pd.read_csv(path)

    texts = data["text"]

    labels = data["label"]

    return texts, labels