import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import joblib

# Simple training data (demo)
data = {
    "followers": [10, 200, 50, 500, 5, 1000],
    "following": [300, 100, 200, 400, 600, 200],
    "posts": [0, 50, 2, 100, 0, 300],
    "ask_money": [1, 0, 0, 0, 1, 0],
    "fake": [1, 0, 1, 0, 1, 0]
}

df = pd.DataFrame(data)

X = df[["followers", "following", "posts", "ask_money"]]
y = df["fake"]

model = RandomForestClassifier()
model.fit(X, y)

joblib.dump(model, "model.pkl")

print("Model trained and saved successfully!")