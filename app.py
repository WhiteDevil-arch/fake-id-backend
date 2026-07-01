from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

model = joblib.load("model.pkl")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json

    followers = data.get("followers", 0)
    following = data.get("following", 0)
    posts = data.get("posts", 0)
    ask_money = data.get("ask_money", 0)

    features = np.array([[followers, following, posts, ask_money]])

    proba = model.predict_proba(features)[0]
    fake_probability = float(proba[1])
    result = 1 if fake_probability > 0.5 else 0

    return jsonify({
    "fake": int(result),
    "confidence": round(fake_probability * 100, 2)
})

   

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)