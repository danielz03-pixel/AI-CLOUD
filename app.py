from flask import Flask, request, jsonify
import joblib
import pandas as pd
import os

app = Flask(__name__)

model = joblib.load("plant_growth_model.pkl")

labels = {
    0: "Poor Growth",
    1: "Moderate Growth",
    2: "Healthy Growth"
}

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json

    df = pd.DataFrame([{
        "soil": data["soil"],
        "temp": data["temp"],
        "humidity": data["humidity"],
        "watered": data["watered"]
    }])

    prediction = int(model.predict(df)[0])

    return jsonify({
        "prediction": prediction,
        "label": labels[prediction]
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
