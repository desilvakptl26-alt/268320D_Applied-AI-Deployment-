import joblib
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model

# Load trained model
model = load_model("models/predictive_maintenance_model.keras")

# Load scaler
scaler = joblib.load("models/scaler.pkl")


def predict_machine_failure(features):
    """
    Predict machine failure.
    """

    feature_names = [
        "Type",
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]"
    ]

    data = pd.DataFrame([features], columns=feature_names)

    data = scaler.transform(data)

    probability = model.predict(data, verbose=0)[0][0]

    prediction = int(probability >= 0.5)

    return prediction, probability


if __name__ == "__main__":

    sample = [
        2,
        298.1,
        308.6,
        1551,
        42.8,
        0
    ]

    prediction, probability = predict_machine_failure(sample)

    print("Prediction :", prediction)
    print("Probability:", probability)