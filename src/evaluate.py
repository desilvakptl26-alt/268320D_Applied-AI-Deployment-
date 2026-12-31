import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_auc_score,
    RocCurveDisplay,
)

from sklearn.model_selection import train_test_split

from tensorflow.keras.models import load_model


# ==========================
# Load Dataset
# ==========================

data = pd.read_csv("data/ai4i2020.csv")

data["Type"] = data["Type"].map(
    {
        "L": 0,
        "M": 1,
        "H": 2,
    }
)

X = data[
    [
        "Type",
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
    ]
]

y = data["Machine failure"]


# ==========================
# Split
# ==========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.20,
    random_state=42,
    stratify=y_train,
)


# ==========================
# Load Scaler
# ==========================

scaler = joblib.load("models/scaler.pkl")

X_test = scaler.transform(X_test)


# ==========================
# Load Model
# ==========================

model = load_model("models/predictive_maintenance_model.keras")


# ==========================
# Evaluate
# ==========================

loss, accuracy = model.evaluate(X_test, y_test, verbose=0)

print("Test Loss :", loss)
print("Test Accuracy :", accuracy)


# ==========================
# Predictions
# ==========================

probabilities = model.predict(X_test)

predictions = (probabilities > 0.5).astype(int)


# ==========================
# Classification Report
# ==========================

print(classification_report(y_test, predictions))


# ==========================
# ROC AUC
# ==========================

auc = roc_auc_score(y_test, probabilities)

print("ROC AUC Score:", auc)


# ==========================
# Confusion Matrix
# ==========================

cm = confusion_matrix(y_test, predictions)

ConfusionMatrixDisplay(cm).plot()

plt.show()


# ==========================
# ROC Curve
# ==========================

RocCurveDisplay.from_predictions(
    y_test,
    probabilities,
)

plt.show()