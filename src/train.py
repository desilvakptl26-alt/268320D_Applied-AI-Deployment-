import os
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping


# ==========================================
# Create models folder
# ==========================================
os.makedirs("models", exist_ok=True)

# ==========================================
# Load Dataset
# ==========================================
df = pd.read_csv("data/ai4i2020.csv")

# ==========================================
# Encode Type
# ==========================================
df["Type"] = df["Type"].map({
    "L": 0,
    "M": 1,
    "H": 2
})

# ==========================================
# Features & Target
# ==========================================
X = df[
    [
        "Type",
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]"
    ]
]

y = df["Machine failure"]

# ==========================================
# Train / Validation / Test Split
# ==========================================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.20,
    random_state=42,
    stratify=y_train
)

# ==========================================
# Scaling
# ==========================================
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

joblib.dump(scaler, "models/scaler.pkl")

print("Scaler saved successfully!")

# ==========================================
# Class Weights
# ==========================================
weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(y_train),
    y=y_train
)

class_weights = dict(zip(np.unique(y_train), weights))

print("Class Weights:", class_weights)

# ==========================================
# Build Neural Network
# ==========================================
model = Sequential([
    Dense(64, activation="relu", input_shape=(6,)),
    Dropout(0.30),

    Dense(32, activation="relu"),
    Dropout(0.30),

    Dense(16, activation="relu"),

    Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ==========================================
# Early Stopping
# ==========================================
early_stop = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

# ==========================================
# Train
# ==========================================
history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=50,
    batch_size=32,
    class_weight=class_weights,
    callbacks=[early_stop],
    verbose=1
)

# ==========================================
# Evaluate
# ==========================================
loss, accuracy = model.evaluate(X_test, y_test, verbose=0)

print("\n==============================")
print("Test Loss :", loss)
print("Test Accuracy :", accuracy)
print("==============================")

# ==========================================
# Save Model
# ==========================================
model.save("models/predictive_maintenance_model.keras")

print("\nModel saved successfully!")
print("Training completed!")