# Predictive Maintenance using Deep Learning

## Project Description

This project develops a deep learning model to predict machine failure using sensor measurements.

The objective is to reduce unexpected machine downtime by predicting failures before they occur.

---

## Dataset

AI4I 2020 Predictive Maintenance Dataset

Features

- Type
- Air Temperature
- Process Temperature
- Rotational Speed
- Torque
- Tool Wear

Target

Machine Failure

---

## Technologies

- Python
- TensorFlow
- Keras
- Scikit-Learn
- Pandas
- NumPy
- Flask
- Git

---

## Project Structure

```
data/
docs/
models/
model_registry/
notebooks/
pipeline/
src/
templates/
static/
```

---

## Model Performance

Accuracy : 92.6%

Recall : 81%

ROC AUC : 0.9504

---

## Running the Project

Install dependencies

```bash
pip install -r requirements.txt
```

Run Flask API

```bash
python src/app.py
```

Run inference

```bash
python src/inference.py
```

---

## Author

Tharindu Lakshan De Silva