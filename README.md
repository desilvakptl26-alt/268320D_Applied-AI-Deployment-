# Predictive Maintenance using Deep Learning

## Project Overview

This project develops a Deep Learning model to predict machine failures using sensor measurements from industrial equipment. The objective is to identify potential failures before they occur, enabling predictive maintenance and reducing unexpected downtime.

---

## Dataset

**AI4I 2020 Predictive Maintenance Dataset**

### Features

- Type
- Air Temperature (K)
- Process Temperature (K)
- Rotational Speed (rpm)
- Torque (Nm)
- Tool Wear (min)

### Target

- Machine Failure (0 = No Failure, 1 = Failure)

---

## Technologies Used

- Python
- TensorFlow / Keras
- Scikit-learn
- Pandas
- NumPy
- Flask
- Joblib
- Git
- GitHub

---

## Project Structure

```
268320D_Advanced_Deep_Learning_Project/

├── data/
├── deployment/
├── docs/
├── model_registry/
├── models/
├── notebooks/
├── pipeline/
├── src/
├── static/
├── templates/
├── README.md
├── requirements.txt
└── .gitignore
```

---

## Model Performance

| Metric | Value |
|---------|--------|
| Accuracy | **92.6%** |
| Recall | **81.0%** |
| ROC-AUC | **0.9504** |

The model uses:

- StandardScaler
- Deep Neural Network (TensorFlow/Keras)
- EarlyStopping
- Class Weight Balancing

---

## Installation

Clone the repository.

```bash
git clone <your-github-link>
```

Move into the project directory.

```bash
cd 268320D_Advanced_Deep_Learning_Project
```

Install dependencies.

```bash
pip install -r requirements.txt
```

---

## Running the Project

### Train the model

```bash
python src/train.py
```

### Evaluate the model

```bash
python src/evaluate.py
```

### Run inference

```bash
python src/inference.py
```

### Start the Flask API

```bash
python src/app.py
```

---

## Model Registry

The project includes a simple model registry.

Models are automatically stored as:

```
model_registry/
    approved/
    rejected/
```

Each registered model contains:

- Trained model
- Scaler
- Metadata

---

## Deployment

The trained model is deployed using a Flask REST API.

Example endpoint:

```
POST /predict
```

Returns

```json
{
    "prediction": 0,
    "probability": 0.00019
}
```

---

## CI/CD

The repository includes a GitHub Actions workflow for automated project validation.

Workflow location:

```
.github/workflows/python.yml
```

---

## Documentation

Additional documentation is available in the **docs/** folder.

- Technical Decision Note
- Architecture Diagram

---

## Author

**Tharindu Lakshan De Silva**

University of Moratuwa

MSc in Data Science & Artificial Intelligence

BSc (Hons) Mechanical Engineering

---

## License

This project was developed for academic purposes as part of the 268320D Applied AI / Advanced Deep Learning coursework.