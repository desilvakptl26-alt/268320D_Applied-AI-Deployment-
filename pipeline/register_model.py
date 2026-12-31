import os
import json
import shutil
from datetime import datetime

# Approval thresholds
MIN_ACCURACY = 0.92
MIN_RECALL = 0.75

def get_next_version(folder):
    """Get the next version number (v1, v2, v3...)."""
    os.makedirs(folder, exist_ok=True)

    versions = [
        d for d in os.listdir(folder)
        if d.startswith("v") and os.path.isdir(os.path.join(folder, d))
    ]

    if not versions:
        return "v1"

    latest = max(int(v[1:]) for v in versions)
    return f"v{latest + 1}"


def register_model(
    accuracy,
    recall,
    roc_auc,
    model_path="../models/predictive_maintenance_model.keras",
    scaler_path="../models/scaler.pkl",
):

    approved = (
        accuracy >= MIN_ACCURACY and
        recall >= MIN_RECALL
    )

    base_folder = (
        "model_registry/approved"
        if approved
        else "model_registry/rejected"
    )

    version = get_next_version(base_folder)

    save_folder = os.path.join(base_folder, version)
    os.makedirs(save_folder)

    shutil.copy(model_path, save_folder)
    shutil.copy(scaler_path, save_folder)

    metadata = {
        "version": version,
        "accuracy": accuracy,
        "recall": recall,
        "roc_auc": roc_auc,
        "approved": approved,
        "registered_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    with open(os.path.join(save_folder, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=4)

    print("=" * 50)
    print("MODEL APPROVED" if approved else "MODEL REJECTED")
    print(f"Version: {version}")
    print(f"Saved to: {save_folder}")
    print("=" * 50)

if __name__ == "__main__":

    register_model(
        accuracy=0.926,
        recall=0.81,
        roc_auc=0.9504
    )