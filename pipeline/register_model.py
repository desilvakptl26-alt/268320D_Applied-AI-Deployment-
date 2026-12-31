import os
import json
import shutil
from datetime import datetime

# =====================================================
# Approval Thresholds
# =====================================================
MIN_ACCURACY = 0.92
MIN_RECALL = 0.75


# =====================================================
# Get Next Version
# =====================================================
def get_next_version(folder):
    """
    Get next model version (v1, v2, v3...)
    """

    os.makedirs(folder, exist_ok=True)

    versions = [
        d for d in os.listdir(folder)
        if d.startswith("v") and os.path.isdir(os.path.join(folder, d))
    ]

    if not versions:
        return "v1"

    latest = max(int(v[1:]) for v in versions)

    return f"v{latest + 1}"


# =====================================================
# Register Model
# =====================================================
def register_model(
    accuracy,
    recall,
    roc_auc,
    model_path=None,
    scaler_path=None,
):

    # -------------------------------------------------
    # Project Root
    # -------------------------------------------------

    current_dir = os.path.dirname(os.path.abspath(__file__))

    project_root = os.path.dirname(current_dir)

    # -------------------------------------------------
    # Default Paths
    # -------------------------------------------------

    if model_path is None:
        model_path = os.path.join(
            project_root,
            "models",
            "predictive_maintenance_model.keras",
        )

    if scaler_path is None:
        scaler_path = os.path.join(
            project_root,
            "models",
            "scaler.pkl",
        )

    # -------------------------------------------------
    # Registry Folder
    # -------------------------------------------------

    approved = (
        accuracy >= MIN_ACCURACY
        and recall >= MIN_RECALL
    )

    registry_folder = os.path.join(
        project_root,
        "model_registry",
        "approved" if approved else "rejected",
    )

    version = get_next_version(registry_folder)

    save_folder = os.path.join(registry_folder, version)

    os.makedirs(save_folder, exist_ok=True)

    # -------------------------------------------------
    # Copy Files
    # -------------------------------------------------

    shutil.copy(model_path, save_folder)
    shutil.copy(scaler_path, save_folder)

    # -------------------------------------------------
    # Metadata
    # -------------------------------------------------

    metadata = {
        "version": version,
        "accuracy": accuracy,
        "recall": recall,
        "roc_auc": roc_auc,
        "approved": approved,
        "registered_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    with open(
        os.path.join(save_folder, "metadata.json"),
        "w",
    ) as f:
        json.dump(metadata, f, indent=4)

    print("=" * 50)
    print("MODEL APPROVED" if approved else "MODEL REJECTED")
    print("Version :", version)
    print("Accuracy:", accuracy)
    print("Recall  :", recall)
    print("ROC AUC :", roc_auc)
    print("Saved to:", save_folder)
    print("=" * 50)


# =====================================================
# Main
# =====================================================

if __name__ == "__main__":

    register_model(
        accuracy=0.926,
        recall=0.81,
        roc_auc=0.9504,
    )