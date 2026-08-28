from pathlib import Path
import json

import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)


# ============================================================
# PH2 - DENSENET121 TEST EVALUATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    ROOT
    / "results"
    / "PH2"
    / "checkpoints"
    / "DenseNet121_best.keras"
)

MODEL_READY_DIR = (
    ROOT
    / "data"
    / "processed"
    / "PH2"
    / "model_ready"
)

SPLIT_FILE = (
    ROOT
    / "data"
    / "processed"
    / "PH2"
    / "metadata"
    / "dataset_split_ph2.csv"
)

OUTPUT_DIR = (
    ROOT
    / "results"
    / "PH2"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# START
# ============================================================

print("=" * 70)
print("PH2 - DENSENET121 TEST EVALUATION")
print("=" * 70)


# ============================================================
# CHECK MODEL
# ============================================================

print()
print("CHECKING MODEL")
print("-" * 70)

print("Model path:", MODEL_PATH)
print("Model exists:", MODEL_PATH.exists())

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )


# ============================================================
# LOAD SPLIT
# ============================================================

print()
print("LOADING DATASET SPLIT")
print("-" * 70)

df = pd.read_csv(SPLIT_FILE)

test_df = df[
    df["split"] == "test"
].copy()

print("Test samples:", len(test_df))

print()
print("TEST CLASS DISTRIBUTION")
print(
    test_df["binary_class"].value_counts()
)


# ============================================================
# LOAD TEST DATA
# ============================================================

print()
print("LOADING TEST DATA")
print("-" * 70)


X_test = []
y_test = []


for image_id, label in zip(
    test_df["image"],
    test_df["binary_label"]
):

    path = (
        MODEL_READY_DIR
        / f"{image_id}.npy"
    )

    if not path.exists():
        raise FileNotFoundError(
            f"Missing file: {path}"
        )

    X_test.append(
        np.load(path).astype(
            np.float32
        )
    )

    y_test.append(
        int(label)
    )


X_test = np.asarray(
    X_test,
    dtype=np.float32
)

y_test = np.asarray(
    y_test,
    dtype=np.int32
)


print("Loaded test images:", len(X_test))
print("X_test shape:", X_test.shape)
print("y_test shape:", y_test.shape)


# ============================================================
# LOAD MODEL
# ============================================================

print()
print("LOADING DENSENET121")
print("-" * 70)

model = tf.keras.models.load_model(
    MODEL_PATH
)

print("Model loaded successfully.")


# ============================================================
# PREDICTIONS
# ============================================================

print()
print("GENERATING TEST PREDICTIONS")
print("-" * 70)

y_prob = model.predict(
    X_test,
    batch_size=16,
    verbose=1
).ravel()

y_pred = (
    y_prob >= 0.5
).astype(int)


# ============================================================
# METRICS
# ============================================================

print()
print("CALCULATING METRICS")
print("-" * 70)


accuracy = accuracy_score(
    y_test,
    y_pred
)

precision = precision_score(
    y_test,
    y_pred,
    zero_division=0
)

sensitivity = recall_score(
    y_test,
    y_pred,
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    zero_division=0
)

roc_auc = roc_auc_score(
    y_test,
    y_prob
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1]
)

TN, FP, FN, TP = cm.ravel()


specificity = (
    TN / (TN + FP)
    if (TN + FP) > 0
    else 0
)


# ============================================================
# PRINT RESULTS
# ============================================================

print()
print("=" * 70)
print("DENSENET121 - PH2 TEST RESULTS")
print("=" * 70)

print()
print(
    f"Accuracy     : {accuracy:.4f} "
    f"({accuracy * 100:.2f}%)"
)

print(
    f"Precision    : {precision:.4f} "
    f"({precision * 100:.2f}%)"
)

print(
    f"Sensitivity  : {sensitivity:.4f} "
    f"({sensitivity * 100:.2f}%)"
)

print(
    f"Specificity  : {specificity:.4f} "
    f"({specificity * 100:.2f}%)"
)

print(
    f"F1-score     : {f1:.4f} "
    f"({f1 * 100:.2f}%)"
)

print(
    f"ROC-AUC      : {roc_auc:.4f} "
    f"({roc_auc * 100:.2f}%)"
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

print()
print("CONFUSION MATRIX")
print(cm)

print()
print("TN =", TN)
print("FP =", FP)
print("FN =", FN)
print("TP =", TP)


# ============================================================
# SAVE CSV
# ============================================================

results = pd.DataFrame([
    {
        "Model": "DenseNet121",
        "Accuracy": accuracy * 100,
        "Precision": precision * 100,
        "Sensitivity": sensitivity * 100,
        "Specificity": specificity * 100,
        "F1-Score": f1 * 100,
        "ROC-AUC": roc_auc * 100,
        "TN": TN,
        "FP": FP,
        "FN": FN,
        "TP": TP
    }
])


csv_path = (
    OUTPUT_DIR /
    "DenseNet121_test_results.csv"
)

results.to_csv(
    csv_path,
    index=False
)


# ============================================================
# SAVE JSON
# ============================================================

json_path = (
    OUTPUT_DIR /
    "DenseNet121_test_results.json"
)


json_results = {
    "Model": "DenseNet121",
    "Dataset": "PH2",
    "Accuracy": float(accuracy),
    "Precision": float(precision),
    "Sensitivity": float(sensitivity),
    "Specificity": float(specificity),
    "F1-Score": float(f1),
    "ROC-AUC": float(roc_auc),
    "TN": int(TN),
    "FP": int(FP),
    "FN": int(FN),
    "TP": int(TP)
}


with open(
    json_path,
    "w"
) as f:

    json.dump(
        json_results,
        f,
        indent=4
    )


# ============================================================
# COMPLETE
# ============================================================

print()
print("=" * 70)
print("EVALUATION COMPLETE")
print("=" * 70)

print()
print("CSV result :", csv_path)
print("JSON result:", json_path)

print()
print("No training was performed.")
print("Best DenseNet121 checkpoint was evaluated.")