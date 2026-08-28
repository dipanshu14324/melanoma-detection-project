from pathlib import Path
import json
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)


# ============================================================
# HAM10000 - DENSENET121 TEST EVALUATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

BASE_DIR = ROOT / "data" / "processed" / "HAM10000"

METADATA_DIR = BASE_DIR / "metadata"
MODEL_READY_DIR = BASE_DIR / "model_ready"

RESULTS_DIR = ROOT / "results" / "HAM10000"
CHECKPOINT_DIR = RESULTS_DIR / "checkpoints"

SPLIT_FILE = (
    METADATA_DIR /
    "dataset_split_ham10000.csv"
)

MODEL_PATH = (
    CHECKPOINT_DIR /
    "DenseNet121_best.keras"
)

CSV_OUTPUT = (
    RESULTS_DIR /
    "DenseNet121_test_results.csv"
)

JSON_OUTPUT = (
    RESULTS_DIR /
    "DenseNet121_test_results.json"
)

BATCH_SIZE = 32


print("=" * 70)
print("HAM10000 - DENSENET121 TEST EVALUATION")
print("=" * 70)


# ============================================================
# LOAD DATASET SPLIT
# ============================================================

print()
print("TEST DATASET")
print("-" * 70)

df = pd.read_csv(SPLIT_FILE)

test_df = df[
    df["split"] == "test"
].copy()

print(
    f"Total test samples : {len(test_df)}"
)

print(
    test_df["binary_label"].value_counts()
)


# ============================================================
# LOAD TEST IMAGES
# ============================================================

print()
print("LOADING TEST DATA")
print("-" * 70)

X_test = []
y_test = []

missing = 0

for row in test_df.itertuples(index=False):

    image_id = str(row.image_id)

    label = int(row.binary_label)

    image_path = (
        MODEL_READY_DIR /
        f"{image_id}.npy"
    )

    if not image_path.exists():

        missing += 1

        print(
            f"Missing: {image_id}"
        )

        continue

    image = np.load(
        image_path,
        allow_pickle=False
    ).astype(np.float32)

    if image.shape != (224, 224, 3):

        raise ValueError(
            f"Unexpected shape for "
            f"{image_id}: {image.shape}"
        )

    X_test.append(image)
    y_test.append(label)


X_test = np.asarray(
    X_test,
    dtype=np.float32
)

y_test = np.asarray(
    y_test,
    dtype=np.int32
)


print(
    f"X_test shape: {X_test.shape}"
)

print(
    f"y_test shape: {y_test.shape}"
)

print(
    f"Missing images: {missing}"
)


# ============================================================
# LOAD MODEL
# ============================================================

print()
print("LOADING MODEL")
print("-" * 70)

print(
    f"Model: {MODEL_PATH}"
)

if not MODEL_PATH.exists():

    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )


model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

print()
print("Model loaded successfully.")


# ============================================================
# GENERATE PREDICTIONS
# ============================================================

print()
print("GENERATING PREDICTIONS")
print("-" * 70)

y_prob = model.predict(
    X_test,
    batch_size=BATCH_SIZE,
    verbose=1
)

y_prob = y_prob.ravel()

# Standard threshold
threshold = 0.5

y_pred = (
    y_prob >= threshold
).astype(int)


# ============================================================
# CALCULATE METRICS
# ============================================================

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

TN = int(cm[0, 0])
FP = int(cm[0, 1])
FN = int(cm[1, 0])
TP = int(cm[1, 1])


# ============================================================
# SPECIFICITY
# ============================================================

if (TN + FP) > 0:

    specificity = TN / (
        TN + FP
    )

else:

    specificity = 0.0


# ============================================================
# DISPLAY RESULTS
# ============================================================

print()
print("=" * 70)
print("DENSENET121 RESULTS")
print("=" * 70)

print(
    f"Accuracy    : {accuracy:.4f} "
    f"({accuracy * 100:.2f}%)"
)

print(
    f"Precision   : {precision:.4f} "
    f"({precision * 100:.2f}%)"
)

print(
    f"Sensitivity : {sensitivity:.4f} "
    f"({sensitivity * 100:.2f}%)"
)

print(
    f"Specificity : {specificity:.4f} "
    f"({specificity * 100:.2f}%)"
)

print(
    f"F1-score    : {f1:.4f} "
    f"({f1 * 100:.2f}%)"
)

print(
    f"ROC-AUC     : {roc_auc:.4f} "
    f"({roc_auc * 100:.2f}%)"
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

print()
print("CONFUSION MATRIX")
print("-" * 70)

print(cm)

print()
print(f"TN = {TN}")
print(f"FP = {FP}")
print(f"FN = {FN}")
print(f"TP = {TP}")


# ============================================================
# SAVE RESULTS
# ============================================================

results = {

    "Model": "DenseNet121",

    "Accuracy": float(accuracy),

    "Precision": float(precision),

    "Sensitivity": float(sensitivity),

    "Specificity": float(specificity),

    "F1-score": float(f1),

    "ROC-AUC": float(roc_auc),

    "TN": TN,

    "FP": FP,

    "FN": FN,

    "TP": TP
}


# ============================================================
# SAVE CSV
# ============================================================

results_df = pd.DataFrame(
    [results]
)

results_df.to_csv(
    CSV_OUTPUT,
    index=False
)


# ============================================================
# SAVE JSON
# ============================================================

with open(
    JSON_OUTPUT,
    "w"
) as f:

    json.dump(
        results,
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
print(
    f"CSV saved: {CSV_OUTPUT}"
)

print(
    f"JSON saved: {JSON_OUTPUT}"
)

print()
print("Done.")
