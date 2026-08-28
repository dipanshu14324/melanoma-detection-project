
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

# ============================================================
# ISIC 2018 - DENSENET121 TEST SET EVALUATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_READY_DIR = (
    ROOT / "data" / "processed" / "ISIC2018" / "model_ready"
)

SPLIT_FILE = (
    ROOT
    / "data" / "processed" / "ISIC2018"
    / "metadata" / "dataset_split_isic2018.csv"
)

MODEL_FILE = (
    ROOT / "results" / "ISIC2018"
    / "DenseNet121_ISIC2018.keras"
)

RESULT_DIR = (
    ROOT / "results" / "ISIC2018"
)

RESULT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

BATCH_SIZE = 32

print("=" * 60)
print("ISIC 2018 - DENSENET121 TEST SET EVALUATION")
print("=" * 60)

# ============================================================
# LOAD TEST SPLIT
# ============================================================

df = pd.read_csv(SPLIT_FILE)

test_df = df[
    df["split"] == "test"
].copy()

print()
print("TEST DATASET")
print("-" * 60)
print(f"Test images : {len(test_df)}")

print("Class distribution:")
print(
    test_df["binary_label"]
    .value_counts()
    .sort_index()
)

# ============================================================
# LOAD TEST ARRAYS
# ============================================================

X_test = []
y_test = []

print()
print("Loading test images...")
print("-" * 60)

for i, (image_id, label) in enumerate(
    zip(
        test_df["image"],
        test_df["binary_label"]
    ),
    start=1
):

    path = (
        MODEL_READY_DIR
        / f"{image_id}.npy"
    )

    array = np.load(path).astype(
        np.float32
    )

    X_test.append(array)
    y_test.append(float(label))

    if i % 500 == 0 or i == len(test_df):
        print(
            f"Loaded: {i}/{len(test_df)}"
        )

X_test = np.asarray(
    X_test,
    dtype=np.float32
)

y_test = np.asarray(
    y_test,
    dtype=np.int32
)

print()
print(
    f"X_test shape: {X_test.shape}"
)

print(
    f"y_test shape: {y_test.shape}"
)

# ============================================================
# LOAD DENSENET121 MODEL
# ============================================================

print()
print("Loading DenseNet121 model...")
print("-" * 60)

print(MODEL_FILE)

model = tf.keras.models.load_model(
    MODEL_FILE
)

print(
    "Model loaded successfully."
)

# ============================================================
# PREDICTIONS
# ============================================================

print()
print("Generating test predictions...")
print("-" * 60)

y_probability = model.predict(
    X_test,
    batch_size=BATCH_SIZE,
    verbose=1
)

y_probability = (
    y_probability.reshape(-1)
)

y_prediction = (
    y_probability >= 0.5
).astype(np.int32)

# ============================================================
# METRICS
# ============================================================

accuracy = accuracy_score(
    y_test,
    y_prediction
)

precision = precision_score(
    y_test,
    y_prediction,
    zero_division=0
)

sensitivity = recall_score(
    y_test,
    y_prediction,
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_prediction,
    zero_division=0
)

roc_auc = roc_auc_score(
    y_test,
    y_probability
)

# ============================================================
# SPECIFICITY
# ============================================================

cm = confusion_matrix(
    y_test,
    y_prediction
)

tn, fp, fn, tp = cm.ravel()

specificity = (
    tn / (tn + fp)
    if (tn + fp) > 0
    else 0.0
)

# ============================================================
# PRINT RESULTS
# ============================================================

print()
print("=" * 60)
print("DENSENET121 - TEST SET RESULTS")
print("=" * 60)

print()
print(
    f"Accuracy     : {accuracy * 100:.2f}%"
)

print(
    f"Precision    : {precision * 100:.2f}%"
)

print(
    f"Sensitivity  : {sensitivity * 100:.2f}%"
)

print(
    f"Specificity  : {specificity * 100:.2f}%"
)

print(
    f"F1-Score     : {f1 * 100:.2f}%"
)

print(
    f"ROC-AUC      : {roc_auc * 100:.2f}%"
)

print()
print("CONFUSION MATRIX")
print("-" * 60)

print(
    "                 Predicted"
)

print(
    "                 Non-Melanoma  Melanoma"
)

print(
    f"Actual Non-Melanoma       {tn:6d}    {fp:6d}"
)

print(
    f"Actual Melanoma           {fn:6d}    {tp:6d}"
)

# ============================================================
# SAVE RESULTS
# ============================================================

results = pd.DataFrame({
    "Model": ["DenseNet121"],
    "Accuracy (%)": [accuracy * 100],
    "Precision (%)": [precision * 100],
    "Sensitivity (%)": [sensitivity * 100],
    "Specificity (%)": [specificity * 100],
    "F1-Score (%)": [f1 * 100],
    "ROC-AUC (%)": [roc_auc * 100]
})

output_file = (
    RESULT_DIR
    / "DenseNet121_test_results.csv"
)

results.to_csv(
    output_file,
    index=False
)

print()
print("Results saved to:")
print(output_file)

print()
print("Done.")
