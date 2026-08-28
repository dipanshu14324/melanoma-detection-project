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

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "results" / "PH2" / "checkpoints" / "EfficientNetV2_best.keras"
METADATA = ROOT / "data" / "processed" / "PH2" / "metadata" / "dataset_split_ph2.csv"
MODEL_READY = ROOT / "data" / "processed" / "PH2" / "model_ready"

RESULTS = ROOT / "results" / "PH2"

print("=" * 70)
print("PH2 - EFFICIENTNETV2 TEST EVALUATION")
print("=" * 70)

print("\nCHECKING MODEL")
print("-" * 70)
print("Model path:", MODEL_PATH)
print("Model exists:", MODEL_PATH.exists())

print("\nLOADING DATASET SPLIT")
print("-" * 70)

df = pd.read_csv(METADATA)
test_df = df[df["split"] == "test"].copy()

print("Test samples:", len(test_df))

print("\nTEST CLASS DISTRIBUTION")
print(test_df["binary_class"].value_counts())

print("\nLOADING TEST DATA")
print("-" * 70)

X_test = []
y_test = []

for _, row in test_df.iterrows():

    npy_path = MODEL_READY / f"{row['image']}.npy"

    if npy_path.exists():
        X_test.append(np.load(npy_path))
        y_test.append(int(row["binary_label"]))

X_test = np.array(X_test, dtype=np.float32)
y_test = np.array(y_test, dtype=np.int32)

print("Loaded test images:", len(X_test))
print("X_test shape:", X_test.shape)
print("y_test shape:", y_test.shape)

print("\nLOADING EFFICIENTNETV2")
print("-" * 70)

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

print("Model loaded successfully.")

print("\nGENERATING TEST PREDICTIONS")
print("-" * 70)

y_prob = model.predict(
    X_test,
    batch_size=32,
    verbose=1
).ravel()

y_pred = (y_prob >= 0.5).astype(int)

print("\nCALCULATING METRICS")
print("-" * 70)

accuracy = accuracy_score(y_test, y_pred)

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

auc = roc_auc_score(
    y_test,
    y_prob
)

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1]
)

tn, fp, fn, tp = cm.ravel()

specificity = tn / (tn + fp) if (tn + fp) > 0 else 0

print("\n")
print("=" * 70)
print("EFFICIENTNETV2 - PH2 TEST RESULTS")
print("=" * 70)

print(f"\nAccuracy     : {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"Precision    : {precision:.4f} ({precision*100:.2f}%)")
print(f"Sensitivity  : {sensitivity:.4f} ({sensitivity*100:.2f}%)")
print(f"Specificity  : {specificity:.4f} ({specificity*100:.2f}%)")
print(f"F1-score     : {f1:.4f} ({f1*100:.2f}%)")
print(f"ROC-AUC      : {auc:.4f} ({auc*100:.2f}%)")

print("\nCONFUSION MATRIX")
print(cm)

print("\nTN =", tn)
print("FP =", fp)
print("FN =", fn)
print("TP =", tp)

result = {
    "Model": "EfficientNetV2",
    "Dataset": "PH2",
    "Accuracy": accuracy * 100,
    "Precision": precision * 100,
    "Sensitivity": sensitivity * 100,
    "Specificity": specificity * 100,
    "F1-Score": f1 * 100,
    "ROC-AUC": auc * 100,
    "TN": int(tn),
    "FP": int(fp),
    "FN": int(fn),
    "TP": int(tp)
}

csv_path = RESULTS / "EfficientNetV2_test_results.csv"
json_path = RESULTS / "EfficientNetV2_test_results.json"

pd.DataFrame([result]).to_csv(
    csv_path,
    index=False
)

with open(json_path, "w") as f:
    json.dump(result, f, indent=4)

print("\n")
print("=" * 70)
print("EVALUATION COMPLETE")
print("=" * 70)

print("\nCSV result :", csv_path)
print("JSON result:", json_path)

print("\nNo training was performed.")
print("Best EfficientNetV2 checkpoint was evaluated.")