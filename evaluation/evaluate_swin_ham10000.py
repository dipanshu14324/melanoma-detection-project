from pathlib import Path
import json
import numpy as np
import pandas as pd
import tensorflow as tf

from tensorflow.keras import layers, models

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)


# ============================================================
# CUSTOM LAYERS USED BY TRAINED SWIN MODEL
# ============================================================

@tf.keras.utils.register_keras_serializable(
    package="HAM10000"
)
class PatchEmbedding(layers.Layer):

    def __init__(
        self,
        embed_dim,
        patch_size,
        **kwargs
    ):

        super().__init__(**kwargs)

        self.embed_dim = embed_dim
        self.patch_size = patch_size

        self.projection = layers.Conv2D(
            filters=embed_dim,
            kernel_size=patch_size,
            strides=patch_size,
            padding="valid"
        )

    def call(self, inputs):

        x = self.projection(inputs)

        batch_size = tf.shape(x)[0]
        height = tf.shape(x)[1]
        width = tf.shape(x)[2]

        x = tf.reshape(
            x,
            [
                batch_size,
                height * width,
                self.embed_dim
            ]
        )

        return x

    def get_config(self):

        config = super().get_config()

        config.update({
            "embed_dim": self.embed_dim,
            "patch_size": self.patch_size
        })

        return config


@tf.keras.utils.register_keras_serializable(
    package="HAM10000"
)
class LightweightSwinBlock(layers.Layer):

    def __init__(
        self,
        embed_dim,
        num_heads,
        mlp_dim,
        dropout_rate=0.1,
        **kwargs
    ):

        super().__init__(**kwargs)

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.mlp_dim = mlp_dim
        self.dropout_rate = dropout_rate

        self.norm1 = layers.LayerNormalization(
            epsilon=1e-5
        )

        self.attention = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=embed_dim // num_heads,
            dropout=dropout_rate
        )

        self.dropout1 = layers.Dropout(
            dropout_rate
        )

        self.norm2 = layers.LayerNormalization(
            epsilon=1e-5
        )

        self.mlp = models.Sequential([
            layers.Dense(
                mlp_dim,
                activation=tf.nn.gelu
            ),

            layers.Dropout(
                dropout_rate
            ),

            layers.Dense(
                embed_dim
            ),

            layers.Dropout(
                dropout_rate
            )
        ])

    def call(
        self,
        inputs,
        training=False
    ):

        x = self.norm1(inputs)

        attention_output = self.attention(
            x,
            x,
            training=training
        )

        x = (
            inputs
            + self.dropout1(
                attention_output,
                training=training
            )
        )

        y = self.norm2(x)

        y = self.mlp(
            y,
            training=training
        )

        return x + y

    def get_config(self):

        config = super().get_config()

        config.update({
            "embed_dim": self.embed_dim,
            "num_heads": self.num_heads,
            "mlp_dim": self.mlp_dim,
            "dropout_rate": self.dropout_rate
        })

        return config


# ============================================================
# HAM10000 - SWIN TRANSFORMER TEST EVALUATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_READY_DIR = (
    ROOT
    / "data"
    / "processed"
    / "HAM10000"
    / "model_ready"
)

SPLIT_FILE = (
    ROOT
    / "data"
    / "processed"
    / "HAM10000"
    / "metadata"
    / "dataset_split_ham10000.csv"
)

MODEL_PATH = (
    ROOT
    / "results"
    / "HAM10000"
    / "checkpoints"
    / "SwinTransformer_best.keras"
)

RESULTS_DIR = (
    ROOT
    / "results"
    / "HAM10000"
)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

CSV_RESULT = (
    RESULTS_DIR
    / "SwinTransformer_test_results.csv"
)

JSON_RESULT = (
    RESULTS_DIR
    / "SwinTransformer_test_results.json"
)

BATCH_SIZE = 16


# ============================================================
# START
# ============================================================

print("=" * 70)
print("HAM10000 - SWIN TRANSFORMER TEST EVALUATION")
print("=" * 70)


# ============================================================
# CHECK MODEL
# ============================================================

print()
print("CHECKING MODEL")
print("-" * 70)

print(
    f"Model path: {MODEL_PATH}"
)

if not MODEL_PATH.exists():

    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )

print("Model exists: YES")


# ============================================================
# LOAD DATASET SPLIT
# ============================================================

print()
print("LOADING DATASET SPLIT")
print("-" * 70)

df = pd.read_csv(
    SPLIT_FILE
)

required_columns = [
    "image_id",
    "binary_label",
    "split"
]

missing_columns = [
    col
    for col in required_columns
    if col not in df.columns
]

if missing_columns:

    raise ValueError(
        f"Missing columns: {missing_columns}"
    )


test_df = df[
    df["split"] == "test"
].copy()

print(
    f"Test samples: {len(test_df)}"
)


# ============================================================
# LOAD TEST DATA
# ============================================================

print()
print("LOADING TEST DATA")
print("-" * 70)

images = []
labels = []
image_ids = []

for row in test_df.itertuples(
    index=False
):

    image_id = str(
        row.image_id
    )

    image_path = (
        MODEL_READY_DIR
        / f"{image_id}.npy"
    )

    if not image_path.exists():

        print(
            f"Missing image: {image_id}"
        )

        continue

    try:

        image = np.load(
            image_path,
            allow_pickle=False
        )

        image = image.astype(
            np.float32
        )

        if image.shape != (
            224,
            224,
            3
        ):

            raise ValueError(
                f"Unexpected shape: {image.shape}"
            )

        images.append(image)

        labels.append(
            int(row.binary_label)
        )

        image_ids.append(
            image_id
        )

    except Exception as e:

        print(
            f"Failed {image_id}: {e}"
        )


X_test = np.asarray(
    images,
    dtype=np.float32
)

y_test = np.asarray(
    labels,
    dtype=np.int32
)


print(
    f"Loaded test images: {len(X_test)}"
)

print(
    f"X_test shape: {X_test.shape}"
)

print(
    f"y_test shape: {y_test.shape}"
)


if len(X_test) == 0:

    raise ValueError(
        "No test images were loaded."
    )


# ============================================================
# LOAD MODEL
# ============================================================

print()
print("LOADING SWIN TRANSFORMER")
print("-" * 70)

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

print(
    "Model loaded successfully."
)


# ============================================================
# PREDICTIONS
# ============================================================

print()
print("GENERATING TEST PREDICTIONS")
print("-" * 70)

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

print()
print("CALCULATING METRICS")
print("-" * 70)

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
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_test,
    y_prediction,
    labels=[0, 1]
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
print("=" * 70)
print("SWIN TRANSFORMER - HAM10000 TEST RESULTS")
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

print()

print("CONFUSION MATRIX")

print(cm)

print()

print(f"TN = {tn}")
print(f"FP = {fp}")
print(f"FN = {fn}")
print(f"TP = {tp}")


# ============================================================
# SAVE RESULTS
# ============================================================

results = {

    "Model": "SwinTransformer",

    "Dataset": "HAM10000",

    "Accuracy": float(
        accuracy
    ),

    "Precision": float(
        precision
    ),

    "Sensitivity": float(
        sensitivity
    ),

    "Specificity": float(
        specificity
    ),

    "F1-Score": float(
        f1
    ),

    "ROC-AUC": float(
        roc_auc
    ),

    "TN": int(tn),

    "FP": int(fp),

    "FN": int(fn),

    "TP": int(tp),

    "Test_Samples": int(
        len(y_test)
    )
}


results_df = pd.DataFrame(
    [results]
)

results_df.to_csv(
    CSV_RESULT,
    index=False
)


with open(
    JSON_RESULT,
    "w",
    encoding="utf-8"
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
    f"CSV result  : {CSV_RESULT}"
)

print(
    f"JSON result : {JSON_RESULT}"
)

print()

print("No training was performed.")
print("Best Swin checkpoint was evaluated.")