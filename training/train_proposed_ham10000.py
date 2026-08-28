from pathlib import Path
import json

import numpy as np
import pandas as pd
import tensorflow as tf

from tensorflow.keras import layers, models
from sklearn.utils.class_weight import compute_class_weight


# ============================================================
# HAM10000 - PROPOSED MODEL TRAINING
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

OUTPUT_DIR = (
    ROOT
    / "results"
    / "HAM10000"
)

CHECKPOINT_DIR = (
    OUTPUT_DIR
    / "checkpoints"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

CHECKPOINT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# CONFIGURATION
# ============================================================

IMG_SIZE = (224, 224)

BATCH_SIZE = 32

EPOCHS = 3

MODEL_NAME = "ProposedModel"


# ============================================================
# OUTPUT FILES
# ============================================================

BEST_MODEL = (
    CHECKPOINT_DIR
    / f"{MODEL_NAME}_best.keras"
)

LATEST_MODEL = (
    CHECKPOINT_DIR
    / f"{MODEL_NAME}_latest.keras"
)

FINAL_MODEL = (
    OUTPUT_DIR
    / f"{MODEL_NAME}_final.keras"
)

HISTORY_FILE = (
    OUTPUT_DIR
    / f"{MODEL_NAME}_training_history.json"
)


# ============================================================
# START
# ============================================================

print("=" * 70)
print("HAM10000 - PROPOSED MODEL TRAINING")
print("=" * 70)

print()
print(f"Selected model: {MODEL_NAME}")
print(f"Epoch limit   : {EPOCHS}")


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
        f"Missing required columns: {missing_columns}"
    )


train_df = df[
    df["split"] == "train"
].copy()

val_df = df[
    df["split"] == "validation"
].copy()


print(
    f"Total      : {len(df)}"
)

print(
    f"Train      : {len(train_df)}"
)

print(
    f"Validation : {len(val_df)}"
)


# ============================================================
# CLASS DISTRIBUTION
# ============================================================

print()
print("CLASS DISTRIBUTION")
print("-" * 70)

print("Training:")

print(
    train_df["binary_label"]
    .value_counts()
    .sort_index()
)

print()
print("Validation:")

print(
    val_df["binary_label"]
    .value_counts()
    .sort_index()
)

print()
print("0 = Non-melanoma")
print("1 = Melanoma")


# ============================================================
# LOAD ARRAY
# ============================================================

def load_array(image_id):

    path = (
        MODEL_READY_DIR
        / f"{image_id}.npy"
    )

    if not path.exists():

        raise FileNotFoundError(
            f"Missing model-ready file: {path}"
        )

    image = np.load(
        path,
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
            f"Unexpected image shape for "
            f"{image_id}: {image.shape}"
        )

    return image


# ============================================================
# CREATE DATASET ARRAYS
# ============================================================

def make_dataset(dataframe):

    X = []
    y = []

    for row in dataframe.itertuples(
        index=False
    ):

        X.append(
            load_array(
                str(row.image_id)
            )
        )

        y.append(
            float(row.binary_label)
        )

    X = np.asarray(
        X,
        dtype=np.float32
    )

    y = np.asarray(
        y,
        dtype=np.float32
    )

    return X, y


# ============================================================
# LOAD TRAINING DATA
# ============================================================

print()
print("LOADING TRAINING DATA")
print("-" * 70)

X_train, y_train = make_dataset(
    train_df
)

print(
    f"X_train shape: {X_train.shape}"
)

print(
    f"y_train shape: {y_train.shape}"
)


# ============================================================
# LOAD VALIDATION DATA
# ============================================================

print()
print("LOADING VALIDATION DATA")
print("-" * 70)

X_val, y_val = make_dataset(
    val_df
)

print(
    f"X_val shape: {X_val.shape}"
)

print(
    f"y_val shape: {y_val.shape}"
)


# ============================================================
# CLASS WEIGHTS
# ============================================================

print()
print("CALCULATING CLASS WEIGHTS")
print("-" * 70)

classes = np.unique(
    y_train
)

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train
)

class_weights = {
    int(cls): float(weight)
    for cls, weight in zip(
        classes,
        weights
    )
}

for cls, weight in class_weights.items():

    print(
        f"Class {cls}: {weight:.4f}"
    )


# ============================================================
# PROPOSED MODEL
# ============================================================
#
# Input
#   ↓
# Data Augmentation
#   ↓
# Conv2D 32
#   ↓
# Batch Normalization
#   ↓
# Max Pooling
#   ↓
# Conv2D 64
#   ↓
# Batch Normalization
#   ↓
# Max Pooling
#   ↓
# Conv2D 128
#   ↓
# Batch Normalization
#   ↓
# Max Pooling
#   ↓
# Global Average Pooling
#   ↓
# Dense 128
#   ↓
# Dropout 0.4
#   ↓
# Sigmoid
#
# SAME ARCHITECTURE AS ISIC2018
# ============================================================


def build_proposed_model():

    inputs = layers.Input(
        shape=(
            224,
            224,
            3
        )
    )


    # --------------------------------------------------------
    # DATA AUGMENTATION
    # --------------------------------------------------------

    x = layers.RandomFlip(
        "horizontal_and_vertical"
    )(inputs)

    x = layers.RandomRotation(
        0.1
    )(x)

    x = layers.RandomZoom(
        0.1
    )(x)


    # --------------------------------------------------------
    # BLOCK 1
    # --------------------------------------------------------

    x = layers.Conv2D(
        32,
        kernel_size=3,
        padding="same",
        activation="relu"
    )(x)

    x = layers.BatchNormalization()(x)

    x = layers.MaxPooling2D(
        pool_size=2
    )(x)


    # --------------------------------------------------------
    # BLOCK 2
    # --------------------------------------------------------

    x = layers.Conv2D(
        64,
        kernel_size=3,
        padding="same",
        activation="relu"
    )(x)

    x = layers.BatchNormalization()(x)

    x = layers.MaxPooling2D(
        pool_size=2
    )(x)


    # --------------------------------------------------------
    # BLOCK 3
    # --------------------------------------------------------

    x = layers.Conv2D(
        128,
        kernel_size=3,
        padding="same",
        activation="relu"
    )(x)

    x = layers.BatchNormalization()(x)

    x = layers.MaxPooling2D(
        pool_size=2
    )(x)


    # --------------------------------------------------------
    # GLOBAL FEATURE EXTRACTION
    # --------------------------------------------------------

    x = layers.GlobalAveragePooling2D()(x)


    # --------------------------------------------------------
    # CLASSIFICATION HEAD
    # --------------------------------------------------------

    x = layers.Dense(
        128,
        activation="relu"
    )(x)

    x = layers.Dropout(
        0.4
    )(x)

    outputs = layers.Dense(
        1,
        activation="sigmoid"
    )(x)


    model = models.Model(
        inputs=inputs,
        outputs=outputs,
        name=MODEL_NAME
    )


    # --------------------------------------------------------
    # COMPILE
    # --------------------------------------------------------

    model.compile(

        optimizer=tf.keras.optimizers.Adam(
            learning_rate=1e-4
        ),

        loss="binary_crossentropy",

        metrics=[

            tf.keras.metrics.BinaryAccuracy(
                name="accuracy"
            ),

            tf.keras.metrics.Precision(
                name="precision"
            ),

            tf.keras.metrics.Recall(
                name="sensitivity"
            ),

            tf.keras.metrics.AUC(
                name="roc_auc"
            )

        ]
    )


    return model


# ============================================================
# CREATE MODEL
# ============================================================

print()
print("BUILDING PROPOSED MODEL")
print("-" * 70)

model = build_proposed_model()

model.summary()


# ============================================================
# CALLBACKS
# ============================================================

print()
print("CREATING CALLBACKS")
print("-" * 70)


checkpoint_callback = (
    tf.keras.callbacks.ModelCheckpoint(

        filepath=str(
            BEST_MODEL
        ),

        monitor="val_roc_auc",

        mode="max",

        save_best_only=True,

        verbose=1
    )
)


latest_checkpoint = (
    tf.keras.callbacks.ModelCheckpoint(

        filepath=str(
            LATEST_MODEL
        ),

        save_best_only=False,

        verbose=0
    )
)


early_stopping = (
    tf.keras.callbacks.EarlyStopping(

        monitor="val_roc_auc",

        mode="max",

        patience=2,

        restore_best_weights=True,

        verbose=1
    )
)


# ============================================================
# TRAINING
# ============================================================

print()
print("=" * 70)
print("STARTING PROPOSED MODEL TRAINING")
print("=" * 70)

print()
print(f"Epoch limit: {EPOCHS}")
print("Class weighting: ENABLED")
print("Training augmentation: ENABLED")


history = model.fit(

    X_train,

    y_train,

    validation_data=(
        X_val,
        y_val
    ),

    epochs=EPOCHS,

    batch_size=BATCH_SIZE,

    shuffle=True,

    class_weight=class_weights,

    callbacks=[
        checkpoint_callback,
        latest_checkpoint,
        early_stopping
    ],

    verbose=1
)


# ============================================================
# SAVE FINAL MODEL
# ============================================================

model.save(
    FINAL_MODEL
)


# ============================================================
# SAVE HISTORY
# ============================================================

history_data = {

    key: [
        float(value)
        for value in values
    ]

    for key, values
    in history.history.items()
}


with open(
    HISTORY_FILE,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        history_data,
        f,
        indent=4
    )


# ============================================================
# COMPLETE
# ============================================================

print()
print("=" * 70)
print("PROPOSED MODEL TRAINING COMPLETE")
print("=" * 70)

print()
print(
    f"Best checkpoint  : {BEST_MODEL}"
)

print(
    f"Latest checkpoint: {LATEST_MODEL}"
)

print(
    f"Final model      : {FINAL_MODEL}"
)

print(
    f"Training history : {HISTORY_FILE}"
)

print()
print("Class weighting was used.")
print("Training augmentation was used.")
print("Done.")