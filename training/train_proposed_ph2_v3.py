from pathlib import Path
import json

import numpy as np
import pandas as pd
import tensorflow as tf

from tensorflow.keras import layers, models, regularizers
from sklearn.utils.class_weight import compute_class_weight


# ============================================================
# PH2 - PROPOSED MODEL V3 TRAINING
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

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

BATCH_SIZE = 16

EPOCHS = 15

SEED = 42

MODEL_NAME = "ProposedModelV3"

LEARNING_RATE = 5e-5


# ============================================================
# REPRODUCIBILITY
# ============================================================

tf.keras.utils.set_random_seed(SEED)

np.random.seed(SEED)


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
print("PH2 - PROPOSED MODEL V3 TRAINING")
print("=" * 70)

print()
print(f"Selected model : {MODEL_NAME}")
print(f"Epoch limit    : {EPOCHS}")
print(f"Batch size     : {BATCH_SIZE}")
print(f"Learning rate  : {LEARNING_RATE}")
print(f"Random seed    : {SEED}")


# ============================================================
# LOAD DATASET SPLIT
# ============================================================

print()
print("LOADING DATASET SPLIT")
print("-" * 70)

df = pd.read_csv(SPLIT_FILE)

required_columns = [
    "image",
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

test_df = df[
    df["split"] == "test"
].copy()


print()
print("DATASET")
print("-" * 70)

print(
    f"Total      : {len(df)}"
)

print(
    f"Train      : {len(train_df)}"
)

print(
    f"Validation : {len(val_df)}"
)

print(
    f"Test       : {len(test_df)}"
)


# ============================================================
# CLASS DISTRIBUTION
# ============================================================

print()
print("CLASS DISTRIBUTION")
print("-" * 70)

print()
print("Training:")

print(
    train_df[
        "binary_label"
    ]
    .value_counts()
    .sort_index()
)

print()
print("Validation:")

print(
    val_df[
        "binary_label"
    ]
    .value_counts()
    .sort_index()
)

print()
print("Test:")

print(
    test_df[
        "binary_label"
    ]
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
            f"Unexpected image shape "
            f"for {image_id}: "
            f"{image.shape}"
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
                str(row.image)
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
# PROPOSED MODEL V3
# ============================================================
#
# Architecture:
#
# Input
#   ↓
# Data Augmentation
#   ↓
# Conv Block 1
#   Conv2D 32
#   BatchNorm
#   ReLU
#   MaxPooling
#   SpatialDropout
#   ↓
# Conv Block 2
#   Conv2D 64
#   BatchNorm
#   ReLU
#   MaxPooling
#   SpatialDropout
#   ↓
# Conv Block 3
#   Conv2D 128
#   BatchNorm
#   ReLU
#   MaxPooling
#   SpatialDropout
#   ↓
# Conv Block 4
#   Conv2D 256
#   BatchNorm
#   ReLU
#   GlobalAveragePooling
#   ↓
# Dense 128 + L2
#   ↓
# Dropout
#   ↓
# Sigmoid
#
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
        "horizontal"
    )(inputs)

    x = layers.RandomRotation(
        0.08
    )(x)

    x = layers.RandomZoom(
        0.10
    )(x)

    x = layers.RandomContrast(
        0.10
    )(x)


    # --------------------------------------------------------
    # CONVOLUTION BLOCK 1
    # --------------------------------------------------------

    x = layers.Conv2D(
        32,
        kernel_size=3,
        padding="same",
        use_bias=False,
        kernel_regularizer=regularizers.l2(
            1e-4
        )
    )(x)

    x = layers.BatchNormalization()(x)

    x = layers.Activation(
        "relu"
    )(x)

    x = layers.MaxPooling2D(
        pool_size=2
    )(x)

    x = layers.SpatialDropout2D(
        0.10
    )(x)


    # --------------------------------------------------------
    # CONVOLUTION BLOCK 2
    # --------------------------------------------------------

    x = layers.Conv2D(
        64,
        kernel_size=3,
        padding="same",
        use_bias=False,
        kernel_regularizer=regularizers.l2(
            1e-4
        )
    )(x)

    x = layers.BatchNormalization()(x)

    x = layers.Activation(
        "relu"
    )(x)

    x = layers.MaxPooling2D(
        pool_size=2
    )(x)

    x = layers.SpatialDropout2D(
        0.15
    )(x)


    # --------------------------------------------------------
    # CONVOLUTION BLOCK 3
    # --------------------------------------------------------

    x = layers.Conv2D(
        128,
        kernel_size=3,
        padding="same",
        use_bias=False,
        kernel_regularizer=regularizers.l2(
            1e-4
        )
    )(x)

    x = layers.BatchNormalization()(x)

    x = layers.Activation(
        "relu"
    )(x)

    x = layers.MaxPooling2D(
        pool_size=2
    )(x)

    x = layers.SpatialDropout2D(
        0.20
    )(x)


    # --------------------------------------------------------
    # CONVOLUTION BLOCK 4
    # --------------------------------------------------------

    x = layers.Conv2D(
        256,
        kernel_size=3,
        padding="same",
        use_bias=False,
        kernel_regularizer=regularizers.l2(
            1e-4
        )
    )(x)

    x = layers.BatchNormalization()(x)

    x = layers.Activation(
        "relu"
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
        activation="relu",
        kernel_regularizer=regularizers.l2(
            1e-4
        )
    )(x)

    x = layers.Dropout(
        0.50
    )(x)

    outputs = layers.Dense(
        1,
        activation="sigmoid"
    )(x)


    # --------------------------------------------------------
    # CREATE MODEL
    # --------------------------------------------------------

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
            learning_rate=LEARNING_RATE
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
print("BUILDING PROPOSED MODEL V3")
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

        patience=4,

        restore_best_weights=True,

        verbose=1
    )
)


reduce_lr = (
    tf.keras.callbacks.ReduceLROnPlateau(

        monitor="val_loss",

        factor=0.5,

        patience=2,

        min_lr=1e-7,

        verbose=1
    )
)


# ============================================================
# TRAINING
# ============================================================

print()
print("=" * 70)
print("STARTING PROPOSED MODEL V3 TRAINING")
print("=" * 70)

print()
print(f"Epoch limit: {EPOCHS}")
print("Class weighting: ENABLED")
print("Training augmentation: ENABLED")
print("L2 regularization: ENABLED")
print("Spatial dropout: ENABLED")
print("ReduceLROnPlateau: ENABLED")
print("Early stopping: ENABLED")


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

        reduce_lr,

        early_stopping

    ],

    verbose=1
)


# ============================================================
# SAVE FINAL MODEL
# ============================================================

print()
print("SAVING FINAL MODEL")
print("-" * 70)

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
# BEST EPOCH
# ============================================================

if "val_roc_auc" in history.history:

    val_auc_values = (
        history.history[
            "val_roc_auc"
        ]
    )

    best_epoch = (
        int(
            np.argmax(
                val_auc_values
            )
        )
        + 1
    )

    best_auc = max(
        val_auc_values
    )

    print()
    print("=" * 70)
    print("BEST VALIDATION RESULT")
    print("=" * 70)

    print(
        f"Best epoch      : {best_epoch}"
    )

    print(
        f"Best val ROC-AUC: {best_auc:.4f}"
    )


# ============================================================
# COMPLETE
# ============================================================

print()
print("=" * 70)
print("PROPOSED MODEL V3 TRAINING COMPLETE")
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
print("Model started from scratch.")
print("Old ProposedModel checkpoints were NOT used.")
print("Done.")