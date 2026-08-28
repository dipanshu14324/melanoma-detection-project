from pathlib import Path
import json

import numpy as np
import pandas as pd
import tensorflow as tf

from tensorflow.keras import layers, models
from sklearn.utils.class_weight import compute_class_weight


# ============================================================
# PH2 - PROPOSED MODEL V2 TRAINING
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_READY_DIR = (
    ROOT / "data" / "processed" / "PH2" / "model_ready"
)

SPLIT_FILE = (
    ROOT / "data" / "processed" / "PH2" /
    "metadata" / "dataset_split_ph2.csv"
)

OUTPUT_DIR = ROOT / "results" / "PH2"

CHECKPOINT_DIR = (
    OUTPUT_DIR / "checkpoints"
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

EPOCHS = 30

LEARNING_RATE = 3e-5

MODEL_NAME = "ProposedModel_v2"

SEED = 42

tf.random.set_seed(SEED)
np.random.seed(SEED)


# ============================================================
# START
# ============================================================

print("=" * 70)
print("PH2 - PROPOSED MODEL V2 TRAINING")
print("=" * 70)

print()
print("IMPORTANT:")
print("This is a CLEAN training run.")
print("Old ProposedModel checkpoints will NOT be loaded.")

print()
print("Model:", MODEL_NAME)
print("Epochs:", EPOCHS)
print("Batch size:", BATCH_SIZE)
print("Learning rate:", LEARNING_RATE)


# ============================================================
# LOAD DATASET SPLIT
# ============================================================

df = pd.read_csv(SPLIT_FILE)

train_df = df[
    df["split"] == "train"
].copy()

val_df = df[
    df["split"] == "validation"
].copy()


print()
print("=" * 70)
print("DATASET")
print("=" * 70)

print("Total:", len(df))
print("Train:", len(train_df))
print("Validation:", len(val_df))

print()
print("TRAIN CLASS DISTRIBUTION")
print(train_df["binary_class"].value_counts())

print()
print("VALIDATION CLASS DISTRIBUTION")
print(val_df["binary_class"].value_counts())


# ============================================================
# LOAD IMAGE ARRAY
# ============================================================

def load_array(image_id):

    path = (
        MODEL_READY_DIR /
        f"{image_id}.npy"
    )

    if not path.exists():

        raise FileNotFoundError(
            f"Missing file: {path}"
        )

    return np.load(
        path
    ).astype(
        np.float32
    )


# ============================================================
# CREATE DATASET
# ============================================================

def make_dataset(dataframe):

    X = []
    y = []

    for image_id, label in zip(
        dataframe["image"],
        dataframe["binary_label"]
    ):

        X.append(
            load_array(
                str(image_id)
            )
        )

        y.append(
            float(label)
        )

    return (
        np.asarray(
            X,
            dtype=np.float32
        ),
        np.asarray(
            y,
            dtype=np.float32
        )
    )


# ============================================================
# LOAD TRAINING DATA
# ============================================================

print()
print("=" * 70)
print("LOADING TRAINING DATA")
print("=" * 70)

X_train, y_train = make_dataset(
    train_df
)

print("X_train:", X_train.shape)
print("y_train:", y_train.shape)


# ============================================================
# LOAD VALIDATION DATA
# ============================================================

print()
print("=" * 70)
print("LOADING VALIDATION DATA")
print("=" * 70)

X_val, y_val = make_dataset(
    val_df
)

print("X_val:", X_val.shape)
print("y_val:", y_val.shape)


# ============================================================
# CLASS WEIGHTS
# ============================================================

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


print()
print("=" * 70)
print("CLASS WEIGHTS")
print("=" * 70)

for cls, weight in class_weights.items():

    print(
        f"Class {cls}: {weight:.4f}"
    )


# ============================================================
# PROPOSED MODEL V2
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
        0.05
    )(x)

    x = layers.RandomZoom(
        0.08
    )(x)


    # --------------------------------------------------------
    # BLOCK 1
    # --------------------------------------------------------

    x = layers.Conv2D(
        32,
        3,
        padding="same",
        use_bias=False
    )(x)

    x = layers.BatchNormalization()(x)

    x = layers.Activation(
        "relu"
    )(x)

    x = layers.MaxPooling2D(
        2
    )(x)

    x = layers.Dropout(
        0.10
    )(x)


    # --------------------------------------------------------
    # BLOCK 2
    # --------------------------------------------------------

    x = layers.Conv2D(
        64,
        3,
        padding="same",
        use_bias=False
    )(x)

    x = layers.BatchNormalization()(x)

    x = layers.Activation(
        "relu"
    )(x)

    x = layers.MaxPooling2D(
        2
    )(x)

    x = layers.Dropout(
        0.15
    )(x)


    # --------------------------------------------------------
    # BLOCK 3
    # --------------------------------------------------------

    x = layers.Conv2D(
        128,
        3,
        padding="same",
        use_bias=False
    )(x)

    x = layers.BatchNormalization()(x)

    x = layers.Activation(
        "relu"
    )(x)

    x = layers.MaxPooling2D(
        2
    )(x)

    x = layers.Dropout(
        0.20
    )(x)


    # --------------------------------------------------------
    # BLOCK 4
    # --------------------------------------------------------

    x = layers.Conv2D(
        256,
        3,
        padding="same",
        use_bias=False
    )(x)

    x = layers.BatchNormalization()(x)

    x = layers.Activation(
        "relu"
    )(x)

    x = layers.MaxPooling2D(
        2
    )(x)

    x = layers.Dropout(
        0.25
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
        0.40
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
            learning_rate=LEARNING_RATE
        ),

        loss="binary_crossentropy",

        metrics=[

            "accuracy",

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

model = build_proposed_model()


print()
print("=" * 70)
print("MODEL CREATED")
print("=" * 70)

model.summary()


# ============================================================
# CHECKPOINT PATHS
# ============================================================

best_checkpoint = (
    CHECKPOINT_DIR /
    f"{MODEL_NAME}_best.keras"
)

latest_checkpoint = (
    CHECKPOINT_DIR /
    f"{MODEL_NAME}_latest.keras"
)

history_file = (
    CHECKPOINT_DIR /
    f"{MODEL_NAME}_history.json"
)


# ============================================================
# CLEAN RUN
# ============================================================

print()
print("=" * 70)
print("CLEAN TRAINING")
print("=" * 70)

print()
print("No previous checkpoint will be loaded.")

print(
    "Best checkpoint:",
    best_checkpoint
)


# ============================================================
# CALLBACKS
# ============================================================

callbacks = [

    tf.keras.callbacks.ModelCheckpoint(

        filepath=str(
            best_checkpoint
        ),

        monitor="val_roc_auc",

        mode="max",

        save_best_only=True,

        verbose=1
    ),


    tf.keras.callbacks.ModelCheckpoint(

        filepath=str(
            latest_checkpoint
        ),

        save_best_only=False,

        save_freq="epoch",

        verbose=0
    ),


    tf.keras.callbacks.ReduceLROnPlateau(

        monitor="val_loss",

        factor=0.5,

        patience=2,

        min_lr=1e-7,

        verbose=1
    ),


    tf.keras.callbacks.EarlyStopping(

        monitor="val_roc_auc",

        mode="max",

        patience=5,

        restore_best_weights=True,

        verbose=1
    )
]


# ============================================================
# TRAIN
# ============================================================

print()
print("=" * 70)
print("STARTING PROPOSED MODEL V2 TRAINING")
print("=" * 70)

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

    callbacks=callbacks,

    verbose=1
)


# ============================================================
# SAVE HISTORY
# ============================================================

history_data = {
    key: [
        float(value)
        for value in values
    ]
    for key, values in history.history.items()
}


with open(
    history_file,
    "w"
) as f:

    json.dump(
        history_data,
        f,
        indent=4
    )


# ============================================================
# SAVE FINAL MODEL
# ============================================================

final_model = (
    OUTPUT_DIR /
    f"{MODEL_NAME}_final.keras"
)

model.save(
    final_model
)


# ============================================================
# COMPLETE
# ============================================================

print()
print("=" * 70)
print("PROPOSED MODEL V2 TRAINING COMPLETE")
print("=" * 70)

print()
print("Best checkpoint  :", best_checkpoint)
print("Latest checkpoint:", latest_checkpoint)
print("Final model      :", final_model)
print("History          :", history_file)

print()
print("Class weighting: ENABLED")
print("Training augmentation: ENABLED")
print()
print("DONE.")