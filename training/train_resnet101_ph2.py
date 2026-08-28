from pathlib import Path
import json

import numpy as np
import pandas as pd
import tensorflow as tf

from tensorflow.keras import layers, models
from sklearn.utils.class_weight import compute_class_weight


# ============================================================
# PH2 - RESNET101 TRAINING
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

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# CONFIGURATION
# ============================================================

IMG_SIZE = (224, 224)

BATCH_SIZE = 32

EPOCHS = 10

MODEL_NAME = "ResNet101"


# ============================================================
# START
# ============================================================

print("=" * 70)
print("PH2 - RESNET101 TRAINING")
print("=" * 70)

print()
print(f"Selected model: {MODEL_NAME}")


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
print("DATASET")
print("-" * 70)

print(f"Total      : {len(df)}")
print(f"Train      : {len(train_df)}")
print(f"Validation : {len(val_df)}")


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


# ============================================================
# LOAD ARRAY
# ============================================================

def load_array(image_id):

    path = (
        MODEL_READY_DIR
        / f"{image_id}.npy"
    )

    return np.load(path).astype(np.float32)


# ============================================================
# CREATE DATASET ARRAYS
# ============================================================

def make_dataset(dataframe):

    X = []
    y = []

    for image_id, label in zip(
        dataframe["image"],
        dataframe["binary_label"]
    ):

        X.append(
            load_array(str(image_id))
        )

        y.append(float(label))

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

X_train, y_train = make_dataset(train_df)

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

X_val, y_val = make_dataset(val_df)

print(
    f"X_val shape: {X_val.shape}"
)

print(
    f"y_val shape: {y_val.shape}"
)


# ============================================================
# CLASS WEIGHTS
# ============================================================

classes = np.unique(y_train)

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train
)

class_weights = {
    int(cls): float(weight)
    for cls, weight in zip(classes, weights)
}


print()
print("CLASS WEIGHTS")
print("-" * 70)

for cls, weight in class_weights.items():

    print(
        f"Class {cls}: {weight:.4f}"
    )


# ============================================================
# RESNET101 MODEL
# ============================================================

def build_resnet101():

    inputs = layers.Input(
        shape=(224, 224, 3)
    )

    # --------------------------------------------------------
    # DATA AUGMENTATION
    # --------------------------------------------------------

    x = layers.RandomFlip(
        "horizontal"
    )(inputs)

    x = layers.RandomRotation(
        0.1
    )(x)

    x = layers.RandomZoom(
        0.1
    )(x)


    # --------------------------------------------------------
    # RESNET101 BACKBONE
    # --------------------------------------------------------

    base_model = tf.keras.applications.ResNet101(
        include_top=False,
        weights="imagenet",
        input_shape=(224, 224, 3)
    )

    base_model.trainable = False

    x = base_model(x, training=False)


    # --------------------------------------------------------
    # CLASSIFICATION HEAD
    # --------------------------------------------------------

    x = layers.GlobalAveragePooling2D()(x)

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

model = build_resnet101()


print()
print("MODEL CREATED")
print("-" * 70)

print(
    f"Model: {MODEL_NAME}"
)

print()

model.summary()


# ============================================================
# CHECKPOINT PATHS
# ============================================================

best_checkpoint = (
    CHECKPOINT_DIR
    / f"{MODEL_NAME}_best.keras"
)

latest_checkpoint = (
    CHECKPOINT_DIR
    / f"{MODEL_NAME}_latest.keras"
)

history_file = (
    CHECKPOINT_DIR
    / f"{MODEL_NAME}_history.json"
)


# ============================================================
# RESUME TRAINING
# ============================================================

initial_epoch = 0


if latest_checkpoint.exists():

    print()
    print("=" * 70)
    print("CHECKPOINT FOUND")
    print("=" * 70)

    print(
        f"Loading: {latest_checkpoint}"
    )

    model = tf.keras.models.load_model(
        latest_checkpoint
    )

    if history_file.exists():

        with open(
            history_file,
            "r"
        ) as f:

            history_data = json.load(f)

        completed_epochs = len(
            history_data.get(
                "loss",
                []
            )
        )

        initial_epoch = completed_epochs

    print(
        f"Resuming from epoch {initial_epoch + 1}"
    )

else:

    print()
    print("No checkpoint found.")

    print(
        "Starting training from epoch 1."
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

    tf.keras.callbacks.EarlyStopping(

        monitor="val_roc_auc",

        mode="max",

        patience=3,

        restore_best_weights=True,

        verbose=1
    )
]


# ============================================================
# TRAIN
# ============================================================

print()
print("=" * 70)
print("TRAINING")
print("=" * 70)

print()
print("Class weighting: ENABLED")

print(
    "Training augmentation: ENABLED"
)

print(
    f"Epoch limit: {EPOCHS}"
)


history = model.fit(

    X_train,

    y_train,

    validation_data=(
        X_val,
        y_val
    ),

    epochs=EPOCHS,

    initial_epoch=initial_epoch,

    batch_size=BATCH_SIZE,

    shuffle=True,

    class_weight=class_weights,

    callbacks=callbacks,

    verbose=1
)


# ============================================================
# SAVE HISTORY
# ============================================================

history_data = {}

if history_file.exists():

    with open(
        history_file,
        "r"
    ) as f:

        history_data = json.load(f)


for key, values in history.history.items():

    if key not in history_data:

        history_data[key] = []

    history_data[key].extend(
        [
            float(value)
            for value in values
        ]
    )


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
    OUTPUT_DIR
    / f"{MODEL_NAME}_final.keras"
)

model.save(final_model)


# ============================================================
# COMPLETE
# ============================================================

print()
print("=" * 70)
print("RESNET101 PH2 TRAINING COMPLETE")
print("=" * 70)

print()

print(
    f"Best checkpoint  : {best_checkpoint}"
)

print(
    f"Latest checkpoint: {latest_checkpoint}"
)

print(
    f"Final model      : {final_model}"
)

print()

print("Class weighting was used.")

print("Training augmentation was used.")

print("Done.")