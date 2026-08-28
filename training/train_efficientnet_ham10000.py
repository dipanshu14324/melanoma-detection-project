from pathlib import Path
import json
import numpy as np
import pandas as pd
import tensorflow as tf

from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetV2B0
from tensorflow.keras.callbacks import (
    ModelCheckpoint,
    EarlyStopping,
    CSVLogger
)
from sklearn.utils.class_weight import compute_class_weight


# ============================================================
# HAM10000 - EFFICIENTNETV2B0 TRAINING
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

BASE_DIR = ROOT / "data" / "processed" / "HAM10000"

METADATA_DIR = BASE_DIR / "metadata"
MODEL_READY_DIR = BASE_DIR / "model_ready"

RESULTS_DIR = ROOT / "results" / "HAM10000"
CHECKPOINT_DIR = RESULTS_DIR / "checkpoints"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# FILE PATHS
# ============================================================

SPLIT_FILE = (
    METADATA_DIR /
    "dataset_split_ham10000.csv"
)

BEST_MODEL = (
    CHECKPOINT_DIR /
    "EfficientNetV2B0_best.keras"
)

LATEST_MODEL = (
    CHECKPOINT_DIR /
    "EfficientNetV2B0_latest.keras"
)

FINAL_MODEL = (
    RESULTS_DIR /
    "EfficientNetV2B0_final.keras"
)

TRAINING_LOG = (
    RESULTS_DIR /
    "EfficientNetV2B0_training_log.csv"
)

HISTORY_FILE = (
    RESULTS_DIR /
    "EfficientNetV2B0_training_history.json"
)


# ============================================================
# SETTINGS
# ============================================================

IMAGE_SIZE = (224, 224)

BATCH_SIZE = 16

EPOCHS = 5

SEED = 42

LEARNING_RATE = 1e-4


# ============================================================
# REPRODUCIBILITY
# ============================================================

np.random.seed(SEED)
tf.random.set_seed(SEED)


print("=" * 70)
print("HAM10000 - EFFICIENTNETV2B0 TRAINING")
print("=" * 70)


# ============================================================
# LOAD DATASET SPLIT
# ============================================================

print()
print("LOADING DATASET SPLIT")
print("-" * 70)

if not SPLIT_FILE.exists():
    raise FileNotFoundError(
        f"Split file not found:\n{SPLIT_FILE}"
    )

df = pd.read_csv(SPLIT_FILE)

print(f"Total      : {len(df)}")

train_df = df[
    df["split"] == "train"
].copy()

val_df = df[
    df["split"] == "validation"
].copy()

test_df = df[
    df["split"] == "test"
].copy()

print(f"Train      : {len(train_df)}")
print(f"Validation : {len(val_df)}")
print(f"Test       : {len(test_df)}")


# ============================================================
# CHECK REQUIRED COLUMNS
# ============================================================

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
        "Missing required columns: "
        + str(missing_columns)
    )


# ============================================================
# CLASS DISTRIBUTION
# ============================================================

print()
print("CLASS DISTRIBUTION")
print("-" * 70)

print(
    train_df["binary_label"]
    .value_counts()
    .sort_index()
)

print()
print("0 = Non-melanoma")
print("1 = Melanoma")


# ============================================================
# VERIFY MODEL-READY DATA
# ============================================================

print()
print("VERIFYING MODEL-READY DATA")
print("-" * 70)

missing_train = 0
missing_val = 0

for image_id in train_df["image_id"].astype(str):

    path = MODEL_READY_DIR / f"{image_id}.npy"

    if not path.exists():
        missing_train += 1


for image_id in val_df["image_id"].astype(str):

    path = MODEL_READY_DIR / f"{image_id}.npy"

    if not path.exists():
        missing_val += 1


print(
    f"Missing training images   : {missing_train}"
)

print(
    f"Missing validation images : {missing_val}"
)

if missing_train > 0 or missing_val > 0:

    raise FileNotFoundError(
        "Some model-ready files are missing."
    )


# ============================================================
# DATA GENERATOR
# ============================================================

def load_generator(dataframe):

    def generator():

        for row in dataframe.itertuples(
            index=False
        ):

            image_id = str(
                getattr(row, "image_id")
            )

            label = int(
                getattr(row, "binary_label")
            )

            path = (
                MODEL_READY_DIR /
                f"{image_id}.npy"
            )

            image = np.load(
                path,
                allow_pickle=False
            )

            image = image.astype(
                np.float32
            )

            if image.shape != (
                IMAGE_SIZE[0],
                IMAGE_SIZE[1],
                3
            ):

                raise ValueError(
                    f"Unexpected image shape for "
                    f"{image_id}: {image.shape}"
                )

            yield image, np.float32(label)

    return generator


# ============================================================
# TF.DATA DATASETS
# ============================================================

print()
print("CREATING TF.DATA DATASETS")
print("-" * 70)


output_signature = (

    tf.TensorSpec(
        shape=(224, 224, 3),
        dtype=tf.float32
    ),

    tf.TensorSpec(
        shape=(),
        dtype=tf.float32
    )
)


train_dataset = tf.data.Dataset.from_generator(

    load_generator(train_df),

    output_signature=output_signature
)


val_dataset = tf.data.Dataset.from_generator(

    load_generator(val_df),

    output_signature=output_signature
)


train_dataset = (

    train_dataset

    .shuffle(
        buffer_size=len(train_df),
        seed=SEED,
        reshuffle_each_iteration=True
    )

    .batch(BATCH_SIZE)

    .prefetch(tf.data.AUTOTUNE)
)


val_dataset = (

    val_dataset

    .batch(BATCH_SIZE)

    .prefetch(tf.data.AUTOTUNE)
)


# ============================================================
# CLASS WEIGHTS
# ============================================================

print()
print("CALCULATING CLASS WEIGHTS")
print("-" * 70)


classes = np.array([0, 1])


class_weights_array = compute_class_weight(

    class_weight="balanced",

    classes=classes,

    y=train_df["binary_label"].values
)


class_weights = {

    int(classes[i]):
    float(class_weights_array[i])

    for i in range(len(classes))
}


print(
    f"Class weight 0 : "
    f"{class_weights[0]:.4f}"
)

print(
    f"Class weight 1 : "
    f"{class_weights[1]:.4f}"
)


# ============================================================
# CUSTOM SENSITIVITY METRIC
# ============================================================

class Sensitivity(tf.keras.metrics.Metric):

    def __init__(
        self,
        name="sensitivity",
        **kwargs
    ):

        super().__init__(
            name=name,
            **kwargs
        )

        self.tp = self.add_weight(
            name="tp",
            initializer="zeros"
        )

        self.fn = self.add_weight(
            name="fn",
            initializer="zeros"
        )


    def update_state(
        self,
        y_true,
        y_pred,
        sample_weight=None
    ):

        y_true = tf.cast(
            y_true,
            tf.float32
        )

        y_pred = tf.cast(
            y_pred >= 0.5,
            tf.float32
        )

        true_positive = (
            y_true * y_pred
        )

        false_negative = (
            y_true *
            (1.0 - y_pred)
        )

        if sample_weight is not None:

            sample_weight = tf.cast(
                sample_weight,
                tf.float32
            )

            true_positive *= sample_weight

            false_negative *= sample_weight


        self.tp.assign_add(
            tf.reduce_sum(true_positive)
        )

        self.fn.assign_add(
            tf.reduce_sum(false_negative)
        )


    def result(self):

        return (

            self.tp /

            (
                self.tp
                +
                self.fn
                +
                tf.keras.backend.epsilon()
            )

        )


    def reset_state(self):

        self.tp.assign(0)

        self.fn.assign(0)


# ============================================================
# BUILD EFFICIENTNETV2B0
# ============================================================

print()
print("BUILDING EFFICIENTNETV2B0")
print("-" * 70)


base_model = EfficientNetV2B0(

    include_top=False,

    weights="imagenet",

    input_shape=(
        224,
        224,
        3
    )
)


# Freeze pretrained backbone

base_model.trainable = False


inputs = layers.Input(

    shape=(
        224,
        224,
        3
    ),

    name="input_image"
)


x = base_model(

    inputs,

    training=False
)


x = layers.GlobalAveragePooling2D(

    name="global_average_pooling"

)(x)


x = layers.Dropout(

    0.30,

    name="dropout"

)(x)


outputs = layers.Dense(

    1,

    activation="sigmoid",

    name="melanoma_output"

)(x)


model = models.Model(

    inputs,

    outputs,

    name="EfficientNetV2B0_HAM10000"
)


# ============================================================
# COMPILE MODEL
# ============================================================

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

        Sensitivity(
            name="sensitivity"
        ),

        tf.keras.metrics.AUC(
            name="roc_auc",
            curve="ROC"
        )
    ]
)


print()

model.summary()


# ============================================================
# CALLBACKS
# ============================================================

print()
print("CONFIGURING CALLBACKS")
print("-" * 70)


checkpoint_callback = ModelCheckpoint(

    filepath=str(BEST_MODEL),

    monitor="val_roc_auc",

    mode="max",

    save_best_only=True,

    save_weights_only=False,

    verbose=1
)


latest_checkpoint = ModelCheckpoint(

    filepath=str(LATEST_MODEL),

    monitor="val_roc_auc",

    mode="max",

    save_best_only=False,

    save_weights_only=False,

    verbose=0
)


early_stopping = EarlyStopping(

    monitor="val_roc_auc",

    mode="max",

    patience=2,

    restore_best_weights=True,

    verbose=1
)


csv_logger = CSVLogger(

    filename=str(TRAINING_LOG),

    append=False
)


callbacks = [

    checkpoint_callback,

    latest_checkpoint,

    early_stopping,

    csv_logger
]


# ============================================================
# TRAINING
# ============================================================

print()
print("=" * 70)
print("STARTING EFFICIENTNETV2B0 TRAINING")
print("=" * 70)

print()

print(f"Epochs       : {EPOCHS}")
print(f"Batch size   : {BATCH_SIZE}")
print(f"Learning rate: {LEARNING_RATE}")

print()


history = model.fit(

    train_dataset,

    validation_data=val_dataset,

    epochs=EPOCHS,

    class_weight=class_weights,

    callbacks=callbacks,

    verbose=1
)


# ============================================================
# SAVE FINAL MODEL
# ============================================================

print()
print("=" * 70)
print("EFFICIENTNETV2B0 TRAINING COMPLETE")
print("=" * 70)


model.save(
    FINAL_MODEL
)


# ============================================================
# SAVE TRAINING HISTORY
# ============================================================

history_dict = {

    key: [
        float(value)
        for value in values
    ]

    for key, values
    in history.history.items()

}


with open(
    HISTORY_FILE,
    "w"
) as f:

    json.dump(
        history_dict,
        f,
        indent=4
    )


# ============================================================
# FINAL OUTPUT
# ============================================================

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
    f"Training log     : {TRAINING_LOG}"
)

print(
    f"Training history : {HISTORY_FILE}"
)

print()

print("Class weighting was used.")

print(
    f"Epoch limit was {EPOCHS}."
)

print()

print("Done.")