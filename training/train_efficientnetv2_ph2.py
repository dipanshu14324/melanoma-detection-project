from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf

from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetV2B0
from sklearn.utils.class_weight import compute_class_weight


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

METADATA = ROOT / "data" / "processed" / "PH2" / "metadata" / "dataset_split_ph2.csv"
MODEL_READY = ROOT / "data" / "processed" / "PH2" / "model_ready"

RESULTS = ROOT / "results" / "PH2"
CHECKPOINTS = RESULTS / "checkpoints"

RESULTS.mkdir(parents=True, exist_ok=True)
CHECKPOINTS.mkdir(parents=True, exist_ok=True)


# ============================================================
# SETTINGS
# ============================================================

IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 10
SEED = 42

tf.random.set_seed(SEED)
np.random.seed(SEED)


print("=" * 70)
print("PH2 - EFFICIENTNETV2 TRAINING")
print("=" * 70)


# ============================================================
# LOAD METADATA
# ============================================================

print("\nLOADING DATASET")
print("-" * 70)

df = pd.read_csv(METADATA)

print("Total samples:", len(df))
print("\nClass distribution:")
print(df["binary_class"].value_counts())


# ============================================================
# LOAD NPY DATA
# ============================================================

def load_data(split):

    subset = df[df["split"] == split].copy()

    X = []
    y = []

    for _, row in subset.iterrows():

        npy_path = MODEL_READY / f"{row['image']}.npy"

        if not npy_path.exists():
            print("Missing:", npy_path)
            continue

        image = np.load(npy_path)

        X.append(image)
        y.append(int(row["binary_label"]))

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int32)


print("\nLOADING TRAINING DATA")
print("-" * 70)

X_train, y_train = load_data("train")

print("X_train:", X_train.shape)
print("y_train:", y_train.shape)


print("\nLOADING VALIDATION DATA")
print("-" * 70)

X_val, y_val = load_data("validation")

print("X_val:", X_val.shape)
print("y_val:", y_val.shape)


# ============================================================
# CLASS WEIGHTS
# ============================================================

classes = np.unique(y_train)

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train
)

class_weights = dict(zip(classes, weights))

print("\nCLASS WEIGHTS")
print("-" * 70)
print(class_weights)


# ============================================================
# DATA AUGMENTATION
# ============================================================

augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.08),
    layers.RandomZoom(0.10),
    layers.RandomContrast(0.10),
], name="augmentation")


# ============================================================
# EFFICIENTNETV2 MODEL
# ============================================================

print("\nBUILDING EFFICIENTNETV2B0")
print("-" * 70)

base_model = EfficientNetV2B0(
    include_top=False,
    weights="imagenet",
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)

base_model.trainable = False


inputs = layers.Input(
    shape=(IMG_SIZE, IMG_SIZE, 3)
)

x = augmentation(inputs)

x = base_model(
    x,
    training=False
)

x = layers.GlobalAveragePooling2D()(x)

x = layers.Dropout(0.30)(x)

outputs = layers.Dense(
    1,
    activation="sigmoid"
)(x)

model = models.Model(
    inputs,
    outputs
)


# ============================================================
# COMPILE
# ============================================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=1e-4
    ),
    loss="binary_crossentropy",
    metrics=[
        "accuracy",
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.AUC(name="roc_auc"),
        tf.keras.metrics.Recall(name="sensitivity")
    ]
)


model.summary()


# ============================================================
# CALLBACKS
# ============================================================

best_path = CHECKPOINTS / "EfficientNetV2_best.keras"
latest_path = CHECKPOINTS / "EfficientNetV2_latest.keras"

callbacks = [

    tf.keras.callbacks.ModelCheckpoint(
        filepath=str(best_path),
        monitor="val_roc_auc",
        mode="max",
        save_best_only=True,
        verbose=1
    ),

    tf.keras.callbacks.ModelCheckpoint(
        filepath=str(latest_path),
        save_best_only=False,
        verbose=0
    ),

    tf.keras.callbacks.EarlyStopping(
        monitor="val_roc_auc",
        mode="max",
        patience=3,
        restore_best_weights=True,
        verbose=1
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        verbose=1
    )
]


# ============================================================
# TRAINING
# ============================================================

print("\n")
print("=" * 70)
print("STARTING EFFICIENTNETV2 PH2 TRAINING")
print("=" * 70)

print("Epoch limit:", EPOCHS)
print("Class weighting: ENABLED")
print("Training augmentation: ENABLED")


history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    class_weight=class_weights,
    callbacks=callbacks,
    verbose=1
)


# ============================================================
# SAVE FINAL MODEL
# ============================================================

final_path = RESULTS / "EfficientNetV2_final.keras"

model.save(final_path)


# ============================================================
# SAVE HISTORY
# ============================================================

history_path = RESULTS / "EfficientNetV2_training_history.csv"

pd.DataFrame(history.history).to_csv(
    history_path,
    index=False
)


# ============================================================
# COMPLETE
# ============================================================

print("\n")
print("=" * 70)
print("EFFICIENTNETV2 PH2 TRAINING COMPLETE")
print("=" * 70)

print()
print("Best checkpoint  :", best_path)
print("Latest checkpoint:", latest_path)
print("Final model      :", final_path)
print("Training history :", history_path)

print()
print("Class weighting was used.")
print("Training augmentation was used.")
print("Done.")
