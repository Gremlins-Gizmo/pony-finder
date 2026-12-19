import json
import os

# Retire message d'alerte pour CPU (doit rester avant l'import de keras / tensorflow)
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

from pathlib import Path

from keras.callbacks import EarlyStopping, ModelCheckpoint
from keras.layers import (
    BatchNormalization,
    Conv2D,
    Dense,
    Dropout,
    Flatten,
    Input,
    MaxPooling2D,
    Rescaling,
)
from keras.optimizers import Adam

from keras.models import Sequential

from scripts.read_dataset import (
    batch_size,
    class_names,
    data_dir,
    image_size,
    seed,
    split_img,
    validation_split,
)

train, val = split_img(
    data_dir, seed, image_size, batch_size, validation_split, class_names
)

model_cnn = Sequential([
    Input(shape=(*image_size, 3)),
    Rescaling(1.0 / 255),
    Conv2D(32, (3, 3), activation="relu"),
    BatchNormalization(),
    MaxPooling2D((2, 2)),
    Conv2D(64, (3, 3), activation="relu"),
    BatchNormalization(),
    MaxPooling2D((2, 2)),
    Conv2D(128, (3, 3), activation="relu"),
    BatchNormalization(),
    Dropout(0.5),
    Flatten(),
    Dense(len(class_names), activation="softmax"),
])
optimizer = Adam(learning_rate=3e-4)

model_cnn.compile(optimizer=optimizer,loss='sparse_categorical_crossentropy', metrics=['accuracy'])

epochs = 10

callbacks = [
    ModelCheckpoint(
        filepath="best_model.keras", monitor="val_loss", save_best_only=True
    ),
    EarlyStopping(
        monitor="val_loss", patience=5, restore_best_weights=True
    ),
]

history = model_cnn.fit(train, validation_data=val, epochs=epochs, callbacks=callbacks, shuffle=True)

project_root = Path(__file__).resolve().parent.parent.parent
models_dir = project_root / "models"
models_dir.mkdir(parents=True, exist_ok=True)

model_path = models_dir / "pony_cnn.keras"
model_cnn.save(model_path)
print(f"Modèle sauvegardé dans : {model_path}")

history_path = models_dir / "history.json"
with history_path.open("w", encoding="utf-8") as f:
  json.dump(history.history, f, indent=2)
print(f"Historique sauvegardé dans : {history_path}")