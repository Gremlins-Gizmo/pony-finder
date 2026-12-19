import json
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

from pathlib import Path

from keras.models import load_model
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

from scripts.read_dataset import (
    batch_size,
    class_names,
    data_dir,
    image_size,
    seed,
    split_img,
    validation_split,
)

model = load_model(Path("models/pony_cnn.keras"))

def history_analyse(history_path):
  with open(history_path, "r", encoding="utf-8") as f:
    history = json.load(f)

  epochs = range(1, len(history["loss"]) + 1)

  fig, axes = plt.subplots(1, 2, figsize=(10, 4))

  axes[0].plot(epochs, history["loss"], label="Train loss")
  axes[0].plot(epochs, history["val_loss"], label="Val loss")
  axes[0].set_title("Loss")
  axes[0].legend()

  axes[1].plot(epochs, history["accuracy"], label="Train accuracy")
  axes[1].plot(epochs, history["val_accuracy"], label="Val accuracy")
  axes[1].set_title("Accuracy")
  axes[1].set_ylim(0, 1)
  axes[1].legend()

  plt.tight_layout()
  plt.show()

def confusion_analyse(model, val, class_names):
  y_true = []
  y_pred = []

  for images, labels in val:
    probs = model.predict(images, verbose=0)
    y_true.append(labels.numpy())
    y_pred.append(np.argmax(probs, axis=1))

  y_true = np.concatenate(y_true)
  y_pred = np.concatenate(y_pred)

  cm = confusion_matrix(y_true, y_pred)
  disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
  disp.plot(xticks_rotation=45)
  plt.tight_layout()
  plt.show()

if __name__ == "__main__":
    _, val = split_img(
        data_dir, seed, image_size, batch_size, validation_split, class_names
    )
    history_analyse(Path("models/history.json"))
    confusion_analyse(model, val, class_names)