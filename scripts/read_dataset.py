import os

# Retire message d'alerte pour CPU
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import tensorflow as tf
import matplotlib.pyplot as plt
import numpy as np
import random
from pathlib import Path

data_dir = Path("data/datasetPonyCNN")
labels = Path("data/datasetPonyCNN/labels.txt")
class_names = [
    line.strip()
    for line in labels.read_text(encoding="utf-8").splitlines()
    if line.strip()
]

seed=42
image_size=(128, 128)
batch_size=32
validation_split = 0.2

def split_img(data_dir, seed, image_size, batch_size, validation_split, class_names):
    train = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        class_names=class_names,
        validation_split=validation_split,
        subset="training",
        seed=seed,
        image_size=image_size,
        batch_size=batch_size,
    )

    val = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        class_names=class_names,
        validation_split=validation_split,
        subset="validation",
        seed=seed,
        image_size=image_size,
        batch_size=batch_size,
    )
    
    return train, val

def read_img(train):
    for images, labels in train.skip(random.randint(0, 20)).take(1):
        fig, axes = plt.subplots(2, 5, figsize=(12, 5))
        fig.suptitle("Batch aléatoire", size=17)

        for i, ax in enumerate(axes.flat):
            idx = int(labels[i].numpy())
            nom_perso = class_names[idx]
            
            ax.imshow(images[i].numpy().astype("uint8"))
            ax.set_title(f"{nom_perso} ({idx})", size=12)
            ax.axis("off")

        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    train, val = split_img(data_dir, seed, image_size, batch_size, validation_split, class_names)
    read_img(train)