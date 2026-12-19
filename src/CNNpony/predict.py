import os
import urllib.request

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

from io import BytesIO
from pathlib import Path

from keras.models import load_model
from keras.utils import img_to_array, load_img
import matplotlib.pyplot as plt
import numpy as np

from scripts.read_dataset import class_names, image_size

model = load_model(Path("models/pony_cnn.keras"))

pony_colors = {
    "Applejack": "#F5A623",
    "Fluttershy": "#F7D060",
    "Pinkie Pie": "#F48FB1",
    "Rainbow Dash": "#4FC3F7",
    "Rarity": "#CE93D8",
    "Twilight": "#9575CD",
}

CONFIDENCE_THRESHOLD = 90.00

def charger_image(source, target_size):
  source = source.strip().strip('"')

  if source.startswith(("http://", "https://")):
    req = urllib.request.Request(source, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=10) as resp:
      entree = BytesIO(resp.read())
  else:
    entree = source

  return load_img(entree, target_size=target_size)

def predict_image(img_path):
  img = charger_image(img_path, image_size)
  img_array = img_to_array(img)
  img_batch = np.expand_dims(img_array, axis=0)

  probs = model.predict(img_batch, verbose=0)[0]
  best_idx = int(np.argmax(probs))
  best_class = class_names[best_idx]
  confidence = float(probs[best_idx]) * 100

  if confidence >= CONFIDENCE_THRESHOLD:
    best_class = best_class
  else:
    best_class = ("Poney non reconnu")
  
  print(f"Prédiction : {best_class} ({confidence:.2f}%)")
  for name, p in zip(class_names, probs):
    print(f"  - {name} : {p * 100:.2f}%")

  colors = [pony_colors.get(name, "#888888") for name in class_names]

  fig, axes = plt.subplots(1, 2, figsize=(10, 4))

  axes[0].imshow(img_array.astype("uint8"))
  axes[0].set_title(f"{best_class} ({confidence:.1f}%)")
  axes[0].axis("off")

  axes[1].bar(class_names, probs * 100, color=colors)
  axes[1].set_title("Correspondance par classe")
  axes[1].set_ylabel("Probabilité (%)")
  axes[1].set_ylim(0, 100)
  axes[1].tick_params(axis="x", rotation=35)

  plt.tight_layout()
  plt.show()

if __name__ == "__main__":
  while True:
    source = input(
        "\nURL de l'image (ou 'q' pour quitter) : "
    ).strip().strip('"')

    if source.lower() in ("q", "quit", "exit"):
      print("Sortie de la boucle.")
      break 

    predict_image(source)