import os
import shutil
import zipfile

# Define the path to the zip file in your Google Drive
chemin_archive = '/content/drive/MyDrive/dataset_pour_YOLO.zip' # Assuming the zip file is named dataset.zip
chemin_destination = '/content/datasets' # Extraction path

# Supprimer complètement l'ancien dossier datasets s'il existe dans /content
if os.path.exists(chemin_destination):
    shutil.rmtree(chemin_destination)
    print("Ancien dataset supprimé dans /content.")

# Check if the zip file exists in Google Drive and extract it
if os.path.exists(chemin_archive):
    print(f"Archive zip trouvée : {chemin_archive}")
    with zipfile.ZipFile(chemin_archive, 'r') as zip_ref:
        zip_ref.extractall(chemin_destination)
    print(f"Extraire l'archive zip ici : {chemin_destination}")

else:
    print(f"Erreur : le zip n'a pas été trouvé {chemin_archive}.")

# Chemins vers les images et labels originaux
images_orig = os.path.join(chemin_destination, "images")
labels_orig = os.path.join(chemin_destination, "labels")

# Créer dossiers temporaires pour YOLO
train_img_dir = os.path.join(chemin_destination, "images/train")
val_img_dir = os.path.join(chemin_destination, "images/val")
train_lbl_dir = os.path.join(chemin_destination, "labels/train")
val_lbl_dir = os.path.join(chemin_destination, "labels/val")

for d in [train_img_dir, val_img_dir, train_lbl_dir, val_lbl_dir]:
    os.makedirs(d, exist_ok=True)

# Liste des fichiers images (en supposant jpg ou png)
all_images = [f for f in os.listdir(images_orig) if f.endswith((".jpg", ".png"))]
random.shuffle(all_images)  # Mélange aléatoire

split_ratio = 0.8
split_index = int(len(all_images) * split_ratio)

train_files = all_images[:split_index]
val_files = all_images[split_index:]

# Copier les fichiers images et labels correspondants pour les créers dossiers
for f in train_files:
    shutil.copy(os.path.join(images_orig, f), train_img_dir)
    label_file = os.path.splitext(f)[0] + ".txt"
    shutil.copy(os.path.join(labels_orig, label_file), train_lbl_dir)

for f in val_files:
    shutil.copy(os.path.join(images_orig, f), val_img_dir)
    label_file = os.path.splitext(f)[0] + ".txt"
    shutil.copy(os.path.join(labels_orig, label_file), val_lbl_dir)

print(f"Total images: {len(all_images)}")
print(f"Train: {len(train_files)}, Val: {len(val_files)}")

# Charger les noms des classes depuis le fichier YAML
with open(yaml_path, 'r') as f:
    yaml_data = yaml.safe_load(f)
Noms_des_classes = yaml_data['names']

# Initialiser un dictionnaire pour stocker les comptes de chaque classe
class_counts = defaultdict(int)

# Parcourir les fichiers de labels dans le dossier de validation
for label_file_name in os.listdir(val_lbl_dir):
    if label_file_name.endswith(".txt"):
        label_file_path = os.path.join(val_lbl_dir, label_file_name)
        with open(label_file_path, 'r') as f:
            for line in f:
                # Le format YOLO est: class_id x_center y_center width height
                # Nous avons besoin du class_id (le premier élément)
                try:
                    class_id = int(line.split()[0])
                    if 0 <= class_id < len(Noms_des_classes):
                        class_counts[class_id] += 1
                    else:
                        print(f"Avertissement: class_id {class_id} hors de portée dans {label_file_name}")
                except (ValueError, IndexError):
                    print(f"Avertissement: Impossible de parser la ligne '{line.strip()}' dans {label_file_name}")

# Convertir les comptes en une liste ordonnée pour le tracé
distribution_des_classes = [class_counts[i] for i in range(len(Noms_des_classes))]

# Afficher la distribution des classes
plt.figure(figsize=(10, 6))
plt.bar(Noms_des_classes, distribution_des_classes, color='skyblue')
plt.title('Distribution des classes dans l\'ensemble de validation')
plt.xlabel('Classes')
plt.ylabel('Nombre d\'annotations') # Changer 'images' en 'annotations'
plt.xticks(rotation=45, ha='right')
plt.tight_layout() # Ajuster la mise en page pour éviter le chevauchement des étiquettes
plt.show()

print("\nDistribution détaillée des classes dans l'ensemble de validation:")
for i, name in enumerate(Noms_des_classes):
    print(f"- {name}: {distribution_des_classes[i]} annotations")

"""Le dataset est prêt. Il faut créer le fichier YAML pour YOLOv8."""

yaml_path = os.path.join(chemin_destination, "dataset.yaml")

yaml_content = f"""
path: {chemin_destination}
train: images/train
val: images/val

nc: 6
names: ['Twilight','PinkiePie','RainbowDash','Applejack','Rarity','Fluttershy']
"""

with open(yaml_path, "w") as f:
    f.write(yaml_content.strip())

print(f"Fichier YAML créé : {yaml_path}")

"""On installe YOLOv8."""

!pip install ultralytics

"""Et on l'entraine."""

# Charger le modèle pré-entraîné (nano, rapide pour tests)
model = YOLO("yolov8n.pt")

# Lancer l'entraînement
# epochs : nombre de passages sur le dataset
# imgsz : taille des images pour YOLO
model.train(data=yaml_path, epochs=50, imgsz=640)

# Chemin du modèle entraîné
trained_model = "/content/runs/detect/train/weights/best.pt"

# Dossier où tu veux sauvegarder le modèle (par exemple dans ton Drive)
save_dir = "/content/drive/MyDrive/YOLOv8_models"
os.makedirs(save_dir, exist_ok=True)

# Copier le modèle
shutil.copy(trained_model, save_dir)
print(f"Modèle sauvegardé dans : {save_dir}")

# Charger le modèle sauvegardé
model = YOLO("/content/drive/MyDrive/YOLOv8_models/best.pt")

# --- Étape 1 : uploader des images depuis ton PC ---
uploaded = files.upload()  # une fenêtre s'ouvre pour choisir des fichiers
# uploaded est un dict {nom_fichier: contenu}

# Créer un dossier temporaire pour stocker les images uploadées
test_images_dir = "/content/test_images"
os.makedirs(test_images_dir, exist_ok=True)

# Sauvegarder les images uploadées dans ce dossier
for filename in uploaded.keys():
    with open(os.path.join(test_images_dir, filename), "wb") as f:
        f.write(uploaded[filename])

# --- Étape 2 : lister les images pour tester ---
test_images = [os.path.join(test_images_dir, f)
               for f in os.listdir(test_images_dir)
               if f.lower().endswith((".jpg", ".jpeg", ".png"))]

# --- Étape 3 : prédiction YOLO sur chaque image ---
for img_path in test_images:
    print(f"\n--- Test de l'image : {img_path} ---")

    results = model.predict(img_path)

    # Afficher l'image avec les boîtes pour chaque résultat
    for r in results:
        r.show()

    # Afficher les prédictions pour chaque objet
    for r in results:
        boxes = r.boxes
        for box in boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            xyxy = box.xyxy[0].tolist()
            class_name = model.names[cls_id]
            print(f"Classe : {class_name}, Confiance : {conf:.2f}, BBox : {xyxy}")

"""On fait le tracking."""

# Charger le modèle sauvegardé
model = YOLO("/content/drive/MyDrive/YOLOv8_models/best.pt")
uploaded = files.upload()
video_path = list(uploaded.keys())[0]
model.track(source=video_path, tracker="bytetrack.yaml", save = True)