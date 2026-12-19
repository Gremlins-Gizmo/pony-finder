
# Collect true labels and predictions from the validation dataset
true_labels = []
predictions = []

for images, labels in val_ds:
    true_labels.append(labels.numpy())
    predictions.append(model_cnn.predict(images))

# Concatenate the batches
true_labels = np.concatenate(true_labels)
predictions = np.concatenate(predictions)

# Get predicted class indices
predicted_labels = np.argmax(predictions, axis=1)

# If labels were one-hot encoded, convert true labels back to integers
if true_labels.ndim > 1 and true_labels.shape[1] > 1:
    true_labels = np.argmax(true_labels, axis=1)


# Calculate the confusion matrix
cm = confusion_matrix(true_labels, predicted_labels)

# Display the confusion matrix
disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                              display_labels=Noms_des_classes) # Use class_names for labels
disp.plot(cmap=plt.cm.Blues, xticks_rotation='vertical') # Add vertical rotation for better readability
plt.title('Confusion Matrix on Validation Data')
plt.show()

test_loss,  test_accuracy = model_cnn.evaluate(val_ds, verbose = 2)
print(f'Test accuracy: {test_accuracy * 100:.2f}%')

plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='Perte d\'entraînement')
plt.plot(history.history['val_loss'], label='Perte de Validation')
plt.legend()
plt.title('Courbe de Perte')

plt.subplot(1, 2, 2)
plt.plot(history.history['accuracy'], label='Précision d\'entraînement')
plt.plot(history.history['val_accuracy'], label='Précision de Validation')
plt.legend()
plt.title('Courbe de Précision')

plt.show()

CLASSES = np.array(Noms_des_classes) # Use class_names defined earlier

# Get one batch of images and labels from the training dataset
# This is just for displaying sample predictions
for images, labels in train_ds.take(1):
    # Make predictions on this batch
    predictions = model_cnn.predict(images)

    # Get the predicted class indices and names
    predictions_simples = CLASSES[np.argmax(predictions, axis=-1)]

    # Get the true class names from the labels
    vraies_classes_simples = CLASSES[labels.numpy()] # labels are already integer indices

    # Select a few images to display
    n_a_afficher = min(len(images), 6) # Display up to 6 images
    indices = np.random.choice(range(len(images)), n_a_afficher, replace=False) # Select random indices

    fig = plt.figure(figsize=(15, 3))
    fig.subplots_adjust(hspace=0.4, wspace=0.4)

    for i, idx in enumerate(indices):
        image = images[idx].numpy().astype("uint8") # Convert tensor to numpy array and to uint8
        ax = fig.add_subplot(1, n_a_afficher, i + 1)
        ax.axis("off")
        ax.text(0.5,
                -0.35,
                f"True: {vraies_classes_simples[idx]}",
                fontsize=10,
                ha="center",
                transform=ax.transAxes)
        ax.text(0.5,
                -0.55,
                f"Pred: {predictions_simples[idx]}",
                fontsize=10,
                ha="center",
                transform=ax.transAxes)
        ax.imshow(image)

    plt.show()

# Define the confidence threshold
confidence_threshold = 0.70 # 70%

for fn in uploaded.keys():
    # Charger l'image
    path = fn
    img = image.load_img(path, target_size=(image_height, image_width)) # Utiliser les dimensions définies précédemment
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) # Ajouter une dimension pour le lot
    #img_array /= 255.0 # Normaliser les valeurs des pixels si le modèle a été entraîné sur des données normalisées

    # Si votre modèle attend une normalisation (comme dans le cas où vous avez utilisé une couche de normalisation ou normalisé manuellement avant l'entraînement), décommentez la ligne ci-dessus.
    # Sinon, assurez-vous que le prétraitement ici correspond au prétraitement utilisé pendant l'entraînement.
    # Étant donné que nous n'avons pas ajouté de couche de normalisation explicite et que image_dataset_from_directory ne normalise pas par défaut, nous ne normalisons pas ici non plus, pour l'instant.

    # Faire la prédiction
    predictions = model_cnn.predict(img_array)

    # Get the highest prediction probability and its corresponding class index
    max_probability = np.max(predictions[0])
    predicted_class_index = np.argmax(predictions[0])
    predicted_class_name = Noms_des_classes[predicted_class_index]

    # Display the image
    plt.imshow(img)
    plt.axis('off')

    # Check if the highest probability is below the threshold
    if max_probability < confidence_threshold:
        plt.title(f"L'image ne représente pas un personnage connu (Probabilité: {max_probability:.2f})")
    else:
        plt.title(f"Classe Prédite: {predicted_class_name} (Confidence: {max_probability:.2f})")

    plt.show()

    # Afficher les probabilités pour chaque classe
    print(f"Probabilités de prédiction pour chaque classe :")
    for i, prob in enumerate(predictions[0]):
        print(f"{Noms_des_classes[i]}: {prob:.4f}")

# Define the path where you want to save the model
# You can save it in your Google Drive for easy access later
model_save_path = '/content/drive/MyDrive/my_pony_character_cnn_model.keras'

# Save the entire model
model_cnn.save(model_save_path)

print(f"Model saved successfully at: {model_save_path}")

# Define the path to your saved model in Google Drive
model_load_path = '/content/drive/MyDrive/my_pony_character_cnn_model.keras' # Make sure this path is correct

# Load the model
try:
    loaded_model = load_model(model_load_path)
    print(f"Model loaded successfully from: {model_load_path}")
except Exception as e:
    print(f"Error loading model: {e}")
    loaded_model = None # Set loaded_model to None if loading fails

if loaded_model:
    # Permettre le téléchargement d'un fichier image
    uploaded = files.upload()

    # Define the confidence threshold
    confidence_threshold = 0.70 # 70%

    for fn in uploaded.keys():
        # Charger l'image
        path = fn
        img = image.load_img(path, target_size=(image_height, image_width)) # Utiliser les dimensions définies précédemment
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0) # Ajouter une dimension pour le lot

        # Faire la prédiction avec le modèle chargé
        predictions = loaded_model.predict(img_array)

        # Get the highest prediction probability and its corresponding class index
        max_probability = np.max(predictions[0])
        predicted_class_index = np.argmax(predictions[0])
        predicted_class_name = Noms_des_classes[predicted_class_index] # Use the class names from earlier

        # Display the image
        plt.imshow(img)
        plt.axis('off')

        # Check if the highest probability is below the threshold
        if max_probability < confidence_threshold:
            plt.title(f"L'image ne représente pas un personnage connu (Probabilité: {max_probability:.2f})")
        else:
            plt.title(f"Classe Prédite: {predicted_class_name} (Confidence: {max_probability:.2f})")

        plt.show()

        # Afficher les probabilités pour chaque classe
        print(f"Probabilités de prédiction pour chaque classe :")
        for i, prob in enumerate(predictions[0]):
            print(f"{Noms_des_classes[i]}: {prob:.4f}")

else:
    print("Model was not loaded, unable to perform predictions.")