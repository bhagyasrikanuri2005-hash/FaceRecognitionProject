import cv2
import os
import numpy as np

# Main images folder
path = "images"

faces = []
labels = []

# Create a unique label for each person
person_names = sorted(
    [
        folder for folder in os.listdir(path)
        if os.path.isdir(os.path.join(path, folder))
    ]
)

if not person_names:
    print("Error: No person folders found inside images folder.")
    exit()

print("People found:")

for label, person_name in enumerate(person_names):
    print(f"{label}: {person_name}")

    person_folder = os.path.join(path, person_name)

    for file in os.listdir(person_folder):

        image_path = os.path.join(person_folder, file)

        # Read image in grayscale
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

        if img is None:
            print(f"Skipping invalid image: {image_path}")
            continue

        faces.append(img)
        labels.append(label)

# Check if images are available
if not faces:
    print("Error: No valid face images found.")
    exit()

# Create LBPH face recognizer
recognizer = cv2.face.LBPHFaceRecognizer_create()

# Train the recognizer
recognizer.train(faces, np.array(labels))

# Save trained model
recognizer.save("trainer.yml")

print("\nTraining completed successfully!")
print(f"Total people trained: {len(person_names)}")
print(f"Total face images used: {len(faces)}")
print("Model saved as trainer.yml")