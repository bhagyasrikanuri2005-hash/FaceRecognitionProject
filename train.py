import cv2
import os
import numpy as np

path = "images"

faces = []
labels = []

for file in os.listdir(path):
    img = cv2.imread(os.path.join(path, file), cv2.IMREAD_GRAYSCALE)
    faces.append(img)
    labels.append(0)

recognizer = cv2.face.LBPHFaceRecognizer_create()

recognizer.train(faces, np.array(labels))
recognizer.save("trainer.yml")

print("Training completed successfully!")