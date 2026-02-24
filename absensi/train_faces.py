import face_recognition
import os
import pickle

KNOWN_ENCODINGS = []
KNOWN_NAMES = []

dataset_path = "dataset"

for person_name in os.listdir(dataset_path):
    person_folder = os.path.join(dataset_path, person_name)

    for img_name in os.listdir(person_folder):
        img_path = os.path.join(person_folder, img_name)
        image = face_recognition.load_image_file(img_path)
        encodings = face_recognition.face_encodings(image)

        if encodings:
            KNOWN_ENCODINGS.append(encodings[0])
            KNOWN_NAMES.append(person_name)

# Simpan hasil training
with open("face_encodings.pkl", "wb") as f:
    pickle.dump((KNOWN_ENCODINGS, KNOWN_NAMES), f)

print("Training wajah selesai!")
