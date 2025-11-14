import face_recognition
import cv2
import os
import pickle

dataset_dir = "dataset"
encodings = []
names = []

for person_name in os.listdir(dataset_dir):
    person_dir = os.path.join(dataset_dir, person_name)
    if not os.path.isdir(person_dir):
        continue

    for img_name in os.listdir(person_dir):
        img_path = os.path.join(person_dir, img_name)
        image = cv2.imread(img_path)
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        boxes = face_recognition.face_locations(rgb)
        encoding = face_recognition.face_encodings(rgb, boxes)

        for enc in encoding:
            encodings.append(enc)
            names.append(person_name)

# Save all encodings to file
with open("encodings.pkl", "wb") as f:
    pickle.dump({"encodings": encodings, "names": names}, f)

print(f"Training complete! Encodings saved for {len(set(names))} people.")
