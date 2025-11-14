import cv2
import os
import tkinter as tk
from tkinter import simpledialog
import face_recognition
import time

# Base folder
base_dir = os.path.join(os.getcwd(), "dataset")
if not os.path.exists(base_dir):
    os.makedirs(base_dir)

# Popup to enter name
root = tk.Tk()
root.withdraw()
person_name = simpledialog.askstring("Input", "Enter person's name:")

person_dir = os.path.join(base_dir, person_name)
if not os.path.exists(person_dir):
    os.makedirs(person_dir)

# Start webcam
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

count = 0
MAX_IMAGES = 100
frame_count = 0  # for skipping frames

print("Collecting faces... Press 'q' to quit early.")

while count < MAX_IMAGES:
    ret, frame = cap.read()
    if not ret:
        break

    # Skip detection for some frames to reduce lag
    frame_count += 1
    if frame_count % 3 == 0:  # detect every 3 frames
        # Resize for faster detection
        small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
        face_locations_small = face_recognition.face_locations(rgb_small)

        # Scale back to original frame size
        face_locations = [(top*4, right*4, bottom*4, left*4) for (top, right, bottom, left) in face_locations_small]

        # Capture face
        if face_locations:
            top, right, bottom, left = face_locations[0]
            face_image = frame[top:bottom, left:right]
            img_path = os.path.join(person_dir, f"{count}.jpg")
            cv2.imwrite(img_path, face_image)
            count += 1

    # Draw rectangles
    for (top, right, bottom, left) in face_locations if 'face_locations' in locals() else []:
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)

    # Show count overlay
    cv2.putText(frame, f"Images: {count}/{MAX_IMAGES}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    cv2.imshow("Collecting Faces", frame)
    key = cv2.waitKey(1)

    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print(f"Finished! Total images: {count}")
