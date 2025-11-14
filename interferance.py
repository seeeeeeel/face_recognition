import cv2
import face_recognition
import pickle
import numpy as np

# Load encodings
with open("encodings.pkl", "rb") as f:
    data = pickle.load(f)

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

DETECTION_INTERVAL = 5  # detect every 5 frames
frame_count = 0

last_face_locations = []
last_face_labels = []

def get_confidence(distance, threshold=0.6):
    if distance > threshold:
        return 0.0
    else:
        return round((1 - distance / threshold) * 100, 2)

print("Starting multi-face recognition. Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Detection step
    if frame_count % DETECTION_INTERVAL == 0:
        small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        face_locations_small = face_recognition.face_locations(rgb_small)
        face_encodings_small = face_recognition.face_encodings(rgb_small, face_locations_small)

        face_locations = []
        face_labels = []

        for loc, enc in zip(face_locations_small, face_encodings_small):
            distances = face_recognition.face_distance(data["encodings"], enc)
            if len(distances) > 0:
                best_idx = np.argmin(distances)
                confidence = get_confidence(distances[best_idx])
                name = data["names"][best_idx] if confidence > 0 else "Unknown"
            else:
                name = "Unknown"
                confidence = 0

            # Scale back to full frame
            top, right, bottom, left = [v*4 for v in loc]
            face_locations.append((top, right, bottom, left))
            face_labels.append(f"{name} ({confidence}%)")

        last_face_locations = face_locations
        last_face_labels = face_labels

    # Draw rectangles and labels for all detected faces
    for (top, right, bottom, left), label in zip(last_face_locations, last_face_labels):
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
        cv2.putText(frame, label, (left, top-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.imshow("Face Recognition Multi-Face", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
