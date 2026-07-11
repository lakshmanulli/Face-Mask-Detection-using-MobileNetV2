import cv2
import numpy as np
from tensorflow.keras.models import load_model

# ==============================
# Load Trained Model
# ==============================
model = load_model("models/face_mask_detector.keras")

# Class Labels
classes = ["With Mask", "Without Mask"]

# ==============================
# Load Face Detector
# ==============================
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# ==============================
# Start Webcam
# ==============================
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Cannot access webcam.")
    exit()

print("Press 'q' to quit.")

while True:

    ret, frame = cap.read()

    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.2,
        minNeighbors=5,
        minSize=(60, 60)
    )

    for (x, y, w, h) in faces:

        face = frame[y:y+h, x:x+w]

        # Preprocess
        face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        face = cv2.resize(face, (224, 224))
        face = face.astype("float32") / 255.0
        face = np.expand_dims(face, axis=0)

        # Prediction
        prediction = model.predict(face, verbose=0)

        confidence = np.max(prediction)
        label_index = np.argmax(prediction)

        label = classes[label_index]

        if label == "With Mask":
            color = (0, 255, 0)
        else:
            color = (0, 0, 255)

        text = f"{label} ({confidence*100:.2f}%)"

        # Draw Bounding Box
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)

        # Draw Label
        cv2.rectangle(frame, (x, y-30), (x+w, y), color, -1)

        cv2.putText(
            frame,
            text,
            (x + 5, y - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2
        )

    cv2.imshow("Face Mask Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()