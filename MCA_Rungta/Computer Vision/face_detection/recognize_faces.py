
import os
import cv2
import numpy as np

# Get main project directory
base_dir = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

# Load trained face recognition model


model_path = os.path.join(
    base_dir, "trainer", "face_model.yml"
)

labels_path = os.path.join(
    base_dir, "trainer", "labels.npy"
)

if not os.path.exists(model_path):
    raise FileNotFoundError("Face model not found!")

if not os.path.exists(labels_path):
    raise FileNotFoundError("Labels file not found!")

recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read(model_path)

labels = np.load(
    labels_path,
    allow_pickle=True
).item()

print("Face recognition model loaded!")

# Load Haar Cascade

cascade_path = os.path.join(
    base_dir,
    "trainer",
    "haarcascade_frontalface_default.xml"
)

face_detector = cv2.CascadeClassifier(cascade_path)

if face_detector.empty():
    raise IOError("Haar Cascade XML file not loaded!")

print("Haar Cascade loaded successfully!")

# Start webcam
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    raise IOError("Cannot access webcam!")

print("Webcam started successfully!")


# Face recognition
while True:

    ret, frame = camera.read()

    if not ret:
        print("Unable to capture frame!")
        break

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    detected_faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.2,
        minNeighbors=5
    )

    for (x, y, w, h) in detected_faces:

        face = gray[y:y+h, x:x+w]

        face = cv2.resize(face, (200, 200))

        label, confidence = recognizer.predict(face)

        if confidence < 65 and label in labels:

            name = str(labels[label])
            color = (0, 255, 0)

        else:

            name = "Unknown"
            color = (0, 0, 255)

        cv2.rectangle(
            frame,
            (x, y),
            (x+w, y+h),
            color,
            2
        )

        cv2.putText(
            frame,
            f"{name} ({confidence:.1f})",
            (x, y-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )

    cv2.imshow(
        "Face Recognition System",
        frame
    )

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


# Release resources
camera.release()
cv2.destroyAllWindows()
print("Face recognition stopped!")
