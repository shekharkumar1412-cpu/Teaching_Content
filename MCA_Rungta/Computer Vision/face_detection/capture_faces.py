import cv2
import os

person_name = input("Enter person name: ")

save_path = os.path.join("dataset", person_name)
os.makedirs(save_path, exist_ok=True)

# Turning on the camera
camera = cv2.VideoCapture(0)

# Get the current Python file directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# XML file location
cascade_path = os.path.join(
    BASE_DIR,
    "haarcascade_frontalface_default.xml"
)


# Load Haar Cascade a machine learning-based object detection algorithm.
# It uses features such as differences in pixel intensities 
# to detect facial patterns.
face_detector = cv2.CascadeClassifier(cascade_path)

# Verify loading
if face_detector.empty():
    raise FileNotFoundError(
        f"Haar Cascade XML not found or invalid: {cascade_path}"
    )

print("Haar Cascade loaded successfully!")


# clicking 100 pictures of each user
count = 0

while count < 100:

    ret, frame = camera.read()

        # ret	Boolean value (True or False) indicating whether the 
        # frame was captured successfully.
    if not ret:
        break

    gray = cv2.cvtColor(
        frame, cv2.COLOR_BGR2GRAY
    )

        # Multiscale searches for faces in an image.
    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.2,
        minNeighbors=5   # This parameter helps reduce false face detections.
    )

    for (x, y, w, h) in faces:

        count += 1

        face = gray[y:y+h, x:x+w]

        face = cv2.resize(face, (200, 200))

        filename = os.path.join(
            save_path,
            f"{count}.jpg"
        )

        cv2.imwrite(filename, face)

        cv2.rectangle(
            frame,
            (x, y),
            (x+w, y+h),
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Images: {count}",
            (x, y-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

    cv2.imshow("Face Collection", frame)

    if cv2.waitKey(100) & 0xFF == ord('q'):
        break

camera.release()
cv2.destroyAllWindows()

print("Face images collected successfully!")
