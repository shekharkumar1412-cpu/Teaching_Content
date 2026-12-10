import cv2
import os
import numpy as np

dataset_path = "dataset"

faces = []
labels = []

label_dict = {}

current_label = 0

for person in os.listdir(dataset_path):

    person_path = os.path.join(
        dataset_path, person
    )

    if not os.path.isdir(person_path):
        continue

    label_dict[current_label] = person

    for image_name in os.listdir(person_path):

        image_path = os.path.join(
            person_path, image_name
        )

        image = cv2.imread(
            image_path,
            cv2.IMREAD_GRAYSCALE
        )

        if image is None:
            continue

        image = cv2.resize(image, (200, 200))

        faces.append(image)
        labels.append(current_label)

    current_label += 1

labels = np.array(labels)




'''LBPH is used for face recognition.

It works by:
1. Dividing the face image into small regions.
2. Comparing each pixel with its neighbouring pixels.
3. Generating binary patterns.
4. Creating histograms from these patterns.
5. Comparing histograms to recognise a person.
LBPH is suitable for a small educational project because 
it is relatively simple and works without a GPU.'''
recognizer = cv2.face.LBPHFaceRecognizer_create()

recognizer.train(faces, labels)

os.makedirs("trainer", exist_ok=True)

recognizer.save("trainer/face_model.yml")

np.save("trainer/labels.npy", label_dict)

print("Model training completed!")
print("Number of images:", len(faces))
print("Registered persons:", label_dict)
