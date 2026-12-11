import tensorflow as tf
import numpy as np

from tensorflow.keras.preprocessing import image # type: ignore

# Load trained model
model = tf.keras.models.load_model(
    "medical_imaging_model.keras"
)

# Use the same class ordering as training
class_names = ["NORMAL", "PNEUMONIA"]

# Image path
img_path = "sample_xray.jpeg"

# Load and resize image
img = image.load_img(
    img_path,
    target_size=(224, 224)
)

# Convert image into array
img_array = image.img_to_array(img)

# Normalise
img_array = img_array / 255.0

# Add batch dimension
img_array = np.expand_dims(
    img_array,
    axis=0
)

# Prediction
prediction = model.predict(img_array)

score = prediction[0][0]

predicted_class = int(score >= 0.5)

print("Predicted Class:", class_names[predicted_class])

print("Model Score:", score)
