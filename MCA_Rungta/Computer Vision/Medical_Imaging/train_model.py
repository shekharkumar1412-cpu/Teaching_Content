import os
# Suppress TensorFlow logs
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# Disable oneDNN custom operations message
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import warnings
warnings.filterwarnings('ignore')









# Basic Library Import
import tensorflow as tf
import matplotlib.pyplot as plt


# Dataset location
dataset_path = "chest_xray"

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42

'''seed=42 is used to control randomness so that the 
dataset is shuffled before dividing them into batches
 in a reproducible way every time you run the program.'''

# Loading  training data
train_ds = tf.keras.utils.image_dataset_from_directory(
    dataset_path + "/train",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    seed=SEED
)

# Load validation data
val_ds = tf.keras.utils.image_dataset_from_directory(
    dataset_path + "/val",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    shuffle=False
)

# Load test data
test_ds = tf.keras.utils.image_dataset_from_directory(
    dataset_path + "/test",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    shuffle=False
)

print("Classes:", train_ds.class_names)








# visulaizing some images
import matplotlib.pyplot as plt

class_names = train_ds.class_names

plt.figure(figsize=(10, 8))

for images, labels in train_ds.take(1):  # take(1) means take only 1 batch 
                                                 # from the dataset.
    for i in range(9):

        plt.subplot(3, 3, i + 1)

        plt.imshow(
            images[i].numpy().astype("uint8")
        )

        label = int(labels[i].numpy()[0])

        plt.title(class_names[label])

        plt.axis("off")

plt.tight_layout()
plt.show()






# Preprocessing the images


# Normalise images i.e convert pixel values from 0–255 into 0–1.
normalization_layer = tf.keras.layers.Rescaling(
    1.0 / 255
)
train_ds = train_ds.map(
    lambda x, y: (normalization_layer(x), y)
)
val_ds = val_ds.map(
    lambda x, y: (normalization_layer(x), y)
)
test_ds = test_ds.map(
    lambda x, y: (normalization_layer(x), y)
)





# Improving performance of pipeline via prefecthing

'''AUTOTUNE is a TensorFlow feature that automatically determines 
how much resources should be used to optimize dataset processing.'''
AUTOTUNE = tf.data.AUTOTUNE

'''Prefetching allows TensorFlow to prepare the next batch of images
 while the model is training on the current batch.'''
# 	During model fitting
train_ds = train_ds.prefetch(
    buffer_size=AUTOTUNE
)

# 	During model fitting for validation
val_ds = val_ds.prefetch(
    buffer_size=AUTOTUNE
)

# 	During final evaluation
test_ds = test_ds.prefetch(
    buffer_size=AUTOTUNE
)





# Building the CNN model using transfer learning with MobileNetV2

from tensorflow.keras.applications import MobileNetV2 # type: ignore
from tensorflow.keras import layers, models # type: ignore

# Load pretrained MobileNetV2
base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

# Freeze pretrained layers
base_model.trainable = False

# Build classification model
model = models.Sequential([

    layers.Input(shape=(224, 224, 3)),

    base_model,

    layers.GlobalAveragePooling2D(),
    layers.Dropout(0.3),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.2),
    layers.Dense(1, activation="sigmoid")
])

# Compile model
model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.summary()








# Train the model
from tensorflow.keras.callbacks import EarlyStopping # type: ignore

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=10,
    callbacks=[early_stop]
)




# Visualise training performance
import matplotlib.pyplot as plt

# Accuracy graph
plt.figure(figsize=(8, 5))

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title("Model Accuracy")

plt.xlabel("Epochs")
plt.ylabel("Accuracy")

plt.legend()
plt.show()


# Loss graph
plt.figure(figsize=(8, 5))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.title("Model Loss")

plt.xlabel("Epochs")
plt.ylabel("Loss")

plt.legend()
plt.show()








# Evaluate the model


test_loss, test_accuracy = model.evaluate(
    test_ds
)

print("Test Loss:", test_loss)

print("Test Accuracy:", test_accuracy)

import numpy as np
from sklearn.metrics import (
    classification_report,
    confusion_matrix
)

y_true = np.concatenate([
    labels.numpy().ravel()
    for images, labels in test_ds
])

predictions = model.predict(test_ds)

y_pred = (predictions.ravel() >= 0.5).astype(int)

print(
    classification_report(
        y_true,
        y_pred,
        target_names=train_ds.class_names
    )
)

print("Confusion Matrix:")

print(confusion_matrix(y_true, y_pred))











# Save the trained model
model.save("medical_imaging_model.keras")

print("Model saved successfully!")
