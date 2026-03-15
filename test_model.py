# code to detect the image
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
import matplotlib.pyplot as plt

print("Loading model...")
model = tf.keras.models.load_model('landmark_detection_model.h5')

TEST_IMAGE_PATH = './images/e6f8a90e595ca5d3.jpg' 

print("Processing image...")
img = image.load_img(TEST_IMAGE_PATH, target_size=(224, 224))
img_array = image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)
img_array = img_array / 255.0

print("Making prediction...")
predictions = model.predict(img_array)
predicted_class = np.argmax(predictions[0])
confidence = np.max(predictions[0]) * 100

plt.imshow(img)
plt.title(f"Predicted Landmark ID: {predicted_class}\nConfidence: {confidence:.2f}%")
plt.axis('off')
plt.show()

print(f"\nResult: The model thinks this is Landmark Class #{predicted_class} with {confidence:.2f}% confidence.")