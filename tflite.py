import tensorflow as tf

# Loading our trained model
model = tf.keras.models.load_model("Security_Model.h5")

# Convert model to TensorFlow Lite (TFLite)
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

# Save the TFLite model as a copy
with open("Security_Model_TFLite.tflite", "wb") as f:
    f.write(tflite_model)

print("Security_Model_TFLite.tflite has been created successfully!")
