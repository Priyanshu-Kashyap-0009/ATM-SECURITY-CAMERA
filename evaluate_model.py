import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import numpy as np

# Loading Model
model = tf.keras.models.load_model("Security_Model.h5")
print("Model loaded successfully!")

# Dataset Path
dataset_path = r"C:\Users\hp\Desktop\Security\Security Training data"

# Data Generator (Validation/Test)
datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)

test_gen = datagen.flow_from_directory(
    dataset_path,
    target_size=(224, 224),
    batch_size=32,
    class_mode='binary',    # FIXED
    subset="validation",
    shuffle=False
)

# Evaluate Model
loss, acc = model.evaluate(test_gen)
print(f"\n Model Accuracy on Test Data: {acc*100:.2f}%")

# Predictions
y_true = test_gen.classes
y_pred_probs = model.predict(test_gen)
y_pred = (y_pred_probs > 0.5).astype("int32").flatten()

# Classification Report
print("\nClassification Report:\n", classification_report(
    y_true, 
    y_pred, 
    target_names=list(test_gen.class_indices.keys())
))

# Confusion Matrix (Matplotlib)
cm = confusion_matrix(y_true, y_pred)
classes = list(test_gen.class_indices.keys())

plt.figure(figsize=(6, 5))
plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
plt.title("Confusion Matrix")
plt.colorbar()
tick_marks = np.arange(len(classes))
plt.xticks(tick_marks, classes, rotation=45)
plt.yticks(tick_marks, classes)

# Writing numbers inside matrix
thresh = cm.max() / 2
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j, i, cm[i, j],
                 horizontalalignment="center",
                 color="white" if cm[i, j] > thresh else "black")

plt.ylabel("Actual")
plt.xlabel("Predicted")
plt.tight_layout()
plt.show()
