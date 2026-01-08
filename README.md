🔐 ATM Face Obstruction Detection & Alert System :

This project is a real-time ATM Security System built using OpenCV, MediaPipe, and TensorFlow Lite.
It detects whether a person entering an ATM is clearly visible or hiding their face using masks, helmets, sunglasses, hands, or cloth.
If an obstructed face is detected, the system triggers an alert (beep sound), captures evidence, and sends an email notification.

The system supports both laptop webcam and mobile phone camera (IP Webcam).

🎯 Key Features
✅ Real-time face detection using MediaPipe
✅ Face obstruction classification using TFLite deep learning model
✅ Detects masks, helmets, sunglasses, hand-covered faces, etc.
✅ Automatic beep alert for obstructed faces
✅ Screenshot capture of suspicious activity
✅ Email alert system with image attachment
✅ Supports mobile camera via IP Webcam
✅ Works under different lighting conditions
✅ Lightweight and optimized for low-resource systems

🛠️ Technologies Used :
Python
OpenCV
MediaPipe
TensorFlow Lite
NumPy

⚙️ How It Works

1.Captures live video from webcam or mobile camera.
2.Detects faces using MediaPipe.
3.Crops and enhances the detected face region.
4.Classifies face as Clear or Obstructed using a trained TFLite model.
5.If face is obstructed:
->Beep alert is triggered
->Screenshot is saved
->Email alert is sent with image
6.If face is clear, no alert is generated.Camera Support)
