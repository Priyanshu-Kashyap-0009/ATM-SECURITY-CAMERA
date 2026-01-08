# 🔐 ATM SECURITY CAMERA

This project is a real-time **ATM Security System** built using OpenCV, MediaPipe, and TensorFlow Lite. It detects whether a person entering an ATM is clearly visible or hiding their face using masks, helmets, sunglasses, hands, or cloth.

> [!IMPORTANT]
> If an obstructed face is detected, the system triggers an alert (beep sound), captures evidence, and sends an email notification.

The system supports both laptop webcams and mobile phone cameras via **IP Webcam**.

---

### 🎯 Key Features
- ✅ **Real-time face detection** using MediaPipe
- ✅ **Face obstruction classification** using TFLite deep learning model
- ✅ **Detects multiple obstructions** (masks, helmets, sunglasses, hands, etc.)
- ✅ **Automatic beep alert** for obstructed faces
- ✅ **Screenshot capture** of suspicious activity
- ✅ **Email alert system** with image attachment
- ✅ **Mobile camera support** via IP Webcam
- ✅ **Optimized** for low-resource systems

---

### 🛠️ Technologies Used
* **Language:** Python
* **Computer Vision:** OpenCV, MediaPipe
* **Deep Learning:** TensorFlow Lite
* **Data Handling:** NumPy

---

### ⚙️ How It Works
1. **Live Feed:** Captures live video from webcam or mobile camera.
2. **Detection:** Detects faces using MediaPipe.
3. **Processing:** Crops and enhances the detected face region.
4. **Classification:** Classifies face as *Clear* or *Obstructed* using a trained TFLite model.
5. **Action:** If the face is obstructed:
    * 🚨 Beep alert is triggered
    * 📸 Screenshot is saved
    * 📧 Email alert is sent with image
6. **Pass:** If face is clear, no alert is generated.
