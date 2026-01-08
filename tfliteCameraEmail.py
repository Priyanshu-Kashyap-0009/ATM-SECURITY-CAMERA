import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
import winsound
import os
from datetime import datetime
import smtplib
from email.message import EmailMessage

# EMAIL CONFIGURATION 

SENDER_EMAIL = "sender@gmail.com"
APP_PASSWORD = "0000 0000 0000 0000"  # 16-character app password
RECEIVER_EMAIL = "receiver@gmail.com"


def send_email_alert(image_path):
    """ Sends an alert email with an attached screenshot """
    try:
        msg = EmailMessage()
        msg["Subject"] = "ATM Security Alert - Obstructed Face Detected"
        msg["From"] = SENDER_EMAIL
        msg["To"] = RECEIVER_EMAIL

        msg.set_content(
            "Warning!\nAn obstructed face has been detected inside the ATM.\nImage attached."
        )

        with open(image_path, "rb") as f:
            img_data = f.read()
        msg.add_attachment(img_data, maintype="image", subtype="jpeg",
                           filename=os.path.basename(image_path))

        server = smtplib.SMTP_SSL("smtp.gmail.com", 465)
        server.login(SENDER_EMAIL, APP_PASSWORD)
        server.send_message(msg)
        server.quit()

        print("[EMAIL ALERT SENT]")

    except Exception as e:
        print("[EMAIL FAILED]", e)



# LOADING TFLITE MODEL
interpreter = tf.lite.Interpreter(model_path="Security_Model_TFLite.tflite")
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# Creating directory for obstructed screenshots
screenshot_dir = "Obstructed_Screenshots"
os.makedirs(screenshot_dir, exist_ok=True)

# MEDIAPIPE FACE DETECTOR
mp_face_detection = mp.solutions.face_detection
face_detection = mp_face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.5)


# CAMERA SELECTION (Webcam or Mobile Camera)

# For mobile camera (IP Webcam): Replace the URL below:
cap = cv2.VideoCapture("xyz/video")

# For normal laptop webcam:
# cap = cv2.VideoCapture(0)

email_cooldown = 0

while True:
    ret, frame = cap.read()      
    if not ret:
      break

    # If camera is vertical → rotate video
    frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)

    # Rotate the frame AFTER ret is defined
    # frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)  -- for mobile camera

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_detection.process(rgb_frame)

    if results.detections:
        for detection in results.detections:
            bboxC = detection.location_data.relative_bounding_box
            h, w, c = frame.shape
            x = int(bboxC.xmin * w)
            y = int(bboxC.ymin * h)
            w_box = int(bboxC.width * w)
            h_box = int(bboxC.height * h)

            x1, y1 = max(0, x), max(0, y)
            x2, y2 = min(frame.shape[1], x + w_box), min(frame.shape[0], y + h_box)
            face = frame[y1:y2, x1:x2]

            if face.size == 0:
                continue

            # Enhance brightness & contrast
            hsv = cv2.cvtColor(face, cv2.COLOR_BGR2HSV)
            h_ch, s_ch, v_ch = cv2.split(hsv)
            v_ch = cv2.equalizeHist(v_ch)
            hsv = cv2.merge((h_ch, s_ch, v_ch))
            face = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

            lab = cv2.cvtColor(face, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            l = clahe.apply(l)
            lab = cv2.merge((l, a, b))
            face = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
           
            # Model prediction
            img = cv2.resize(face, (224, 224))
            img = np.expand_dims(img, axis=0).astype(np.float32) / 255.0

            interpreter.set_tensor(input_details[0]['index'], img)
            interpreter.invoke()
            prediction = interpreter.get_tensor(output_details[0]['index'])[0]

            if len(prediction) == 2:
                label = "Clear Face" if prediction[0] > prediction[1] else "Show Clear Face !!"
                confidence = float(max(prediction))
            else:
                prob = float(prediction[0])
                label = "Show Clear Face !!" if prob > 0.5 else "Clear Face"
                confidence = abs(prob - 0.5) * 2

            # Draw bounding box + label
            color = (0, 255, 0) if label == "Clear Face" else (0, 0, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"{label} ({confidence:.2f})",
                        (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

            
            # Obstructed face handling
           
            if label == "Show Clear Face !!":

                winsound.Beep(1000, 150)

                # Save screenshot
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = os.path.join(screenshot_dir, f"obstructed_{timestamp}.jpg")
                cv2.imwrite(filename, frame)

                # SEND EMAIL (every 8 seconds max)
                if email_cooldown == 0:
                    send_email_alert(filename)
                    email_cooldown = 240  # ~8 seconds

    else:
        cv2.putText(frame, "No Face Detected", (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

    if email_cooldown > 0:
        email_cooldown -= 1

    # Show window
    cv2.imshow("Security System - Mobile Cam + Email Alert", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
