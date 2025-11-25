import cv2
import os
import smtplib
import time
import threading
from email.message import EmailMessage
from flask import Flask, Response
from twilio.rest import Client

# Twilio Credentials
TWILIO_SID = "AC3b32ef937965b8362c72489f3ceffa56"
TWILIO_AUTH_TOKEN = "df99bcad09cf4533437a27f82b46b3c6"
TWILIO_PHONE_NUMBER = "+15306434418"
RECIPIENT_PHONE_NUMBER =  "+919175047704"

# Email Credentials
EMAIL_SENDER = "mli491587@gmail.com"
EMAIL_PASSWORD = "wqen yqil ouih alvt"
EMAIL_RECEIVER = "mihirlimaye2021.etc@mmcoe.edu.in"
SMTP_SERVER = "smtp.gmail.com"
SMTP_PORT = 587

# Google Drive Configuration
FOLDER_NAME = "ALERTS"

# Flask App for Live Streaming
app = Flask(__name__)

# ✅ Use a Single Camera Instance
camera = cv2.VideoCapture(0, cv2.CAP_V4L2)
camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
camera.set(cv2.CAP_PROP_FPS, 15)
camera.set(3, 640)
camera.set(4, 480)

# Variable to track last SMS time
last_sms_time = 0

def generate_frames():
    global camera
    while True:
        success, frame = camera.read()
        if not success:
            continue
        ret, buffer = cv2.imencode('.jpg', frame)
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

@app.route('/video')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

def send_sms_alert(image_url):
    global last_sms_time
    current_time = time.time()

    if current_time - last_sms_time >= 5:
        client = Client(TWILIO_SID, TWILIO_AUTH_TOKEN)
        message = client.messages.create(
            body=f"Alert: A person has been detected! View image: {image_url}",
            from_=TWILIO_PHONE_NUMBER,
            to=RECIPIENT_PHONE_NUMBER
        )
        last_sms_time = current_time
        print(f"✅ SMS Sent! Message SID: {message.sid}")
    else:
        print("⏳ SMS skipped to prevent spamming.")

def send_email_alert(image_path, image_url):
    msg = EmailMessage()
    msg["Subject"] = "🚨 Security Alert: Person Detected!"
    msg["From"] = EMAIL_SENDER
    msg["To"] = EMAIL_RECEIVER
    msg.set_content(f"A person has been detected! View the image here: {image_url}")

    with open(image_path, "rb") as img:
        msg.add_attachment(img.read(), maintype="image", subtype="jpeg", filename=os.path.basename(image_path))

    with smtplib.SMTP(SMTP_SERVER, SMTP_PORT) as server:
        server.starttls()
        server.login(EMAIL_SENDER, EMAIL_PASSWORD)
        server.send_message(msg)
    print("✅ Email Sent!")

def upload_to_drive(image_path):
    retry_attempts = 3  # Try 3 times before failing
    for attempt in range(retry_attempts):
        result = os.system(f"rclone copy {image_path} gdrive:/{FOLDER_NAME}/")
       
        if result == 0:
            print(f"✅ Image {image_path} uploaded to Google Drive!")
            return  # Success, exit function
       
        print(f"⚠️ Google Drive upload failed. Retrying ({attempt+1}/{retry_attempts})...")
        time.sleep(10)  # Wait 10 seconds before retrying
   
    print("❌ Failed to upload image after multiple attempts.")

#def upload_to_drive(image_path):
    #os.system(f"rclone copy {image_path} gdrive:/{FOLDER_NAME}/")
    #print(f"✅ Image {image_path} uploaded to Google Drive!")

def capture_and_notify():
    global camera
    ret, frame = camera.read()

    if ret:
        timestamp = int(time.time())
        image_path = f"detected_{timestamp}.jpg"
        cv2.imwrite(image_path, frame)
        print(f"📸 Image Captured: {image_path}")

        # Upload Image
        upload_to_drive(image_path)

        # Generate Public Link (Replace with your folder link)
        image_url = f"https://drive.google.com/drive/folders/1a-d8qYj9tL40M_4Z4WuRx-fdETqsedqC"

        # Send Alerts
        send_sms_alert(image_url)
        send_email_alert(image_path, image_url)

        # Remove local image after upload
        os.remove(image_path)

def detect_objects():
    global camera
    classNames = []
    classFile = "/home/pi/Desktop/Object_Detection_Files/coco.names"
    with open(classFile, "rt") as f:
        classNames = f.read().rstrip("\n").split("\n")

    configPath = "/home/pi/Desktop/Object_Detection_Files/ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt"
    weightsPath = "/home/pi/Desktop/Object_Detection_Files/frozen_inference_graph.pb"

    net = cv2.dnn_DetectionModel(weightsPath, configPath)
    net.setInputSize(320, 320)
    net.setInputScale(1.0 / 127.5)
    net.setInputMean((127.5, 127.5, 127.5))
    net.setInputSwapRB(True)

    while True:
        success, img = camera.read()
        if not success:
            continue

        classIds, confs, bbox = net.detect(img, confThreshold=0.45, nmsThreshold=0.2)
        if classIds is None or confs is None or bbox is None:  ###############################################
            continue
        for classId, confidence, box in zip(classIds.flatten(), confs.flatten(), bbox):
            className = classNames[classId - 1]
            if className == "person":
                print("🚨 Person detected!")
                capture_and_notify()
                break  # Avoid multiple alerts for the same frame

        cv2.imshow("Output", img)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

if __name__ == "__main__":
    # Run Object Detection in a Separate Thread
    detection_thread = threading.Thread(target=detect_objects)
    detection_thread.start()

    # Start Flask App for Live Streaming
    app.run(host='0.0.0.0', port=5000, debug=False)
