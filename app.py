from flask import Flask, Response, render_template_string
import cv2
import os
import csv
from datetime import datetime

app = Flask(__name__)

MODEL_FILE = "trainer.yml"
NAMES_FILE = "names.txt"
ATTENDANCE_FILE = "attendance.csv"

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

recognizer = None
names = []
if os.path.exists(MODEL_FILE) and os.path.exists(NAMES_FILE):
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(MODEL_FILE)
    with open(NAMES_FILE) as f:
        names = [line.strip() for line in f if line.strip()]


def mark_attendance(name):
    now = datetime.now()
    date = now.strftime("%Y-%m-%d")
    time = now.strftime("%H:%M:%S")
    rows = []
    if os.path.exists(ATTENDANCE_FILE):
        with open(ATTENDANCE_FILE, newline="") as f:
            rows = list(csv.reader(f))
    for row in rows:
        if len(row) >= 2 and row[0] == name and row[1] == date:
            return
    with open(ATTENDANCE_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        if not rows:
            writer.writerow(["Name", "Date", "Time"])
        writer.writerow([name, date, time])


def generate_frames():
    cam = cv2.VideoCapture(0)
    while True:
        ok, frame = cam.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        for (x, y, w, h) in faces:
            name = "Unknown"
            if recognizer is not None:
                label, confidence = recognizer.predict(gray[y:y + h, x:x + w])
                if confidence < 70:
                    name = names[label]
                    mark_attendance(name)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, name, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        ok, buffer = cv2.imencode(".jpg", frame)
        if not ok:
            continue
        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" +
               buffer.tobytes() + b"\r\n")


PAGE = """
<!doctype html>
<html>
<head><title>Face Recognition Attendance</title></head>
<body style="font-family:Arial;text-align:center;background:#111;color:#fff">
<h1>Face Recognition Attendance System</h1>
<img src="/video_feed" width="720">
<p>Camera ke samne aao, attendance auto mark ho jayegi.</p>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(PAGE)


@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


if __name__ == "__main__":
    app.run(debug=True)
