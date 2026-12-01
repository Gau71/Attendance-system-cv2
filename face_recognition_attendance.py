import cv2
import numpy as np
import os
import csv
from datetime import datetime

DATASET_DIR = "dataset"
MODEL_FILE = "trainer.yml"
NAMES_FILE = "names.txt"
ATTENDANCE_FILE = "attendance.csv"

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


def capture_faces():
    name = input("Enter person name: ").strip()
    if not name:
        print("Name is required.")
        return

    person_dir = os.path.join(DATASET_DIR, name)
    os.makedirs(person_dir, exist_ok=True)

    cam = cv2.VideoCapture(0)
    count = 0
    print("Look at the camera. Press q to stop.")

    while True:
        ok, frame = cam.read()
        if not ok:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            count += 1
            face_img = gray[y:y + h, x:x + w]
            cv2.imwrite(os.path.join(person_dir, f"{count}.jpg"), face_img)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        cv2.imshow("Capturing Faces", frame)
        if cv2.waitKey(1) & 0xFF == ord("q") or count >= 50:
            break

    cam.release()
    cv2.destroyAllWindows()
    print(f"Saved {count} face images for {name}.")


def train_model():
    if not os.path.isdir(DATASET_DIR):
        print("Dataset folder not found. Capture faces first.")
        return

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    faces = []
    labels = []
    names = []

    for label, person in enumerate(sorted(os.listdir(DATASET_DIR))):
        person_dir = os.path.join(DATASET_DIR, person)
        if not os.path.isdir(person_dir):
            continue
        names.append(person)
        for file_name in os.listdir(person_dir):
            path = os.path.join(person_dir, file_name)
            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                faces.append(img)
                labels.append(label)

    if not faces:
        print("No face images found.")
        return

    recognizer.train(faces, np.array(labels))
    recognizer.write(MODEL_FILE)

    with open(NAMES_FILE, "w") as f:
        for name in names:
            f.write(name + "\n")

    print("Model trained successfully.")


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
            return False

    with open(ATTENDANCE_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        if not rows:
            writer.writerow(["Name", "Date", "Time"])
        writer.writerow([name, date, time])
    return True


def recognize_and_mark():
    if not os.path.exists(MODEL_FILE) or not os.path.exists(NAMES_FILE):
        print("Train the model first.")
        return

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(MODEL_FILE)

    with open(NAMES_FILE) as f:
        names = [line.strip() for line in f if line.strip()]

    cam = cv2.VideoCapture(0)
    print("Press q to stop.")

    while True:
        ok, frame = cam.read()
        if not ok:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            face_img = gray[y:y + h, x:x + w]
            label, confidence = recognizer.predict(face_img)

            if confidence < 70:
                name = names[label]
                if mark_attendance(name):
                    print(f"Attendance marked: {name}")
            else:
                name = "Unknown"

            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, name, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.imshow("Face Recognition Attendance", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cam.release()
    cv2.destroyAllWindows()


def main():
    while True:
        print("\n1. Capture Faces")
        print("2. Train Model")
        print("3. Mark Attendance")
        print("4. Exit")
        choice = input("Choose option: ").strip()

        if choice == "1":
            capture_faces()
        elif choice == "2":
            train_model()
        elif choice == "3":
            recognize_and_mark()
        elif choice == "4":
            break
        else:
            print("Invalid choice.")


if __name__ == "__main__":
    main()
