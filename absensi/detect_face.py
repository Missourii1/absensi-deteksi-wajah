import cv2
import face_recognition
import pickle
import numpy as np
import pandas as pd
import os
from datetime import datetime

with open("face_encodings.pkl", "rb") as f:
    KNOWN_ENCODINGS, KNOWN_NAMES = pickle.load(f)

ATTENDANCE_FILE = "attendance.xlsx"

if not os.path.exists(ATTENDANCE_FILE):
    df = pd.DataFrame(columns=["Nama", "Tanggal", "Waktu"])
    df.to_excel(ATTENDANCE_FILE, index=False)

def mark_attendance(name):
    df = pd.read_excel(ATTENDANCE_FILE)
    today = datetime.now().strftime("%Y-%m-%d")
    time_now = datetime.now().strftime("%H:%M:%S")
    if not ((df["Nama"] == name) & (df["Tanggal"] == today)).any():
        new_data = {
            "Nama": name,
            "Tanggal": today,
            "Waktu": time_now
        }
        df = pd.concat([df, pd.DataFrame([new_data])], ignore_index=True)
        df.to_excel(ATTENDANCE_FILE, index=False)
        print(f"[ABSEN] {name} tercatat")

age_net = cv2.dnn.readNetFromCaffe(
    "models/age_deploy.prototxt",
    "models/age_net.caffemodel"
)

AGE_BUCKETS = ['(0-2)','(4-6)','(8-12)','(15-20)','(25-32)','(38-43)','(48-53)','(60-100)']

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    locations = face_recognition.face_locations(rgb)
    encodings = face_recognition.face_encodings(rgb, locations)
    for (top, right, bottom, left), face_encoding in zip(locations, encodings):
        matches = face_recognition.compare_faces(KNOWN_ENCODINGS, face_encoding)
        name = "Unknown"
        if True in matches:
            match_index = matches.index(True)
            name = KNOWN_NAMES[match_index]
            mark_attendance(name)
        face_img = frame[top:bottom, left:right]
        if face_img.size > 0:
            blob = cv2.dnn.blobFromImage(
                face_img, 1.0, (227, 227),
                (78.426, 87.768, 114.895), swapRB=False
            )
            age_net.setInput(blob)
            age_preds = age_net.forward()
            age = AGE_BUCKETS[age_preds[0].argmax()]
        else:
            age = ""
        cv2.rectangle(frame, (left, top), (right, bottom), (0,255,0), 2)
        cv2.putText(frame, f"{name} {age}", (left, top-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
    cv2.imshow("Face Attendance System", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
