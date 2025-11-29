from flask import Flask, render_template, Response
import cv2
import numpy as np
from mtcnn import MTCNN
import tensorflow as tf
import csv
from datetime import datetime
import os

app = Flask(__name__)

model = tf.keras.models.load_model("MTCNN_CNN.h5")

class_indices = {
    'Ablay Khamiyev': 0,
    'Aidyn Marat': 1,
    'Bekzat Erman': 2,
    'Farukh Zhubatkhan': 3,
    'Inkar Minkenova': 4,
    'MuhammadAli Javed': 5,
    'Nurbolat Kairbolatov': 6,
    'Zhan Kazikhanov': 7,
    'Zhansaya Aralkhan': 8
}
index_to_label = {v: k for k, v in class_indices.items()}

camera = cv2.VideoCapture(0)
detector = MTCNN()
THRESHOLD = 0.7

logged_names = set()
LOG_FILE = "log.csv"

# Создаём файл лога с заголовками, если он не существует
if not os.path.exists(LOG_FILE):
    with open(LOG_FILE, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(["Name", "Date", "Time"])

def log_recognition(name):
    now = datetime.now()
    date_str = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%H:%M:%S")
    with open(LOG_FILE, mode='a', newline='') as file:
        writer = csv.writer(file)
        writer.writerow([name, date_str, time_str])

def generate_frames():
    while True:
        success, frame = camera.read()
        if not success:
            break

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = detector.detect_faces(frame_rgb)

        for result in results:
            x, y, w, h = result['box']
            x, y = max(0, x), max(0, y)
            x2 = min(x + w, frame.shape[1])
            y2 = min(y + h, frame.shape[0])

            face = frame[y:y2, x:x2]
            if face.size == 0 or face.shape[0] < 10 or face.shape[1] < 10:
                continue

            face_resized = cv2.resize(face, (224, 224))
            face_resized = face_resized.astype("float32") / 255.0
            face_resized = np.expand_dims(face_resized, axis=0)

            predictions = model.predict(face_resized, verbose=0)
            max_prob = np.max(predictions[0])
            predicted_class = np.argmax(predictions[0])
            student_name = "Unknown" if max_prob < THRESHOLD else index_to_label[predicted_class]

            # Логируем только если ещё не логировали в этой сессии
            if student_name != "Unknown" and student_name not in logged_names:
                logged_names.add(student_name)
                log_recognition(student_name)

            cv2.rectangle(frame, (x, y), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"{student_name} ({max_prob:.2f})", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video')
def video():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == "__main__":
    app.run(debug=True)
