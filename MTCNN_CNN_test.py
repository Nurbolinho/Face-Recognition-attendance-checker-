import cv2
import numpy as np
from mtcnn import MTCNN
import tensorflow as tf

# Load the trained CNN model
model = tf.keras.models.load_model("MTCNN_CNN.h5")

# Class indices from your training generator or a saved file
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

# Invert the dictionary to map indices back to labels
index_to_label = {v: k for k, v in class_indices.items()}

# Initialize MTCNN for face detection
detector = MTCNN()

# Define a probability threshold for recognition
THRESHOLD = 0.7  # Adjust this value based on your experiments

# Open webcam or load a test image
cap = cv2.VideoCapture(0)  # For webcam; use cv2.imread for a single image

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Convert the frame to RGB for MTCNN
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Detect faces
    results = detector.detect_faces(frame_rgb)
    
    for result in results:
        x, y, w, h = result['box']
        # Crop the face region
        face = frame[y:y+h, x:x+w]
        
        # Resize to 224x224, same as training
        face_resized = cv2.resize(face, (224, 224))
        
        # Scale the pixel values the same way as training (1./255 if used)
        face_resized = face_resized.astype("float32") / 255.0
        
        # Add batch dimension [1, 224, 224, 3]
        face_resized = np.expand_dims(face_resized, axis=0)
        
        # Predict the class (student)
        predictions = model.predict(face_resized)
        # predictions[0] is a vector of probabilities for each class
        max_prob = np.max(predictions[0])
        predicted_class = np.argmax(predictions[0])
        
        # If highest probability is below threshold, label as "Unknown"
        if max_prob < THRESHOLD:
            student_name = "Unknown"
        else:
            student_name = index_to_label[predicted_class]
        
        # Draw a bounding box and the predicted name on the frame
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(frame, student_name, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    # Show the result
    cv2.imshow("Face Recognition", frame)
    
    # Press 'q' to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
