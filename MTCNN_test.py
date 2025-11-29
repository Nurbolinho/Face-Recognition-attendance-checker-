import cv2
from mtcnn import MTCNN

# Initialize the MTCNN face detector
detector = MTCNN()

# Open a connection to the default webcam (index 0)
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Convert the frame to RGB (MTCNN expects RGB images)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Detect faces in the frame
    results = detector.detect_faces(frame_rgb)

    # Draw bounding boxes around detected faces
    for result in results:
        x, y, width, height = result['box']
        cv2.rectangle(frame, (x, y), (x + width, y + height), (0, 255, 0), 2)
        # Optionally, you can also draw facial landmarks
        for key, point in result['keypoints'].items():
            cv2.circle(frame, point, 2, (0, 0, 255), 2)

    # Display the output frame
    cv2.imshow("Face Detection", frame)

    # Exit when 'q' key is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()
