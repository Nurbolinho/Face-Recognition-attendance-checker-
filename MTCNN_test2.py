import cv2
from mtcnn import MTCNN

# Initialize the MTCNN face detector
detector = MTCNN()

# Open a connection to the default webcam (index 0)
cap = cv2.VideoCapture(0)

# Optionally, set a lower resolution for the capture (e.g., 640x480)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

frame_count = 0
scale_factor = 0.5  # Scale down by 50% for detection

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1
    display_frame = frame.copy()

    # Process every 3rd frame for detection
    if frame_count % 3 == 0:
        # Downscale the frame to speed up detection
        small_frame = cv2.resize(frame, None, fx=scale_factor, fy=scale_factor)
        small_frame_rgb = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        # Detect faces in the smaller frame
        results = detector.detect_faces(small_frame_rgb)

        # Scale detected boxes back to original frame size and draw them
        for result in results:
            x, y, w, h = result['box']
            # Scale coordinates back
            x = int(x / scale_factor)
            y = int(y / scale_factor)
            w = int(w / scale_factor)
            h = int(h / scale_factor)
            cv2.rectangle(display_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

            # Draw facial landmarks, scaling the points as well
            for key, point in result['keypoints'].items():
                px = int(point[0] / scale_factor)
                py = int(point[1] / scale_factor)
                cv2.circle(display_frame, (px, py), 2, (0, 0, 255), 2)

    # Display the processed frame
    cv2.imshow("Face Detection", display_frame)

    # Exit loop when 'q' key is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()
