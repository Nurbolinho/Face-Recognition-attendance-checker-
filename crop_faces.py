import os
import cv2
from mtcnn import MTCNN

def crop_faces_from_folder(input_folder, output_folder, target_size=(224, 224)):
    # Create the output folder if it doesn't exist
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    
    # Initialize the MTCNN detector
    detector = MTCNN()  # Без лишних аргументов


    # Iterate over each student folder
    for student in os.listdir(input_folder):
        student_path = os.path.join(input_folder, student)
        if os.path.isdir(student_path):
            output_student_folder = os.path.join(output_folder, student)
            if not os.path.exists(output_student_folder):
                os.makedirs(output_student_folder)
            
            # Process each image in the student's folder
            for file in os.listdir(student_path):
                if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    img_path = os.path.join(student_path, file)
                    img = cv2.imread(img_path)
                    if img is None:
                        continue

                    # Convert the image from BGR to RGB
                    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    
                    # Detect faces in the image
                    detections = detector.detect_faces(rgb)
                    if len(detections) > 0:
                        # Use the first detected face (you can also handle multiple detections if needed)
                        x, y, w, h = detections[0]['box']
                        # Ensure the bounding box coordinates are within image bounds
                        x, y = max(0, x), max(0, y)
                        face = img[y:y+h, x:x+w]

                        # Resize the face to the target size
                        face_resized = cv2.resize(face, target_size)
                        
                        # Save the cropped face image
                        output_path = os.path.join(output_student_folder, file)
                        cv2.imwrite(output_path, face_resized)
                        print(f"Cropped and saved face from {img_path} to {output_path}")

if __name__ == "__main__":
    input_folder = "Students"    # Folder with subfolders of original images
    output_folder = "Students_face"  # Folder to save cropped face images
    crop_faces_from_folder(input_folder, output_folder)
