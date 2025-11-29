import os
import cv2
import numpy as np

def add_noise(image, mean=0, sigma=35):
    # Create Gaussian noise with specified mean and sigma (standard deviation)
    noise = np.random.normal(mean, sigma, image.shape).astype(np.float32)
    noised = image.astype(np.float32) + noise
    # Clip values to the valid range [0, 255] and convert back to uint8
    noised = np.clip(noised, 0, 255).astype(np.uint8)
    return noised

def augment_images(student_folder):
    # Define the rotation angles (in degrees) for the augmentation.
    angles = [15, 30, -15, -30]
    
    # List only image files (e.g., jpg, jpeg, png)
    image_files = [f for f in os.listdir(student_folder) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    
    for img_file in image_files:
        img_path = os.path.join(student_folder, img_file)
        img = cv2.imread(img_path)
        if img is None:
            print(f"Could not load image: {img_path}")
            continue

        # Create a blurred version with an increased kernel size.
        blurred = cv2.GaussianBlur(img, (19, 19), 0)
        
        # Create a noised version by adding Gaussian noise.
        noised = add_noise(img)
        
        # Construct filenames based on the original name.
        base_name, ext = os.path.splitext(img_file)
        
        # Save the blurred version.
        blurred_filename = f"{base_name}_blur{ext}"
        blurred_path = os.path.join(student_folder, blurred_filename)
        cv2.imwrite(blurred_path, blurred)
        
        # Save the noised version.
        noised_filename = f"{base_name}_noise{ext}"
        noised_path = os.path.join(student_folder, noised_filename)
        cv2.imwrite(noised_path, noised)
        
        # Define a list of image variants: original, blurred, and noised.
        variants = [(img, ""), (blurred, "_blur"), (noised, "_noise")]
        
        # For each variant, perform rotation augmentations.
        for image_variant, variant_suffix in variants:
            (h, w) = image_variant.shape[:2]
            center = (w // 2, h // 2)
            
            for angle in angles:
                # Compute the rotation matrix and apply rotation.
                M = cv2.getRotationMatrix2D(center, angle, 1.0)
                rotated = cv2.warpAffine(image_variant, M, (w, h))
                
                # Construct a filename indicating the variant and rotation angle.
                rotated_filename = f"{base_name}{variant_suffix}_rot{angle}{ext}"
                rotated_path = os.path.join(student_folder, rotated_filename)
                cv2.imwrite(rotated_path, rotated)

if __name__ == "__main__":
    # Main folder containing sub-folders for each student.
    # Each sub-folder should be named with the student's name and contain 8 images.
    main_folder = "Students_test"
    
    # Process each student's folder.
    for student_name in os.listdir(main_folder):
        student_folder = os.path.join(main_folder, student_name)
        if os.path.isdir(student_folder):
            print(f"Processing folder for student: {student_name}")
            augment_images(student_folder)
