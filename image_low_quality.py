import os
import cv2

def resize_images(input_folder, output_folder, new_width=1080, new_height=1440):
    # Create the output folder if it doesn't exist
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    
    # Loop through each file in the input folder
    for filename in os.listdir(input_folder):
        # Process only image files (e.g., jpg, jpeg, png)
        if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
            input_path = os.path.join(input_folder, filename)
            img = cv2.imread(input_path)
            if img is None:
                print(f"Could not read image {input_path}")
                continue
            
            # Resize the image using INTER_AREA interpolation, which is ideal for shrinking images.
            resized_img = cv2.resize(img, (new_width, new_height), interpolation=cv2.INTER_AREA)
            
            # Save the resized image to the output folder with the same filename.
            output_path = os.path.join(output_folder, filename)
            cv2.imwrite(output_path, resized_img)
            print(f"Resized {filename} to {new_width}x{new_height}")

if __name__ == '__main__':
    # Specify the folder containing high-resolution images
    input_folder = 'Farukh one photo'  # Update this path to your source folder.
    
    # Specify the folder where resized images will be saved
    output_folder = 'F'  # Update this path to your desired output folder.
    
    # Call the resize function
    resize_images(input_folder, output_folder)
