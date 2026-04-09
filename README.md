# handwrittten-digit
import cv2
import numpy as np

def preprocess_image(image_path):
    # 1. Load the image
    img = cv2.imread(image_path)
    if img is None:
        return "Check your file path!"

    # 2. Resize: Models require uniform input shapes (e.g., 224x224)
    # This ensures every "feature" is in the same relative space
    img_resized = cv2.resize(img, (224, 224))

    # 3. Grayscale: Reduces complexity (3 channels to 1) 
    # Use this if color isn't vital (e.g., character recognition)
    img_gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)

    # 4. Normalization: Scales pixel values from [0, 255] to [0, 1]
    # This helps neural networks converge faster
    img_normalized = img_gray / 255.0

    return img_normalized

# Example usage
# processed_img = preprocess_image('my_cat.jpg')
