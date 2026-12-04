import cv2
import numpy as np

def preprocess_image(img_data):
    """
    Two-pass preprocessing:
      - Returns BOTH a coarse binary (for segmentation) and the
        grayscale image (so each character crop can be re-binarized
        with training-matched parameters).
    """
    nparr = np.frombuffer(img_data, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("Invalid image file")
    
    # Resize to standard height
    target_h = 300
    h, w = img.shape
    new_w = int(w * (target_h / h))
    gray = cv2.resize(img, (new_w, target_h), interpolation=cv2.INTER_AREA)
    
    # ----- PASS 1: Coarse binarization for segmentation -----
    # Large block size + high C = ignores paper texture, clean character blobs
    blur_coarse = cv2.GaussianBlur(gray, (5, 5), 0)
    thresh_coarse = cv2.adaptiveThreshold(
        blur_coarse, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY,
        41, 10
    )
    
    if np.mean(thresh_coarse) < 128:
        thresh_coarse = cv2.bitwise_not(thresh_coarse)
    
    inv = cv2.bitwise_not(thresh_coarse)
    
    # Mild morphological opening to remove tiny noise
    kernel = np.ones((2, 2), np.uint8)
    inv = cv2.morphologyEx(inv, cv2.MORPH_OPEN, kernel)
    
    coarse_clean = cv2.bitwise_not(inv)
    
    # Return both: coarse binary for segmentation, grayscale for per-char re-binarization
    return coarse_clean, gray
