import cv2
import numpy as np

def segment_equation(binarized_img, gray_img=None):
    """
    Segment characters from the coarse-binarized equation image.
    If gray_img is provided, each character crop is re-binarized from
    the grayscale using training-matched parameters (block=11, C=2).
    """
    inverted = cv2.bitwise_not(binarized_img)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(inverted, connectivity=8)
    
    img_h, img_w = binarized_img.shape
    
    boxes = []
    for i in range(1, num_labels):
        x = stats[i, cv2.CC_STAT_LEFT]
        y = stats[i, cv2.CC_STAT_TOP]
        w = stats[i, cv2.CC_STAT_WIDTH]
        h = stats[i, cv2.CC_STAT_HEIGHT]
        area = stats[i, cv2.CC_STAT_AREA]
        
        # Reject very small specks
        if area < 30 or w < 5 or h < 5:
            continue
            
        # Reject massive blobs
        if w > img_w * 0.6 and h > img_h * 0.6:
            continue
            
        # Reject extreme aspect ratios only if they span large portion of image
        if w / h > 6 and w > img_w * 0.5:
            continue
        if h / w > 6 and h > img_h * 0.5:
            continue
            
        # Reject hollow frames (L-shapes, page borders)
        if (area / (w * h)) < 0.10:
            continue
            
        boxes.append({'x': x, 'y': y, 'w': w, 'h': h})
    
    # Merge vertically aligned components (like ÷)
    def merge_boxes(b1, b2):
        nx = min(b1['x'], b2['x'])
        ny = min(b1['y'], b2['y'])
        nw = max(b1['x']+b1['w'], b2['x']+b2['w']) - nx
        nh = max(b1['y']+b1['h'], b2['y']+b2['h']) - ny
        return {'x': nx, 'y': ny, 'w': nw, 'h': nh}

    changed = True
    while changed:
        changed = False
        new_boxes = []
        while len(boxes) > 0:
            b1 = boxes.pop(0)
            merged = False
            for i, b2 in enumerate(boxes):
                overlap_x = max(0, min(b1['x']+b1['w'], b2['x']+b2['w']) - max(b1['x'], b2['x']))
                if overlap_x >= min(b1['w'], b2['w']) * 0.8:
                    b_merged = merge_boxes(b1, b2)
                    boxes.pop(i)
                    boxes.append(b_merged)
                    merged = True
                    changed = True
                    break
            if not merged:
                new_boxes.append(b1)
        boxes = new_boxes

    # Extract character images
    characters = []
    for box in boxes:
        x, y, w, h = box['x'], box['y'], box['w'], box['h']
        
        if gray_img is not None:
            # ----- PASS 2: Re-binarize from grayscale with TRAINING parameters -----
            # This eliminates the domain gap between training and inference.
            gray_crop = gray_img[y:y+h, x:x+w]
            blur_fine = cv2.GaussianBlur(gray_crop, (3, 3), 0)
            # Use Otsu for small crops — it's more robust than adaptive on tiny regions
            _, char_bin = cv2.threshold(blur_fine, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            # Ensure white bg, dark strokes
            if np.mean(char_bin) < 128:
                char_bin = cv2.bitwise_not(char_bin)
            cropped = char_bin
        else:
            cropped = binarized_img[y:y+h, x:x+w]
        
        # Pad to square and resize to 32x32 (same as training standardization)
        max_dim = max(h, w)
        pad_top = (max_dim - h) // 2
        pad_bottom = max_dim - h - pad_top
        pad_left = (max_dim - w) // 2
        pad_right = max_dim - w - pad_left
        squared = cv2.copyMakeBorder(cropped, pad_top, pad_bottom, pad_left, pad_right, cv2.BORDER_CONSTANT, value=255)
        
        interp = cv2.INTER_AREA if max_dim > 32 else cv2.INTER_CUBIC
        final = cv2.resize(squared, (32, 32), interpolation=interp)
        characters.append({
            'x': x, 'y': y, 'w': w, 'h': h, 'img': final
        })
        
    characters.sort(key=lambda c: c['x'])
    return characters
