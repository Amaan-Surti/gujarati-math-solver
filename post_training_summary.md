# Post-Training Integration & Debugging Summary

This document serves as a comprehensive log of all architectural decisions, pipeline integrations, and specific bug fixes applied to the Gujarati Math Digitizer *after* the neural network training phase was completed.

## 1. Initial Full-Stack Integration
- **Flask Backend:** Created a modular API pipeline (`preprocess.py`, `segment.py`, `classify.py`, `assemble.py`, `solve.py`) to chain the image processing and inference.
- **React Frontend:** Developed a responsive, glassmorphism-styled UI without external CSS frameworks to allow users to upload handwritten equations via file picker or mobile camera.
- **Dynamic Model Selection:** Upgraded the UI and API to allow on-the-fly switching between all 5 trained models (`SimpleCNN`, `RegularizedCNN`, `DeepCNN`, `ResidualCNN`) to compare performance in real-time.

---

## 2. Issues Faced and Solutions Implemented

### Issue A: High-Resolution Processing & Noise Sensitivity
- **The Problem:** The adaptive thresholding algorithm was configured with a tiny block size (`11`) suited for 32x32 pixel images. When users uploaded 4K photos from their phones, shadows and paper texture were turned into massive amounts of black noise specks.
- **The Fix:** In `preprocess.py`, added logic to forcefully resize all incoming images to a standardized height of `300px` before processing. Increased the adaptive threshold block size to `41`, resulting in pristine stroke extraction regardless of the user's camera resolution.

### Issue B: Notebook Lines Detected as Minus Signs
- **The Problem:** Horizontal lines on lined notebook paper were being segmented and classified as the minus operator (`-`).
- **The Fix:** In `segment.py`, added an aspect-ratio heuristic. Any connected component that is extremely wide and thin (`w / h > 6`) **AND** spans more than 50% of the image width is now automatically destroyed. (This preserves actual minus signs, which rarely span half the entire photo).

### Issue C: The Fatal "L-Shape" Swallowing Bug
- **The Problem:** In some images, the horizontal notebook line intersected with the vertical margin line, creating a giant 'L' shape. The segmentation algorithm saw this giant box and triggered a cleanup rule designed to "delete any box inside a larger box." Since the 'L' shape spanned the whole image, it swallowed and deleted *every single valid character*, causing the equation to evaluate to a single hallucinated symbol (like `÷`).
- **The Fix:** 
  1. Completely removed the dangerous "contained box deletion" rule.
  2. Implemented a strict **Pixel Density (Extent) Filter** (`area / (w * h) < 0.10`). Because the 'L' shape is just a hollow frame, its pixel density is incredibly low. The algorithm now instantly destroys hollow frames, margins, and long diagonal artifacts.

### Issue D: The Split `÷` Symbol
- **The Problem:** The `÷` sign consists of three physically disconnected strokes (two dots and a line). `cv2.connectedComponents` naturally split them into three separate bounding boxes, causing the classifier to fail.
- **The Fix:** Built a custom horizontal-overlap merging algorithm. If a smaller bounding box horizontally overlaps a larger bounding box by >80% (like a dot resting perfectly above a line), they are permanently merged into a single character box before classification.

### Issue E: Multi-Digit Number Fracturing
- **The Problem:** The `assemble.py` script was originally looking for a pixel gap of `< 15px` to decide if two digits (like `5` and `0`) were part of the same number (`50`). On high-res images, the gap was often larger than 15px, causing the system to fracture them into invalid syntax (`5 0`).
- **The Fix:** Removed the pixel-gap dependency entirely. The assembly engine now intelligently concatenates any adjacent Gujarati digits into multi-digit numbers unless an operator explicitly separates them.

### Issue F: Silent False Positives
- **The Problem:** When fed a pure noise blob that survived filtering, the CNN was forced to guess a class, often confidently hallucinating a random operator.
- **The Fix:** Implemented a strict `0.40` confidence threshold in `classify.py`. If the neural network is less than 40% confident, the bounding box is silently ignored.

### Issue G: Lack of Transparency (The "Black Box" Problem)
- **The Problem:** When an equation failed, it was impossible to tell if the error occurred during segmentation (missed strokes) or classification (wrong guesses).
- **The Fix:** Upgraded `app.py` to use OpenCV to draw the actual green bounding boxes, predicted labels, and confidence scores directly onto the binarized image. This annotated image is now encoded to base64 and sent back to the React UI to replace the original image preview, giving absolute visual clarity on what the AI sees.

### Issue H: State Dict Size Mismatches on Model Switching
- **The Problem:** When switching models via the UI dropdown, the backend threw a `size mismatch for fc.0.weight` crash. The PyTorch architectures manually written into `classify.py` had incorrect hidden layer dimensions compared to what was originally trained.
- **The Fix:** Extracted the *exact* PyTorch `nn.Module` classes from `train_pipeline.py` and injected them into `classify.py`, ensuring flawless checkpoint loading and instant model-swapping functionality.
