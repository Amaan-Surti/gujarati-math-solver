# Gujarati Handwritten Mathematical Equation Digitizer & Solver
### AI Laboratory End Sem Exam — Complete Technical Documentation

---

## 1. Project Overview

**Objective:** Build an end-to-end AI system that takes an image of a handwritten mathematical equation written in Gujarati numerals (૦–૯) with operators (+, -, ×, ÷), **digitizes** the equation, and **solves** it.

**Example:**
- Input: Handwritten `૬ × ૪ - ૩ + ૨`
- Output: `૬ × ૪ - ૩ + ૨ = 23`

**Key Constraint:** The character classifier must be wholly trained by us — no pretrained models.

| Component | Technology |
|---|---|
| Language | Python 3.11.9 |
| Deep Learning | PyTorch 2.5.1 (CUDA 12.1) |
| Image Processing | OpenCV (cv2) |
| Backend API | Flask + Flask-CORS |
| Frontend | React 18 (Vite) |
| GPU | NVIDIA RTX 4070 Laptop (8.59 GB VRAM) |

---

## 2. Full Pipeline Architecture

```
INPUT (Camera Photo / Canvas Draw)
        ↓
Stage 1: PREPROCESSING
  • Grayscale → Gaussian Blur → Adaptive Thresholding
  • Morphological line removal (notebook/margin lines)
  • Two-pass: coarse for segmentation + Otsu per character
        ↓
Stage 2: SEGMENTATION
  • cv2.connectedComponentsWithStats()
  • Filter noise (area, aspect ratio, pixel density)
  • Merge ÷ components (horizontal overlap ≥80%)
  • Sort left-to-right → pad to square → resize to 32×32
        ↓
Stage 3: CLASSIFICATION (CNN)
  • Feed each 32×32 grayscale character to model
  • Output: 1 of 14 classes
  • Confidence threshold ≥ 40%
        ↓
Stage 4: EQUATION ASSEMBLY
  • Map predictions → Gujarati + math tokens
  • Gap-aware multi-digit number detection
        ↓
Stage 5: SOLVER
  • AST-based safe evaluation
  • Operator precedence (× ÷ before + -)
  • Sanitizes leading zeros, duplicate operators
        ↓
OUTPUT: Gujarati equation + Math expression + Answer
```

---

## 3. Dataset

### 3.1 Classes (14 total)

| Class | Type | Raw Count |
|---|---|---|
| + | Operator | 1,248 |
| - | Operator | 1,250 |
| ૦ (0) | Numeral | 2,304 |
| ૧ (1) | Numeral | 2,131 |
| ૨ (2) | Numeral | 2,359 |
| ૩ (3) | Numeral | 2,352 |
| ૪ (4) | Numeral | 2,377 |
| ૫ (5) | Numeral | 2,184 |
| ૬ (6) | Numeral | 2,213 |
| ૭ (7) | Numeral | 2,397 |
| ૮ (8) | Numeral | 2,242 |
| ૯ (9) | Numeral | 3,344 |
| × | Operator | 1,250 |
| ÷ | Operator | 1,250 |

**Total raw:** ~28,900 images

### 3.2 Standardization
1. Gaussian blur (3×3) → Adaptive threshold (block=11, C=2)
2. Polarity normalization (white bg, dark strokes)
3. Morphological opening (2×2 kernel)
4. Tight bounding-box crop → pad to square → resize to **32×32**

### 3.3 Augmentation
For classes below 2,000 samples:
- Random rotation ±20°, translation ±10%, scale 0.85–1.15×
- Gaussian noise σ=10, shear ±10°

**After augmentation:** ~31,900 total images

### 3.4 Splits (80/10/10)

| Dataset | Train | Val | Test |
|---|---|---|---|
| Raw | 23,120 | 2,890 | 2,891 |
| Augmented | 25,522 | 3,190 | 3,191 |

### 3.5 Custom Hand-Drawn Dataset (V2)
To close the domain gap between perfectly clean training data and real-world inputs, a custom dataset ("own dataset") was introduced.
- **Images**: High-resolution, cleanly drawn characters on white paper.
- **Standardization**: Padded to square while maintaining aspect ratio, then resized to **64×64**.
- **Augmentation (V2)**: Strictly **no geometric transformations** (rotation, shear) to avoid corrupting digit structure. Only `ColorJitter` (brightness, contrast, saturation, hue) was used to simulate lighting variations.
- **Data Splits**: 80/10/10 (Train/Val/Test).

---

## 4. Model Architectures

All models: **1×32×32 input → 14 classes output**

### Model 1: Simple CNN (Baseline)
```
Conv2d(1→32, 3×3) → ReLU → MaxPool(2)
Conv2d(32→64, 3×3) → ReLU → MaxPool(2)
Flatten → Linear(4096→512) → ReLU → Linear(512→14)
```
Trained on raw data, 30 epochs.

### Model 2: Regularized CNN
```
Conv2d(1→32) → BatchNorm → ReLU → MaxPool
Conv2d(32→64) → BatchNorm → ReLU → MaxPool
Dropout(0.4) → Linear(4096→512) → ReLU → Linear(512→14)
```
Added BatchNorm + Dropout. Trained on raw data, 40 epochs.

### Model 3: Simple CNN (Augmented)
Same as Model 1, trained on augmented data, 40 epochs. Purpose: isolate augmentation effect.

### Model 4: Deep CNN
```
Block1: Conv(1→32) → BN → ReLU → MaxPool
Block2: Conv(32→64) → BN → ReLU → MaxPool → Dropout(0.3)
Block3: Conv(64→128) → BN → ReLU → MaxPool
Block4: Conv(128→256) → BN → ReLU → MaxPool → Dropout(0.3)
FC: 1024 → 512 → 14
```
4 conv blocks, progressive filter doubling. Augmented data, 50 epochs.

### Model 5: Residual CNN ★ Champion
```
Stem: Conv(1→64) → BN → ReLU
ResBlock(64→64):   Conv→BN→ReLU→Conv→BN + skip → ReLU
ResBlock(64→128):  stride=2, with downsample skip
ResBlock(128→256): stride=2, with downsample skip
AdaptiveAvgPool(1×1) → Linear(256→14)
```
Skip connections solve vanishing gradients. Augmented data, 60 epochs + LR scheduler.

### Model 6 & 7: V2 Residual CNN (Raw & Augmented)
```
Stem: Conv(3→64) → BN → ReLU
ResBlock(64→64)
ResBlock(64→128)
ResBlock(128→256)
AdaptiveAvgPool(1×1) → Linear(256→14)
```
Designed for 3-channel (RGB) 64×64 input. `AdaptiveAvgPool` ensures structural flexibility. Trained on the V2 Custom Hand-Drawn Dataset for max 20 epochs with early stopping (Triggered at epoch 19 to prevent overfitting).

### Training Config
- Optimizer: Adam (lr=0.001)
- Loss: CrossEntropyLoss
- Batch size: 64, Workers: 4
- LR Scheduler: ReduceLROnPlateau (Models 4 & 5)
- Seed: 42

---

## 5. Results

| Model | Dataset | Test Acc | Macro F1 | mAP@50 |
|---|---|---|---|---|
| 01 — Simple CNN | Raw | 95.54% | 96.27% | 98.13% |
| 02 — Regularized CNN | Raw | 95.05% | 95.96% | 97.90% |
| 03 — Simple CNN | Augmented | 94.99% | 95.44% | 97.54% |
| 04 — Deep CNN | Augmented | 96.33% | 96.80% | 98.55% |
| **05 — Residual CNN** | **Augmented** | **96.46%** | **96.97%** | **98.27%** |
| 06 — V2 Residual CNN | Raw (V2) | 96.59% | 96.80% | 98.84% |
| **07 — V2 Residual CNN**| **Augmented (V2)** | **99.43%** | **99.43%** | **99.88%** |

### Key Observations
1. **Residual CNN achieved highest accuracy** (96.46%) on synthetic data.
2. **V2 Models closed the domain gap** by training on actual hand-drawn data, reaching >98% validation accuracy while using early stopping to halt at epoch 19 (preventing overfitting).
3. **Deep CNN close second** (96.33%) — depth matters more than regularization.
4. **ColorJitter over Geometric Augmentation** preserved digit structure in V2 models.

---

## 6. Backend (Flask API)

```
backend/
├── app.py                    # POST /predict endpoint
└── pipeline/
    ├── preprocess.py         # Two-pass binarization
    ├── segment.py            # Connected components + filters
    ├── classify.py           # 5 model architectures + inference
    ├── assemble.py           # Gap-aware equation assembly
    └── solve.py              # AST-based safe solver
```

### Preprocessing (V2 Simplified)
- **Pass 1 (Coarse):** Mild Gaussian blur → Adaptive thresholding (block=41, C=10) → single Morphological opening.
- **Line Removal Removed:** Aggressive morphological line removal was removed as it degraded handwritten operators on clean white paper.
- **Pass 2 (Fine):** For each character crop, Otsu threshold on original grayscale → matches training format.

### Segmentation Filters
- Area < 30px → noise speck, removed
- Blob > 60% of image → background, removed
- Aspect ratio > 6:1 AND > 50% image span → notebook line, removed
- Pixel density < 10% → hollow frame/L-shape, removed
- Horizontal overlap ≥ 80% → merge (handles ÷)

### Assembly
- Computes median character width
- Gap < 100% (1.0 ratio) median → same multi-digit number (supports spaced-out handwriting)
- Gap ≥ 100% → separate tokens

### Solver
- `ast.parse()` with node whitelist (BinOp, UnaryOp, Constant only)
- Strips leading zeros, collapses `--` → `+`, `+-` → `-`

---

## 7. Frontend (React + Vite)

### Two Input Modes
1. **Draw Mode:** HTML5 Canvas with mouse + touch, brush size slider, undo, clear
2. **Upload Mode:** File picker with camera capture for mobile

### UI Features
- Model selector dropdown (switch between all 5 models)
- Annotated image display (bounding boxes from backend)
- Per-character confidence chips
- Three-tier results: Gujarati → Math → Answer
- Glassmorphism dark theme, responsive layout

---

## 8. Challenges & Solutions

| Challenge | Solution |
|---|---|
| Non-ASCII paths (`÷` folder) | `numpy.fromfile()` + `cv2.imdecode()` |
| Notebook lines → false minus signs | Morphological line removal (kernel ≥30% width) |
| L-shaped borders swallowing characters | Pixel density filter (extent < 0.10) |
| ÷ splitting into 3 components | Horizontal overlap merge (≥80%) |
| Multi-digit number fracturing | Gap-aware assembly using median width ratio |
| Paper texture noise on phone photos | Two-pass preprocessing (coarse + Otsu per char) |
| Model architecture mismatch on swap | Exact architectures from train_pipeline.py |
| Invalid math expressions (08, --) | Regex sanitization + operator collapsing |

---

## 9. Viva Questions & Answers

### Architecture & Model Design

**Q: Why CNN over RNN or Transformer?**
A: Each character is an isolated 2D image — no temporal sequence needed. CNNs are purpose-built for spatial pattern recognition. RNNs process sequences (text), Transformers need massive datasets. A lightweight CNN achieves 96%+ with just 31K images.

**Q: Why not use pretrained ResNet-50?**
A: (1) Exam requires wholly trained model. (2) ResNet-50 expects 224×224 RGB ImageNet images — our input is 32×32 grayscale, a different domain. (3) Our ResidualCNN has ~1.2M params vs ResNet's 25M — much faster.

**Q: What are skip connections?**
A: They add the block's input directly to its output: `out = F(x) + x`. Gradients flow directly through the skip during backpropagation, solving vanishing gradients and enabling deeper networks.

**Q: Why 32×32?**
A: Characters are simple shapes — 32×32 captures stroke patterns sufficiently. MNIST uses 28×28 similarly. Larger sizes would increase training time 4-16× with minimal accuracy gain.

**Q: Why Adam over SGD?**
A: Adam combines momentum with adaptive per-parameter learning rates. Converges faster, requires less tuning. Standard for small-medium datasets.

**Q: What does BatchNormalization do?**
A: Normalizes activations to zero mean / unit variance per mini-batch, then applies learnable scale+shift. Stabilizes training, allows higher learning rates, acts as mild regularizer.

**Q: What is Dropout?**
A: Randomly zeros p% of neurons each forward pass. Prevents co-adaptation — forces redundant, robust features. At inference, all neurons active but scaled by (1-p). Equivalent to ensemble averaging.

**Q: Why was the V2 Custom Dataset needed?**
A: The original dataset suffered from a domain gap; real-world camera inputs didn't match the synthetic digits. The custom hand-drawn dataset trained the V2 models on realistic spatial relationships and stroke widths.

**Q: Why use ColorJitter instead of Rotation/Shear for V2 augmentation?**
A: Digits are highly geometrically sensitive. Rotating a '4' might make it look like a '×', or stretching a '1' might warp it. ColorJitter changes lighting/hues without corrupting the character's structural integrity.

**Q: How does Early Stopping work in your V2 models?**
A: It monitors training accuracy (`>0.98`) and validation accuracy. If validation accuracy drops below the best recorded accuracy for 5 consecutive epochs (`patience=5`), training halts. In Model 07, it successfully triggered at epoch 19 to prevent catastrophic overfitting.

### Preprocessing

**Q: Why did you remove aggressive line removal in V2?**
A: Real-world inputs on clean white paper don't have notebook lines. The horizontal/vertical line removal morphology was mistakenly eroding mathematical operators like `-` and `+`.

**Q: Why adaptive thresholding over Otsu?**
A: Otsu computes ONE global threshold — fails with uneven lighting. Adaptive computes LOCAL threshold per neighbourhood. We use both: adaptive for full image, Otsu for individual character crops.

**Q: How does connected components work?**
A: Treats binary image as a graph. Adjacent dark pixels are connected. BFS/DFS finds all groups. Each group = candidate character. Returns bounding boxes, areas, centroids.

**Q: How do you handle ÷ splitting?**
A: ÷ has 3 disconnected strokes. We detect vertically stacked components by checking horizontal overlap — if smaller box overlaps larger by ≥80%, they're merged.

**Q: What is your two-pass approach?**
A: Pass 1: aggressive thresholding (block=41) for clean segmentation. Pass 2: for each character crop, Otsu on original grayscale — matches training data format exactly.

### Data & Training

**Q: Why augmentation?**
A: Operator classes had only ~1,250 samples vs numerals at 2,000-3,300. Augmentation prevents overfitting and improves generalization through rotation, noise, shear transforms.

**Q: Why didn't augmentation help the Simple CNN?**
A: Simple CNN lacks capacity (only 2 conv layers) to learn from additional variation. Deeper architectures (4-5) have enough capacity to benefit.

### Deployment

**Q: Why Flask over Django/FastAPI?**
A: One file, one route. Django is overkill (ORM, admin). FastAPI adds async complexity we don't need. Flask's simplicity lets us focus on ML.

**Q: How is the solver secured?**
A: `ast.parse()` creates an AST, then we whitelist-validate every node — only arithmetic operations allowed. Prevents code injection that raw `eval()` would permit.

**Q: What are the system's limitations?**
A: (1) Single-line equations only. (2) No brackets/exponents. (3) Touching characters cause segmentation failure. (4) Canvas input is more reliable than camera photos.

**Q: What would you improve with more time?**
A: (1) Purpose-built dataset from phone photos. (2) Bracket/exponent support. (3) YOLO-based detector instead of connected components. (4) Cloud deployment.

---

## 10. How to Run

```bash
# Backend
cd backend && pip install flask flask-cors opencv-python numpy torch && python app.py

# Frontend
cd frontend && npm install && npm run dev

# Training
python train_pipeline.py
```
