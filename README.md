# Gujarati Handwritten Math Solver

Photograph a handwritten equation written with Gujarati numerals (૦–૯) and the operators + − × ÷, and the app reads it and solves it:

```
૬ × ૪ − ૩ + ૨   →   ૬ × ૪ − ૩ + ૨ = ૨૩
```

Built in a 20-hour lab hackathon (AI Laboratory, Navrachana University, May 2026). The rule was that the character classifier had to be **trained from scratch**: no pretrained weights, no transfer learning. I collected the dataset myself, then trained and compared seven CNNs in raw PyTorch.

## Pipeline

```
image ─▶ preprocess ─▶ segment ─▶ classify ─▶ assemble ─▶ solve
         grayscale,    connected   CNN per     tokens to    safe
         adaptive      components, character   expression   evaluation
         threshold,    left-to-                (Gujarati ↔
         deskew        right sort              ASCII)
```

Each stage is its own module in `backend/pipeline/`. The Flask API (`backend/app.py`, `POST /predict`) runs the chain, and a React front end takes a file upload or a phone-camera snap and lets you switch between all trained models live.

## Results

Character classification on held-out test sets (from `PRESENTATION_GUIDE.md` and `results/comparison_summary.csv`):

| Model | Training data | Test accuracy | Macro F1 |
|---|---|---|---|
| 01 Simple CNN | Raw | 95.54% | 96.27% |
| 02 Regularized CNN | Raw | 95.05% | 95.96% |
| 03 Simple CNN | Augmented | 94.99% | 95.44% |
| 04 Deep CNN | Augmented | 96.33% | 96.80% |
| 05 Residual CNN | Augmented | 96.46% | 96.97% |
| 06 Residual CNN (v2 data) | Raw, hand-drawn | 96.59% | 96.80% |
| **07 Residual CNN (v2 data)** | **Augmented, hand-drawn** | **99.43%** | **99.43%** |

The jump from model 05 to 07 came from fixing the domain gap: retraining on real hand-drawn characters, with colour jitter in place of geometric augmentation, which kept digit shapes intact.

Per-model training curves, confusion matrices and precision-recall curves are in `models/<model>/`.

## Problems solved after training

`post_training_summary.md` logs the debugging, for example:
- phone photos (4K) turned paper texture into noise, fixed by normalizing height to 300 px and widening the adaptive-threshold block;
- notebook ruling lines were read as minus signs, fixed with an aspect-ratio and width filter;
- ruling lines crossing the margin formed a giant "L" box that a cleanup rule treated as a container, deleting every character, fixed with a pixel-density filter that drops hollow frames;
- the ÷ sign's three separate strokes were merged back into one symbol before classification.

## Run it

```bash
# backend (Python 3.11)
pip install -r backend/requirements.txt
cd backend && python app.py          # http://127.0.0.1:5000

# frontend (Node 20+)
cd frontend && npm install && npm run dev
```

Training scripts: `train_pipeline.py` (models 01–05) and `train_pipeline_v2.py` (06–07); evaluation in `eval_v2.py`. The dataset isn't in the repo because of its size.

## Stack

PyTorch 2.5 · OpenCV · Flask · React (Vite)

---

Built by [Amaan Surti](https://www.linkedin.com/in/amaan-surti-14b072206/).
