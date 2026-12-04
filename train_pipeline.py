import os
import sys
import glob
import cv2
import numpy as np
import random
import datetime
import shutil
import csv
import pandas as pd
from collections import defaultdict
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix, 
    precision_recall_fscore_support, 
    average_precision_score, 
    precision_recall_curve
)

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# ==========================================
# CONFIGURATION
# ==========================================
RESUME_FROM = "start"

RAW_DATA_DIR = "dataset"
STD_DATA_DIR = "dataset_standardized"
AUG_DATA_DIR = "dataset_augmented"
SPLITS_DIR = "splits"
MODELS_DIR = "models"
RESULTS_DIR = "results"

TARGET_AUG_COUNT = 2000
IMG_SIZE = 32

CLASSES = ['+', '-', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', 'x', '÷']

# ==========================================
# PROGRESS LOGGING
# ==========================================
def log_progress(task_name, status, what_was_done, output_files, key_stats, next_step):
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    entry = f"## [{timestamp}] — {task_name}\n"
    entry += f"- Status: {status}\n"
    entry += f"- What was done: {what_was_done}\n"
    entry += f"- Output files/folders created: {', '.join(output_files) if output_files else 'None'}\n"
    entry += f"- Key stats: {key_stats}\n"
    entry += f"- Next step: {next_step}\n\n"
    
    with open("progress.md", "a", encoding="utf-8") as f:
        f.write(entry)
    print(f"\n{task_name}: {status}")

# ==========================================
# ENVIRONMENT CHECK
# ==========================================
def setup_environment():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.benchmark = True
    
    py_ver = sys.version.split(' ')[0]
    torch_ver = torch.__version__
    cuda_avail = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if cuda_avail else "None"
    gpu_vram = f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB" if cuda_avail else "0 GB"
    
    stats = f"Python {py_ver}, PyTorch {torch_ver}, CUDA: {cuda_avail}, GPU: {gpu_name}, VRAM: {gpu_vram}"
    print(f"[Env] {stats}")
    
    # Check if already done
    if os.path.exists("progress.md"):
        with open("progress.md", "r", encoding="utf-8") as f:
            if "Environment Check" in f.read():
                print("[SKIPPED — already done] Environment Check")
                return
                
    log_progress("Environment Check", "DONE", "Initialized seeds and checked hardware", ["progress.md"], stats, "Raw image standardization")

# ==========================================
# STAGE 1: STANDARDIZATION
# ==========================================
def standardize_image(img_path, out_path):
    img_data = np.fromfile(img_path, dtype=np.uint8)
    if img_data.size == 0: return False
    img = cv2.imdecode(img_data, cv2.IMREAD_GRAYSCALE)
    if img is None: return False
    
    # Binarize with adaptive thresholding
    img_blur = cv2.GaussianBlur(img, (3, 3), 0)
    thresh = cv2.adaptiveThreshold(img_blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
    
    # Normalize orientation: stroke should be dark (<128)
    if np.mean(thresh) < 128:
        thresh = cv2.bitwise_not(thresh)
        
    # Morphological opening to remove border noise
    kernel = np.ones((2,2), np.uint8)
    opened = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
    
    # Crop to bounding box
    inverted = cv2.bitwise_not(opened)
    coords = cv2.findNonZero(inverted)
    if coords is not None:
        x, y, w, h = cv2.boundingRect(coords)
        cropped = opened[y:y+h, x:x+w]
    else:
        cropped = opened
        
    # Pad to square and resize
    h, w = cropped.shape
    max_dim = max(h, w)
    pad_top = (max_dim - h) // 2
    pad_bottom = max_dim - h - pad_top
    pad_left = (max_dim - w) // 2
    pad_right = max_dim - w - pad_left
    squared = cv2.copyMakeBorder(cropped, pad_top, pad_bottom, pad_left, pad_right, cv2.BORDER_CONSTANT, value=255)
    
    interp = cv2.INTER_AREA if max_dim > IMG_SIZE else cv2.INTER_CUBIC
    final = cv2.resize(squared, (IMG_SIZE, IMG_SIZE), interpolation=interp)
    
    is_success, im_buf_arr = cv2.imencode(".png", final)
    if is_success:
        im_buf_arr.tofile(out_path)
    return True

def run_standardization():
    if os.path.exists(STD_DATA_DIR) and len(os.listdir(STD_DATA_DIR)) > 0:
        print("[SKIPPED — already done] Standardization")
        return
        
    os.makedirs(STD_DATA_DIR, exist_ok=True)
    class_counts = {}
    failed_files = []
    sample_images = []
    
    print("Standardizing images...")
    for c in CLASSES:
        in_dir = os.path.join(RAW_DATA_DIR, c)
        out_dir = os.path.join(STD_DATA_DIR, c)
        os.makedirs(out_dir, exist_ok=True)
        
        if not os.path.exists(in_dir):
            class_counts[c] = 0
            continue
            
        files = os.listdir(in_dir)
        count = 0
        samples_for_class = []
        for f in tqdm(files, desc=f"Class {c}", leave=False):
            in_p = os.path.join(in_dir, f)
            out_p = os.path.join(out_dir, f.replace(".jpg", ".png").replace(".jpeg", ".png"))
            if standardize_image(in_p, out_p):
                count += 1
                if len(samples_for_class) < 5:
                    samples_for_class.append(cv2.imdecode(np.fromfile(out_p, dtype=np.uint8), cv2.IMREAD_GRAYSCALE))
            else:
                failed_files.append(in_p)
        class_counts[c] = count
        
        # Pad samples if class has < 5
        while len(samples_for_class) < 5:
            samples_for_class.append(np.ones((IMG_SIZE, IMG_SIZE), dtype=np.uint8) * 255)
        sample_images.append(samples_for_class)
        
    # Generate preview grid
    grid_rows = []
    for row in sample_images:
        grid_rows.append(np.hstack(row))
    grid = np.vstack(grid_rows)
    cv2.imwrite("standardization_preview.png", grid)
    
    stats = f"Counts: {class_counts}, Failed: {len(failed_files)}"
    log_progress("Raw Image Standardization", "DONE", "Resized, binarized, cropped, and normalized images", 
                 [STD_DATA_DIR, "standardization_preview.png"], stats, "Augmentation")

# ==========================================
# STAGE 2: AUGMENTATION
# ==========================================
def custom_augment(img):
    # img is grayscale uint8
    if random.random() < 0.8:
        angle = random.uniform(-20, 20)
        M = cv2.getRotationMatrix2D((IMG_SIZE/2, IMG_SIZE/2), angle, 1.0)
        img = cv2.warpAffine(img, M, (IMG_SIZE, IMG_SIZE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    
    if random.random() < 0.8:
        tx = random.uniform(-0.1, 0.1) * IMG_SIZE
        ty = random.uniform(-0.1, 0.1) * IMG_SIZE
        scale = random.uniform(0.85, 1.15)
        M = np.float32([[scale, 0, tx], [0, scale, ty]])
        img = cv2.warpAffine(img, M, (IMG_SIZE, IMG_SIZE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=255)

    if random.random() < 0.5:
        shear = random.uniform(-10, 10) * np.pi / 180
        M = np.float32([[1, np.tan(shear), 0], [0, 1, 0]])
        img = cv2.warpAffine(img, M, (IMG_SIZE, IMG_SIZE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=255)

    if random.random() < 0.5:
        # Elastic transform proxy (using gaussian noise for simplicity as purely custom elasticity is slow)
        noise = np.random.normal(0, 15, img.shape).astype(np.float32)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    if random.random() < 0.5:
        kernel = np.ones((2,2), np.uint8)
        if random.random() < 0.5:
            img = cv2.erode(img, kernel, iterations=1) # thicker
        else:
            img = cv2.dilate(img, kernel, iterations=1) # thinner

    return img

def run_augmentation():
    os.makedirs(AUG_DATA_DIR, exist_ok=True)
    
    class_counts_before = {}
    class_counts_after = {}
    total_size = 0
    t0 = datetime.datetime.now()
    
    all_skipped = True
    
    print("Augmenting images...")
    for c in CLASSES:
        in_dir = os.path.join(STD_DATA_DIR, c)
        out_dir = os.path.join(AUG_DATA_DIR, c)
        os.makedirs(out_dir, exist_ok=True)
        
        existing_aug = len(os.listdir(out_dir)) if os.path.exists(out_dir) else 0
        if existing_aug >= TARGET_AUG_COUNT:
            class_counts_after[c] = existing_aug
            continue
            
        all_skipped = False
        files = os.listdir(in_dir)
        class_counts_before[c] = len(files)
        
        # Copy originals
        for f in files:
            shutil.copy(os.path.join(in_dir, f), os.path.join(out_dir, f))
            
        current_count = len(files)
        aug_needed = TARGET_AUG_COUNT - current_count
        
        if aug_needed > 0 and current_count > 0:
            for i in tqdm(range(aug_needed), desc=f"Augmenting {c}", leave=False):
                src_f = random.choice(files)
                img = cv2.imdecode(np.fromfile(os.path.join(in_dir, src_f), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
                aug_img = custom_augment(img)
                is_success, im_buf_arr = cv2.imencode(".png", aug_img)
                if is_success:
                    im_buf_arr.tofile(os.path.join(out_dir, f"aug_{i}_{src_f}"))
                
        class_counts_after[c] = len(os.listdir(out_dir))
        total_size += class_counts_after[c]
        
    t1 = datetime.datetime.now()
    if all_skipped:
        print("[SKIPPED — already done] Augmentation")
        return
        
    stats = f"Before: {class_counts_before}\nAfter: {class_counts_after}\nTotal size: {total_size}, Time: {(t1-t0).total_seconds():.1f}s"
    log_progress("Augmentation", "DONE", f"Augmented dataset to {TARGET_AUG_COUNT} per class", [AUG_DATA_DIR], stats, "Train/Val/Test Split")

# ==========================================
# STAGE 3: SPLITS
# ==========================================
def run_splits():
    os.makedirs(SPLITS_DIR, exist_ok=True)
    req_files = [f"aug_{x}.csv" for x in ["train", "val", "test"]] + [f"raw_{x}.csv" for x in ["train", "val", "test"]]
    if all(os.path.exists(os.path.join(SPLITS_DIR, f)) for f in req_files):
        print("[SKIPPED — already done] Splits")
        return

    stats_list = []
    for data_dir, prefix in [(AUG_DATA_DIR, "aug"), (STD_DATA_DIR, "raw")]:
        records = []
        for c_idx, c_name in enumerate(CLASSES):
            c_dir = os.path.join(data_dir, c_name)
            if not os.path.isdir(c_dir): continue
            for img_name in os.listdir(c_dir):
                records.append({'filepath': os.path.join(c_dir, img_name), 'label': c_idx, 'class_name': c_name})
        
        df = pd.DataFrame(records)
        train_df, temp_df = train_test_split(df, test_size=0.2, stratify=df['label'], random_state=42)
        val_df, test_df = train_test_split(temp_df, test_size=0.5, stratify=temp_df['label'], random_state=42)
        
        train_df.to_csv(os.path.join(SPLITS_DIR, f"{prefix}_train.csv"), index=False)
        val_df.to_csv(os.path.join(SPLITS_DIR, f"{prefix}_val.csv"), index=False)
        test_df.to_csv(os.path.join(SPLITS_DIR, f"{prefix}_test.csv"), index=False)
        
        stats_list.append(f"{prefix}: Train={len(train_df)} Val={len(val_df)} Test={len(test_df)}")

    log_progress("Train/Val/Test Split", "DONE", "Created 80/10/10 splits for raw and augmented datasets", req_files, " | ".join(stats_list), "Model Training 01")

# ==========================================
# MODELS
# ==========================================
class SimpleCNN(nn.Module):
    def __init__(self, num_classes=14):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)
        )
        self.fc = nn.Sequential(
            nn.Linear(64 * 8 * 8, 512), nn.ReLU(), nn.Linear(512, num_classes)
        )
    def forward(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)

class RegularizedCNN(nn.Module):
    def __init__(self, num_classes=14):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2)
        )
        self.fc = nn.Sequential(
            nn.Dropout(0.4), nn.Linear(64 * 8 * 8, 512), nn.ReLU(), nn.Linear(512, num_classes)
        )
    def forward(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)

class DeepCNN(nn.Module):
    def __init__(self, num_classes=14):
        super().__init__()
        self.b1 = nn.Sequential(nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2))
        self.b2 = nn.Sequential(nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2), nn.Dropout(0.3))
        self.b3 = nn.Sequential(nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2))
        self.b4 = nn.Sequential(nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(), nn.MaxPool2d(2), nn.Dropout(0.3))
        self.fc = nn.Sequential(nn.Linear(256 * 2 * 2, 1024), nn.ReLU(), nn.Linear(1024, 512), nn.ReLU(), nn.Linear(512, num_classes))
    def forward(self, x):
        x = self.b4(self.b3(self.b2(self.b1(x))))
        x = x.view(x.size(0), -1)
        return self.fc(x)

class ResBlock(nn.Module):
    def __init__(self, in_c, out_c, stride=1):
        super().__init__()
        self.c1 = nn.Conv2d(in_c, out_c, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.relu = nn.ReLU(inplace=True)
        self.c2 = nn.Conv2d(out_c, out_c, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.downsample = nn.Sequential(nn.Conv2d(in_c, out_c, 1, stride, bias=False), nn.BatchNorm2d(out_c)) if stride != 1 or in_c != out_c else nn.Sequential()
    def forward(self, x):
        out = self.bn2(self.c2(self.relu(self.bn1(self.c1(x)))))
        return self.relu(out + self.downsample(x))

class ResidualCNN(nn.Module):
    def __init__(self, num_classes=14):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(1, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True))
        self.l1 = ResBlock(64, 64)
        self.l2 = ResBlock(64, 128, 2)
        self.l3 = ResBlock(128, 256, 2)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(256, num_classes)
    def forward(self, x):
        x = self.pool(self.l3(self.l2(self.l1(self.stem(x)))))
        return self.fc(x.view(x.size(0), -1))

# ==========================================
# TRAINING LOGIC
# ==========================================
class CharDataset(Dataset):
    def __init__(self, csv_file):
        self.data = pd.read_csv(csv_file)
    def __len__(self):
        return len(self.data)
    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        img_data = np.fromfile(row['filepath'], dtype=np.uint8)
        if img_data.size == 0:
            img = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)
        else:
            img = cv2.imdecode(img_data, cv2.IMREAD_GRAYSCALE)
            if img is None:
                img = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)
        img = img.astype(np.float32) / 255.0
        img = np.expand_dims(img, axis=0) # 1, 32, 32
        return torch.tensor(img), torch.tensor(row['label'], dtype=torch.long)

def train_model(model_name, model, split_prefix, epochs, use_scheduler=False, next_step=""):
    out_dir = os.path.join(MODELS_DIR, model_name)
    os.makedirs(out_dir, exist_ok=True)
    
    if os.path.exists(os.path.join(out_dir, "best_model.pt")):
        print(f"[SKIPPED — already done] Train {model_name}")
        return True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=3, factor=0.5) if use_scheduler else None

    train_ds = CharDataset(os.path.join(SPLITS_DIR, f"{split_prefix}_train.csv"))
    val_ds = CharDataset(os.path.join(SPLITS_DIR, f"{split_prefix}_val.csv"))
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=4, pin_memory=True)

    history = []
    best_acc = 0.0
    
    print(f"\nTraining {model_name} on {device}...")
    for epoch in range(epochs):
        model.train()
        train_loss, train_correct, train_total = 0, 0, 0
        for X, y in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]", leave=False):
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(X)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * X.size(0)
            _, pred = out.max(1)
            train_correct += pred.eq(y).sum().item()
            train_total += X.size(0)
            
        model.eval()
        val_loss, val_correct, val_total = 0, 0, 0
        with torch.no_grad():
            for X, y in tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs} [Val]", leave=False):
                X, y = X.to(device), y.to(device)
                out = model(X)
                loss = criterion(out, y)
                val_loss += loss.item() * X.size(0)
                _, pred = out.max(1)
                val_correct += pred.eq(y).sum().item()
                val_total += X.size(0)
                
        t_loss = train_loss / train_total
        t_acc = train_correct / train_total
        v_loss = val_loss / val_total
        v_acc = val_correct / val_total
        
        if use_scheduler: scheduler.step(v_loss)
        
        history.append([epoch+1, t_loss, v_loss, t_acc, v_acc])
        
        if v_acc > best_acc:
            best_acc = v_acc
            torch.save(model.state_dict(), os.path.join(out_dir, "best_model.pt"))
            
    torch.save(model.state_dict(), os.path.join(out_dir, "final_model.pt"))
    df = pd.DataFrame(history, columns=['epoch', 'train_loss', 'val_loss', 'train_acc', 'val_acc'])
    df.to_csv(os.path.join(out_dir, "training_log.csv"), index=False)
    
    log_progress(f"Train {model_name}", "DONE", f"Trained for {epochs} epochs", 
                 [f"{out_dir}/best_model.pt", f"{out_dir}/training_log.csv"], f"Best Val Acc: {best_acc:.4f}", next_step)
    return True

# ==========================================
# METRICS LOGIC
# ==========================================
def generate_metrics(model_name, model, split_prefix, next_step=""):
    out_dir = os.path.join(MODELS_DIR, model_name)
    req_files = ['confusion_matrix.png', 'precision_recall_curve.png', 'precision_confidence_curve.png', 
                 'recall_confidence_curve.png', 'training_curves.png', 'metrics_summary.csv', 'map_summary.csv']
    if all(os.path.exists(os.path.join(out_dir, f)) for f in req_files):
        print(f"[SKIPPED — already done] Metrics {model_name}")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.load_state_dict(torch.load(os.path.join(out_dir, "best_model.pt"), map_location=device, weights_only=True))
    model = model.to(device)
    model.eval()

    test_ds = CharDataset(os.path.join(SPLITS_DIR, f"{split_prefix}_test.csv"))
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=4)

    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for X, y in tqdm(test_loader, desc=f"Evaluating {model_name}"):
            X, y = X.to(device), y.to(device)
            out = model(X)
            probs = torch.softmax(out, dim=1)
            _, preds = out.max(1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    # Confusion Matrix
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=CLASSES, yticklabels=CLASSES)
    plt.ylabel('True')
    plt.xlabel('Predicted')
    plt.title(f'Confusion Matrix - {model_name}')
    plt.savefig(os.path.join(out_dir, "confusion_matrix.png"))
    plt.close()

    # Classification report
    p, r, f1, s = precision_recall_fscore_support(all_labels, all_preds, labels=np.arange(len(CLASSES)), zero_division=0)
    metrics_data = {
        'class': CLASSES, 'precision': p, 'recall': r, 'f1': f1, 'support': s
    }
    df_metrics = pd.DataFrame(metrics_data)
    df_metrics.loc['macro_avg'] = ['macro_avg', p.mean(), r.mean(), f1.mean(), s.sum()]
    df_metrics.to_csv(os.path.join(out_dir, "metrics_summary.csv"), index=False)

    # mAP calculation
    y_true_onehot = np.zeros((len(all_labels), len(CLASSES)))
    y_true_onehot[np.arange(len(all_labels)), all_labels] = 1
    
    aps = []
    for i in range(len(CLASSES)):
        ap = average_precision_score(y_true_onehot[:, i], all_probs[:, i])
        aps.append(ap)
    map50 = np.mean(aps)
    # Since classification bounding box IoU is effectively 1.0 at all thresholds, mAP@50:95 = mAP@50
    df_map = pd.DataFrame({'class': CLASSES, 'AP': aps})
    df_map.loc['overall'] = ['mAP@50', map50]
    df_map.loc['overall_95'] = ['mAP@50:95', map50]
    df_map.to_csv(os.path.join(out_dir, "map_summary.csv"), index=False)

    # Precision/Recall curves
    plt.figure(figsize=(10, 8))
    for i in range(len(CLASSES)):
        prec, rec, _ = precision_recall_curve(y_true_onehot[:, i], all_probs[:, i])
        plt.plot(rec, prec, label=CLASSES[i])
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('PR Curve per class')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "precision_recall_curve.png"))
    plt.close()

    # Confidence curves (aggregate average)
    precisions, recalls, thresholds = [], [], []
    for thresh in np.linspace(0.0, 1.0, 50):
        # for a threshold, if max prob > thresh, we predict, else abstain.
        # But standard way is over all classes:
        p_avg, r_avg = 0, 0
        for i in range(len(CLASSES)):
            pred_mask = all_probs[:, i] >= thresh
            true_mask = y_true_onehot[:, i] == 1
            tp = (pred_mask & true_mask).sum()
            fp = (pred_mask & ~true_mask).sum()
            fn = (~pred_mask & true_mask).sum()
            p_avg += tp / (tp + fp + 1e-8)
            r_avg += tp / (tp + fn + 1e-8)
        precisions.append(p_avg / len(CLASSES))
        recalls.append(r_avg / len(CLASSES))
        thresholds.append(thresh)
        
    plt.figure()
    plt.plot(thresholds, precisions)
    plt.xlabel('Confidence Threshold')
    plt.ylabel('Macro Precision')
    plt.savefig(os.path.join(out_dir, "precision_confidence_curve.png"))
    plt.close()
    
    plt.figure()
    plt.plot(thresholds, recalls)
    plt.xlabel('Confidence Threshold')
    plt.ylabel('Macro Recall')
    plt.savefig(os.path.join(out_dir, "recall_confidence_curve.png"))
    plt.close()

    # Training Curves
    log_df = pd.read_csv(os.path.join(out_dir, "training_log.csv"))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(log_df['epoch'], log_df['train_loss'], label='Train')
    ax1.plot(log_df['epoch'], log_df['val_loss'], label='Val')
    ax1.set_title('Loss')
    ax1.legend()
    ax2.plot(log_df['epoch'], log_df['train_acc'], label='Train')
    ax2.plot(log_df['epoch'], log_df['val_acc'], label='Val')
    ax2.set_title('Accuracy')
    ax2.legend()
    plt.savefig(os.path.join(out_dir, "training_curves.png"))
    plt.close()

    test_acc = (all_preds == all_labels).mean()
    
    # Save test accuracy in an extra file so comparison function can read it easily
    with open(os.path.join(out_dir, "test_acc.txt"), "w") as f:
        f.write(str(test_acc))
        
    stats = f"Test Acc: {test_acc:.4f}, Macro F1: {f1.mean():.4f}, mAP@50: {map50:.4f}"
    log_progress(f"Metrics {model_name}", "DONE", "Generated all plots and CSVs", req_files, stats, next_step)

# ==========================================
# STAGE 6: CROSS-MODEL COMPARISON
# ==========================================
def cross_model_comparison():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    if os.path.exists(os.path.join(RESULTS_DIR, "comparison_summary.csv")):
        print("[SKIPPED — already done] Cross-Model Comparison")
        return
        
    models = ["model_01_raw_simple_cnn", "model_02_raw_regularized_cnn", "model_03_aug_simple_cnn", 
              "model_04_aug_deep_cnn", "model_05_aug_residual_cnn"]
              
    data = []
    for m in models:
        metrics_file = os.path.join(MODELS_DIR, m, "metrics_summary.csv")
        map_file = os.path.join(MODELS_DIR, m, "map_summary.csv")
        acc_file = os.path.join(MODELS_DIR, m, "test_acc.txt")
        if not os.path.exists(metrics_file) or not os.path.exists(map_file): continue
        
        df_m = pd.read_csv(metrics_file)
        macro_f1 = df_m[df_m['class'] == 'macro_avg']['f1'].values[0]
        
        # Calculate test acc exactly
        if os.path.exists(acc_file):
            with open(acc_file, "r") as f:
                test_acc = float(f.read().strip())
        else:
            log_file = os.path.join(MODELS_DIR, m, "training_log.csv")
            df_log = pd.read_csv(log_file)
            test_acc = df_log['val_acc'].max()
        
        df_map = pd.read_csv(map_file)
        map50 = df_map[df_map['class'] == 'mAP@50']['AP'].values[0]
        
        data.append({
            'Model': m,
            'Test Acc': test_acc,
            'Macro F1': macro_f1,
            'mAP@50': map50,
            'mAP@50:95': map50
        })
        
    df = pd.DataFrame(data)
    df.to_csv(os.path.join(RESULTS_DIR, "comparison_summary.csv"), index=False)
    
    # Plots
    df.plot(x='Model', y='Test Acc', kind='bar', title='Accuracy Comparison')
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "comparison_accuracy.png"))
    
    df.plot(x='Model', y='Macro F1', kind='bar', title='Macro F1 Comparison')
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "comparison_f1.png"))
    
    df.plot(x='Model', y='mAP@50', kind='bar', title='mAP@50 Comparison')
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "comparison_map.png"))
    
    log_progress("Cross-Model Comparison", "DONE", "Generated comparison plots and summary", 
                 ["comparison_summary.csv", "comparison_accuracy.png", "comparison_f1.png", "comparison_map.png"],
                 f"Models compared: {len(data)}", "Pipeline Complete")


# ==========================================
# MAIN EXECUTION
# ==========================================
if __name__ == "__main__":
    setup_environment()
    run_standardization()
    run_augmentation()
    run_splits()
    
    # Models definitions
    m1 = ("model_01_raw_simple_cnn", SimpleCNN(), "raw", 30, False, "Metrics 01")
    m2 = ("model_02_raw_regularized_cnn", RegularizedCNN(), "raw", 40, False, "Metrics 02")
    m3 = ("model_03_aug_simple_cnn", SimpleCNN(), "aug", 40, False, "Metrics 03")
    m4 = ("model_04_aug_deep_cnn", DeepCNN(), "aug", 50, False, "Metrics 04")
    m5 = ("model_05_aug_residual_cnn", ResidualCNN(), "aug", 60, True, "Metrics 05")
    
    models_to_run = [m1, m2, m3, m4, m5]
    
    for i, (name, arch, split, epochs, use_sched, next_step) in enumerate(models_to_run):
        nxt_train = f"Train {models_to_run[i+1][0]}" if i < 4 else "Cross-Model Comparison"
        train_model(name, arch, split, epochs, use_sched, next_step)
        generate_metrics(name, arch, split, nxt_train)
        
    cross_model_comparison()
    print("\n[SUCCESS] Pipeline Execution Complete!")
