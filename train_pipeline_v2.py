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
from torchvision import transforms

# ==========================================
# CONFIGURATION
# ==========================================
RAW_DATA_DIR = r"c:\Users\amaan\Downloads\dataset\own dataset"
STD_DATA_DIR = "dataset_v2_standardized"
AUG_DATA_DIR = "dataset_v2_augmented"
SPLITS_DIR = "splits_v2"
MODELS_DIR = "models"
RESULTS_DIR = "results_v2"

TARGET_AUG_COUNT = 500
IMG_SIZE = 64

# Mapping directory names to our standardized classes
DIR_TO_CLASS = {'+': '+', '-': '-', '0': '0', '1': '1', '2': '2', '3': '3', '4': '4', '5': '5', '6': '6', '7': '7', '8': '8', '9': '9', 'x': 'x', 'div': '÷'}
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
    
    with open("progress_v2.md", "a", encoding="utf-8") as f:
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
    
    if os.path.exists("progress_v2.md"):
        with open("progress_v2.md", "r", encoding="utf-8") as f:
            if "Environment Check" in f.read():
                print("[SKIPPED — already done] Environment Check")
                return
                
    log_progress("Environment Check", "DONE", "Initialized seeds and checked hardware", ["progress_v2.md"], stats, "Raw image standardization")

# ==========================================
# STAGE 1: STANDARDIZATION
# ==========================================
def standardize_image(img_path, out_path):
    # Read color image
    img_data = np.fromfile(img_path, dtype=np.uint8)
    if img_data.size == 0: return False
    img = cv2.imdecode(img_data, cv2.IMREAD_COLOR)
    if img is None: return False
    
    # We want to crop to the bounding box of the digit.
    # To find the bounding box, we convert to grayscale and threshold.
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Adaptive threshold to find bounding box
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    thresh = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2)
    
    coords = cv2.findNonZero(thresh)
    if coords is not None:
        x, y, w, h = cv2.boundingRect(coords)
        cropped = img[y:y+h, x:x+w]
    else:
        cropped = img
        
    # Pad to square and resize
    h, w, _ = cropped.shape
    max_dim = max(h, w)
    pad_top = (max_dim - h) // 2
    pad_bottom = max_dim - h - pad_top
    pad_left = (max_dim - w) // 2
    pad_right = max_dim - w - pad_left
    
    # White padding
    squared = cv2.copyMakeBorder(cropped, pad_top, pad_bottom, pad_left, pad_right, cv2.BORDER_CONSTANT, value=[255, 255, 255])
    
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
    
    print("Standardizing images...")
    for dir_name, class_name in DIR_TO_CLASS.items():
        in_dir = os.path.join(RAW_DATA_DIR, dir_name)
        out_dir = os.path.join(STD_DATA_DIR, class_name)
        os.makedirs(out_dir, exist_ok=True)
        
        if not os.path.exists(in_dir):
            class_counts[class_name] = 0
            continue
            
        files = os.listdir(in_dir)
        count = 0
        for f in tqdm(files, desc=f"Class {class_name}", leave=False):
            if not (f.endswith('.jpg') or f.endswith('.png') or f.endswith('.jpeg')):
                continue
            in_p = os.path.join(in_dir, f)
            out_p = os.path.join(out_dir, f"{count}_{f.replace('.jpg', '.png').replace('.jpeg', '.png')}")
            if standardize_image(in_p, out_p):
                count += 1
            else:
                failed_files.append(in_p)
        class_counts[class_name] = count
        
    stats = f"Counts: {class_counts}, Failed: {len(failed_files)}"
    log_progress("Raw Image Standardization", "DONE", "Resized, padded, and normalized images", 
                 [STD_DATA_DIR], stats, "Augmentation")

# ==========================================
# STAGE 2: AUGMENTATION
# ==========================================
def custom_augment(img):
    # img is BGR uint8
    # Convert to PIL Image for torchvision transforms
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Just basic color jitter (brightness, contrast, saturation, hue)
    # No geometry changes (no rotation, flip, or scale)
    pil_img = transforms.ToPILImage()(img_rgb)
    jitter = transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1)
    
    aug_pil = jitter(pil_img)
    aug_img = np.array(aug_pil)
    
    return cv2.cvtColor(aug_img, cv2.COLOR_RGB2BGR)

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
                img = cv2.imdecode(np.fromfile(os.path.join(in_dir, src_f), dtype=np.uint8), cv2.IMREAD_COLOR)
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

    log_progress("Train/Val/Test Split", "DONE", "Created 80/10/10 splits for raw and augmented datasets", req_files, " | ".join(stats_list), "Model Training")

# ==========================================
# MODELS
# ==========================================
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

class ResidualCNN_V2(nn.Module):
    def __init__(self, num_classes=14):
        super().__init__()
        # Input is 3 channels now
        self.stem = nn.Sequential(nn.Conv2d(3, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True))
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
class CharDatasetV2(Dataset):
    def __init__(self, csv_file):
        self.data = pd.read_csv(csv_file)
    def __len__(self):
        return len(self.data)
    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        img_data = np.fromfile(row['filepath'], dtype=np.uint8)
        if img_data.size == 0:
            img = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
        else:
            img = cv2.imdecode(img_data, cv2.IMREAD_COLOR)
            if img is None:
                img = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
                
        # Convert BGR to RGB
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype(np.float32) / 255.0
        # Transpose to CxHxW
        img = np.transpose(img, (2, 0, 1))
        return torch.tensor(img), torch.tensor(row['label'], dtype=torch.long)

def train_model(model_name, model, split_prefix, epochs):
    out_dir = os.path.join(MODELS_DIR, model_name)
    os.makedirs(out_dir, exist_ok=True)
    
    if os.path.exists(os.path.join(out_dir, "best_model.pt")):
        print(f"[SKIPPED — already done] Train {model_name}")
        return True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=3, factor=0.5)

    train_ds = CharDatasetV2(os.path.join(SPLITS_DIR, f"{split_prefix}_train.csv"))
    val_ds = CharDatasetV2(os.path.join(SPLITS_DIR, f"{split_prefix}_val.csv"))
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=4, pin_memory=True)

    history = []
    best_acc = 0.0
    patience = 5
    epochs_no_improve = 0
    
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
        
        scheduler.step(v_loss)
        
        history.append([epoch+1, t_loss, v_loss, t_acc, v_acc])
        
        print(f"Epoch {epoch+1}/{epochs} - Train Acc: {t_acc:.4f}, Val Acc: {v_acc:.4f}, Train Loss: {t_loss:.4f}, Val Loss: {v_loss:.4f}")
        
        if v_acc > best_acc:
            best_acc = v_acc
            torch.save(model.state_dict(), os.path.join(out_dir, "best_model.pt"))
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            
        if t_acc > 0.98 and v_acc < best_acc and epochs_no_improve >= patience:
            print(f"Early stopping triggered at epoch {epoch+1} to prevent overfitting.")
            break
            
    torch.save(model.state_dict(), os.path.join(out_dir, "final_model.pt"))
    df = pd.DataFrame(history, columns=['epoch', 'train_loss', 'val_loss', 'train_acc', 'val_acc'])
    df.to_csv(os.path.join(out_dir, "training_log.csv"), index=False)
    
    log_progress(f"Train {model_name}", "DONE", f"Trained for {epoch+1} epochs", 
                 [f"{out_dir}/best_model.pt", f"{out_dir}/training_log.csv"], f"Best Val Acc: {best_acc:.4f}", "")
    return True

if __name__ == "__main__":
    setup_environment()
    run_standardization()
    run_augmentation()
    run_splits()
    
    m1 = ("model_06_v2_raw", ResidualCNN_V2(), "raw", 20)
    m2 = ("model_07_v2_aug", ResidualCNN_V2(), "aug", 20)
    
    for name, arch, split, epochs in [m1, m2]:
        train_model(name, arch, split, epochs)
        
    print("\n[SUCCESS] V2 Pipeline Execution Complete!")
