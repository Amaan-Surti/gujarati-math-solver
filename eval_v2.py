import torch
import pandas as pd
import numpy as np
from sklearn.metrics import precision_recall_fscore_support, accuracy_score
from sklearn.preprocessing import label_binarize
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader
from train_pipeline_v2 import ResidualCNN_V2, CharDatasetV2
import os

def evaluate_model(model_name, split_prefix):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ResidualCNN_V2()
    
    model_path = os.path.join("models", model_name, "best_model.pt")
    if not os.path.exists(model_path):
        print(f"Model {model_name} not found at {model_path}")
        return
        
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()

    test_ds = CharDatasetV2(os.path.join("splits_v2", f"{split_prefix}_test.csv"))
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=4)
    
    y_true = []
    y_pred = []
    y_scores = []
    
    with torch.no_grad():
        for X, y in test_loader:
            X, y = X.to(device), y.to(device)
            out = model(X)
            probs = torch.softmax(out, dim=1)
            _, pred = out.max(1)
            
            y_true.extend(y.cpu().numpy())
            y_pred.extend(pred.cpu().numpy())
            y_scores.extend(probs.cpu().numpy())
            
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_scores = np.array(y_scores)
    
    acc = accuracy_score(y_true, y_pred)
    _, _, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='macro', zero_division=0)
    
    # Calculate mAP
    classes = list(range(14))
    y_true_bin = label_binarize(y_true, classes=classes)
    aps = []
    for i in range(14):
        if np.sum(y_true_bin[:, i]) > 0:
            ap = average_precision_score(y_true_bin[:, i], y_scores[:, i])
            aps.append(ap)
    map50 = np.mean(aps)
    
    print(f"{model_name}: Test Acc: {acc*100:.2f}%, Macro F1: {f1*100:.2f}%, mAP@50: {map50*100:.2f}%")

if __name__ == '__main__':
    evaluate_model("model_06_v2_raw", "raw")
    evaluate_model("model_07_v2_aug", "aug")
