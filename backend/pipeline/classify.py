import torch
import torch.nn as nn
import numpy as np
import os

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

class ResidualCNN_V2(nn.Module):
    def __init__(self, num_classes=14):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True))
        self.l1 = ResBlock(64, 64)
        self.l2 = ResBlock(64, 128, 2)
        self.l3 = ResBlock(128, 256, 2)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(256, num_classes)
    def forward(self, x):
        x = self.pool(self.l3(self.l2(self.l1(self.stem(x)))))
        return self.fc(x.view(x.size(0), -1))

CLASSES = ['+', '-', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', 'x', '÷']

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

MODELS_MAP = {
    'model_01_raw_simple_cnn': SimpleCNN,
    'model_02_raw_regularized_cnn': RegularizedCNN,
    'model_03_aug_simple_cnn': SimpleCNN,
    'model_04_aug_deep_cnn': DeepCNN,
    'model_05_aug_residual_cnn': ResidualCNN,
    'model_06_v2_raw': ResidualCNN_V2,
    'model_07_v2_aug': ResidualCNN_V2
}
loaded_models = {}

def load_model(model_name):
    if model_name not in loaded_models:
        model_cls = MODELS_MAP[model_name]
        model = model_cls(14).to(device)
        model_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'models', model_name, 'best_model.pt'))
        if os.path.exists(model_path):
            model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        model.eval()
        loaded_models[model_name] = model
    return loaded_models[model_name]

def classify_characters(characters, model_name='model_05_aug_residual_cnn'):
    model = load_model(model_name)
    predictions = []
    
    with torch.no_grad():
        for char in characters:
            img_raw = char['img']
            if 'v2' in model_name:
                import cv2
                img_resized = cv2.resize(img_raw, (64, 64), interpolation=cv2.INTER_CUBIC)
                img = img_resized.astype(np.float32) / 255.0
                img = np.stack([img, img, img], axis=0) # 3x64x64
                img = np.expand_dims(img, 0) # 1x3x64x64
            else:
                img = img_raw.astype(np.float32) / 255.0
                img = np.expand_dims(np.expand_dims(img, 0), 0)
            tensor_img = torch.tensor(img).to(device)
            out = model(tensor_img)
            probs = torch.softmax(out, dim=1)
            pred_idx = out.max(1)[1].item()
            conf = probs[0][pred_idx].item()
            
            if conf >= 0.40:
                predictions.append({
                    'label': CLASSES[pred_idx],
                    'confidence': conf,
                    'x': char['x'],
                    'y': char['y'],
                    'w': char['w'],
                    'h': char['h']
                })
            
    return predictions
