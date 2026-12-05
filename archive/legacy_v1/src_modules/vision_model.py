"""
Deep Learning Vision Backbone using PyTorch and timm (PyTorch Image Models):
Uses Transfer Learning (ResNet-18 or EfficientNet-B0) to classify candlestick patterns
directly from rendered 2D chart images.
"""

import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

class CandlestickDataset(Dataset):
    """
    Loads rendered candlestick images and their pattern class IDs.
    """
    def __init__(self, records_df, transform=None):
        self.records = records_df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        row = self.records.iloc[idx]
        img_path = row['image_path']
        label = int(row['class_id'])
        
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
            
        return image, label

def get_transforms(image_size=(128, 128)):
    """Standard normalization transforms for transfer learning."""
    train_transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.RandomHorizontalFlip(p=0.0), # No horizontal flip! Financial time flows left to right!
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    return train_transform, val_transform

class CustomBaselineCNN(nn.Module):
    """
    Classical 4-stage Convolutional Neural Network trained from scratch.
    Demonstrates baseline performance of spatial feature extraction without pre-trained priors.
    """
    def __init__(self, num_classes=8, dropout=0.3):
        super().__init__()
        self.features = nn.Sequential(
            # Stage 1: 128x128 -> 64x64
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            # Stage 2: 64x64 -> 32x32
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            # Stage 3: 32x32 -> 16x16
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            # Stage 4: 16x16 -> 8x8
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4))
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(256 * 4 * 4, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout * 0.5),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)

def build_vision_model(num_classes=8, model_name='resnet18', pretrained=True, dropout=0.3):
    """
    Instantiates a vision backbone:
    - 'custom_cnn': Classical 4-layer CNN trained from scratch (~0.91M params)
    - 'mobilenet_v3_small': Lightweight edge backbone with inverted residuals (~1.53M params)
    - 'resnet18': Deep residual skip-connection backbone (~11.18M params)
    """
    import torchvision.models as models
    if model_name in ('custom_cnn', 'custom', 'baseline_cnn'):
        return CustomBaselineCNN(num_classes=num_classes, dropout=dropout)
    elif model_name in ('mobilenet_v3_small', 'mobilenet', 'mobilenet_v3'):
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_small(weights=weights)
        in_features = model.classifier[3].in_features
        model.classifier[3] = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes)
        )
        return model
    elif model_name == 'resnet18':
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes)
        )
        return model
    else:
        try:
            import timm
            return timm.create_model(model_name, pretrained=pretrained, num_classes=num_classes)
        except ImportError:
            raise ValueError(f"Model {model_name} requires timm.")

def train_epoch(model, loader, criterion, optimizer, device):
    """Runs a single training epoch."""
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * images.size(0)
        _, preds = outputs.max(1)
        correct += preds.eq(labels).sum().item()
        total += labels.size(0)
        
    return running_loss / total, correct / total

def evaluate(model, loader, criterion, device):
    """Evaluates model performance on validation/test set."""
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item() * images.size(0)
            _, preds = outputs.max(1)
            correct += preds.eq(labels).sum().item()
            total += labels.size(0)
            
    return running_loss / total, correct / total
