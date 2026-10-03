"""
Evaluation functions for Keyword Spotting model.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np
from src.dataset import ID2LABEL, NUM_CLASSES
from src.utils import AverageMeter


@torch.no_grad()
def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    preprocessor: nn.Module,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float, dict]:
    model.eval()
    preprocessor.eval()
    
    loss_meter = AverageMeter("Loss")
    correct = 0
    total = 0
    
    all_preds = []
    all_targets = []
    
    for batch in dataloader:
        wavs = batch[0].to(device, non_blocking=True)
        labels = batch[1].to(device, non_blocking=True)
        
        specs = preprocessor(wavs)
        logits = model(specs)
        loss = criterion(logits, labels)
        
        preds = logits.argmax(dim=1)
        
        loss_meter.update(loss.item(), wavs.size(0))
        correct += (preds == labels).sum().item()
        total += labels.size(0)
        
        all_preds.extend(preds.cpu().numpy())
        all_targets.extend(labels.cpu().numpy())
        
    accuracy = correct / total
    
    # Per-class accuracy
    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    per_class_acc = {}
    for c in range(NUM_CLASSES):
        mask = (all_targets == c)
        if mask.sum() > 0:
            c_acc = (all_preds[mask] == c).mean()
            per_class_acc[ID2LABEL[c]] = float(c_acc)
            
    return loss_meter.avg, accuracy, per_class_acc


def print_evaluation_summary(loss: float, accuracy: float, per_class_acc: dict):
    print(f"Validation Loss: {loss:.4f} | Validation Accuracy: {accuracy * 100:.2f}%")
    print("Per-class Accuracy:")
    for label, acc in per_class_acc.items():
        print(f"  {label:<10}: {acc * 100:.2f}%")
