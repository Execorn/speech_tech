"""
Teacher Model Training and Soft-Logit Extraction Pipeline.
Uses pre-trained ResNet-34 (21.3M parameters) to reach >98.5% accuracy,
then extracts offline soft logits for knowledge distillation into the <=10k student.
"""

import os
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import timm

from src.dataset import (
    KWSDataset,
    MelPreprocessor,
    SpecAugment,
    apply_mixup,
    NUM_CLASSES
)
from src.utils import AverageMeter, ModelEMA, seed_everything, save_checkpoint
from src.evaluate import evaluate, print_evaluation_summary


def build_teacher(model_name: str = "resnet34", num_classes: int = 5, pretrained: bool = True) -> nn.Module:
    model = timm.create_model(
        model_name,
        pretrained=pretrained,
        in_chans=1,
        num_classes=num_classes,
        drop_rate=0.2
    )
    return model


def train_teacher(
    data_dir: str = "data",
    train_manifest: str = None,
    val_manifest: str = None,
    model_name: str = "resnet34",
    epochs: int = 10,
    batch_size: int = 128,
    lr: float = 1e-3,
    min_lr: float = 1e-5,
    weight_decay: float = 1e-2,
    mixup_alpha: float = 0.2,
    mixup_prob: float = 0.5,
    label_smoothing: float = 0.05,
    num_workers: int = 4,
    checkpoint_dir: str = "checkpoints",
    seed: int = 42,
) -> nn.Module:
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[TEACHER] Using device: {device} ({torch.cuda.get_device_name(0)})")
    
    if train_manifest is None:
        curated_path = os.path.join(data_dir, "train/manifest_train_curated.csv")
        train_manifest = curated_path if os.path.exists(curated_path) else os.path.join(data_dir, "train/manifest_train.csv")
    if val_manifest is None:
        clean_val_path = os.path.join(data_dir, "train/manifest_val_clean.csv")
        val_manifest = clean_val_path if os.path.exists(clean_val_path) else os.path.join(data_dir, "train/manifest_val.csv")
    train_data_dir = os.path.join(data_dir, "train")
    
    print(f"[TEACHER] Training on: {train_manifest}")
    print(f"[TEACHER] Validating on: {val_manifest}")
    train_dataset = KWSDataset(train_manifest, train_data_dir, is_train=True, augment=True)
    val_dataset = KWSDataset(val_manifest, train_data_dir, is_train=False, augment=False)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0)
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size * 2,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0)
    )
    
    print(f"[TEACHER] Building {model_name} (pretrained=True)...")
    model = build_teacher(model_name=model_name).to(device)
    
    preprocessor = MelPreprocessor().to(device)
    spec_augment = SpecAugment(freq_mask_param=6, time_mask_param=15, num_masks=2).to(device)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=min_lr)
    scaler = torch.amp.GradScaler("cuda")
    ema = ModelEMA(model, decay=0.999)
    val_criterion = nn.CrossEntropyLoss()
    
    best_acc = 0.0
    best_path = os.path.join(checkpoint_dir, f"teacher_{model_name}_best.pt")
    
    print("\n" + "=" * 60)
    print(f"[TEACHER] Training {model_name} for {epochs} Epochs")
    print("=" * 60)
    
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        loss_meter = AverageMeter("Loss")
        correct = 0
        total = 0
        
        # Mixup cooldown in final 2 epochs
        cur_mixup = 0.0 if epoch > (epochs - 2) else mixup_prob
        
        pbar = tqdm(train_loader, desc=f"Teacher Ep {epoch}/{epochs}", leave=False)
        for batch in pbar:
            wavs = batch[0].to(device, non_blocking=True)
            labels = batch[1].to(device, non_blocking=True)
            
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                specs = preprocessor(wavs).unsqueeze(1) # (B, 1, 40, 101)
                specs = spec_augment(specs)
                
                if cur_mixup > 0 and torch.rand(1).item() < cur_mixup:
                    specs, targets = apply_mixup(specs, labels, alpha=mixup_alpha)
                    logits = model(specs)
                    log_probs = torch.log_softmax(logits, dim=-1)
                    loss = -(targets * log_probs).sum(dim=-1).mean()
                else:
                    logits = model(specs)
                    loss = nn.CrossEntropyLoss(label_smoothing=label_smoothing)(logits, labels)
                    
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()
            
            ema.update(model)
            
            preds = logits.argmax(dim=-1)
            loss_meter.update(loss.item(), wavs.size(0))
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            
        scheduler.step()
        
        # Evaluate on validation
        def eval_wrapper(eval_model):
            class SpecWrapper(nn.Module):
                def __init__(self, m):
                    super().__init__()
                    self.m = m
                def forward(self, s):
                    if s.dim() == 3: s = s.unsqueeze(1)
                    return self.m(s)
            return SpecWrapper(eval_model)
            
        val_loss, val_acc, per_class_acc = evaluate(
            model=eval_wrapper(ema.ema_model),
            dataloader=val_loader,
            preprocessor=preprocessor,
            criterion=val_criterion,
            device=device
        )
        
        elapsed = time.time() - t0
        print(f"Teacher Ep {epoch:2d}/{epochs:2d} [{elapsed:.1f}s] | Loss: {loss_meter.avg:.4f} | Train Acc: {correct/total*100:.2f}% | Val Acc: {val_acc*100:.2f}%")
        
        if val_acc > best_acc:
            best_acc = val_acc
            save_checkpoint({
                "epoch": epoch,
                "model_name": model_name,
                "model_state_dict": ema.ema_model.state_dict(),
                "val_acc": val_acc,
                "per_class_acc": per_class_acc
            }, best_path)
            print(f"  --> Saved new best teacher (Val Acc: {best_acc*100:.2f}%)")
            
    print(f"\n[TEACHER] Training Complete! Best Val Accuracy: {best_acc*100:.2f}%")
    best_ckpt = torch.load(best_path, map_location=device)
    model.load_state_dict(best_ckpt["model_state_dict"])
    return model


@torch.no_grad()
def extract_teacher_logits(
    teacher_model: nn.Module,
    data_dir: str = "data",
    train_manifest: str = None,
    output_path: str = "data/teacher_train_logits_curated.pt",
    batch_size: int = 256,
    num_workers: int = 4
) -> torch.Tensor:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    teacher_model.eval().to(device)
    preprocessor = MelPreprocessor().to(device)
    
    if train_manifest is None:
        curated_path = os.path.join(data_dir, "train/manifest_train_curated.csv")
        train_manifest = curated_path if os.path.exists(curated_path) else os.path.join(data_dir, "train/manifest_train.csv")
    train_data_dir = os.path.join(data_dir, "train")
    print(f"[TEACHER] Extracting soft logits from: {train_manifest}")
    
    # Dataset without augmentations for clean canonical teacher logits
    eval_dataset = KWSDataset(train_manifest, train_data_dir, is_train=False, augment=False)
    loader = DataLoader(eval_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    
    all_logits = []
    print(f"\n[TEACHER] Extracting soft logits for {len(eval_dataset):,} train samples...")
    for batch in tqdm(loader, desc="Extracting Logits"):
        wavs = batch[0].to(device, non_blocking=True)
        with torch.amp.autocast("cuda"):
            specs = preprocessor(wavs).unsqueeze(1) # (B, 1, 40, 101)
            logits = teacher_model(specs)
        all_logits.append(logits.float().cpu())
        
    logits_tensor = torch.cat(all_logits, dim=0) # (97268, 5)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    torch.save(logits_tensor, output_path)
    print(f"[TEACHER] Saved teacher logits tensor: {output_path} (shape {logits_tensor.shape}, size {os.path.getsize(output_path)/(1024*1024):.2f} MB)")
    return logits_tensor
