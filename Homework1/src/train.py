"""
Production-grade Training Loop for Keyword Spotting.
Includes AMP, CosineAnnealingLR with warmup, SpecAugment, Mixup, Label Smoothing, and EMA.
"""

import os
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import (
    KWSDataset,
    MelPreprocessor,
    SpecAugment,
    apply_mixup,
    NUM_CLASSES
)
from src.models import build_model, verify_competition_constraints
from src.utils import AverageMeter, ModelEMA, seed_everything, save_checkpoint
from src.evaluate import evaluate, print_evaluation_summary


def soft_cross_entropy(logits: torch.Tensor, targets: torch.Tensor, label_smoothing: float = 0.0) -> torch.Tensor:
    """Computes cross-entropy loss against one-hot / soft targets with optional label smoothing."""
    if label_smoothing > 0.0:
        targets = targets * (1.0 - label_smoothing) + label_smoothing / NUM_CLASSES
    log_probs = torch.log_softmax(logits, dim=-1)
    loss = -(targets * log_probs).sum(dim=-1).mean()
    return loss


def train_one_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    preprocessor: nn.Module,
    spec_augment: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler,
    device: torch.device,
    ema: ModelEMA = None,
    teacher_logits: torch.Tensor = None,
    kd_temperature: float = 3.0,
    kd_alpha: float = 0.7,
    class_weights: torch.Tensor = None,
    mixup_alpha: float = 0.2,
    mixup_prob: float = 0.5,
    label_smoothing: float = 0.1,
) -> tuple[float, float]:
    model.train()
    preprocessor.eval()
    
    loss_meter = AverageMeter("Loss")
    correct = 0
    total = 0
    
    pbar = tqdm(train_loader, desc="Training", leave=False)
    for batch in pbar:
        wavs = batch[0].to(device, non_blocking=True)
        labels = batch[1].to(device, non_blocking=True)
        indices = batch[2]
        
        if teacher_logits is not None:
            t_logits = teacher_logits[indices].to(device, non_blocking=True)
            
        optimizer.zero_grad(set_to_none=True)
        
        with torch.amp.autocast("cuda"):
            # Extract log-mel spectrogram on GPU
            specs = preprocessor(wavs)
            
            # Apply SpecAugment
            specs = spec_augment(specs)
            
            is_subcenter = hasattr(model, "head")
            
            # Apply Mixup conditionally
            do_mixup = (mixup_alpha > 0) and (torch.rand(1).item() < mixup_prob)
            if do_mixup:
                lam = float(np.random.beta(mixup_alpha, mixup_alpha))
                perm = torch.randperm(wavs.size(0), device=device)
                specs = lam * specs + (1.0 - lam) * specs[perm]
                
                y_one_hot = torch.zeros(wavs.size(0), NUM_CLASSES, device=device).scatter_(1, labels.unsqueeze(1), 1.0)
                targets = lam * y_one_hot + (1.0 - lam) * y_one_hot[perm]
                
                logits = model(specs)
                loss_task = soft_cross_entropy(logits, targets, label_smoothing=label_smoothing)
                
                if teacher_logits is not None:
                    t_mixed = lam * t_logits + (1.0 - lam) * t_logits[perm]
                    p_s = torch.log_softmax(logits / kd_temperature, dim=-1)
                    p_t = torch.softmax(t_mixed / kd_temperature, dim=-1)
                    loss_kd = nn.KLDivLoss(reduction="batchmean")(p_s, p_t) * (kd_temperature ** 2)
                    loss = (1.0 - kd_alpha) * loss_task + kd_alpha * loss_kd
                else:
                    loss = loss_task
            else:
                if is_subcenter:
                    margined_logits, unmargined_logits = model(specs, labels=labels, return_both=True)
                    loss_task = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)(margined_logits, labels)
                    if teacher_logits is not None:
                        p_s = torch.log_softmax(unmargined_logits / kd_temperature, dim=-1)
                        p_t = torch.softmax(t_logits / kd_temperature, dim=-1)
                        loss_kd = nn.KLDivLoss(reduction="batchmean")(p_s, p_t) * (kd_temperature ** 2)
                        loss = (1.0 - kd_alpha) * loss_task + kd_alpha * loss_kd
                    else:
                        loss = loss_task
                    logits = unmargined_logits
                else:
                    logits = model(specs)
                    loss_task = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)(logits, labels)
                    if teacher_logits is not None:
                        p_s = torch.log_softmax(logits / kd_temperature, dim=-1)
                        p_t = torch.softmax(t_logits / kd_temperature, dim=-1)
                        loss_kd = nn.KLDivLoss(reduction="batchmean")(p_s, p_t) * (kd_temperature ** 2)
                        loss = (1.0 - kd_alpha) * loss_task + kd_alpha * loss_kd
                    else:
                        loss = loss_task
                
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        scaler.step(optimizer)
        scaler.update()
        
        if ema is not None:
            ema.update(model)
            
        preds = logits.argmax(dim=-1)
        loss_meter.update(loss.item(), wavs.size(0))
        correct += (preds == labels).sum().item()
        total += labels.size(0)
        
        pbar.set_postfix({
            "loss": f"{loss_meter.avg:.4f}",
            "acc": f"{correct / total * 100:.2f}%"
        })
        
    return loss_meter.avg, correct / total


def train_kws(
    data_dir: str = "data",
    train_manifest: str = None,
    val_manifest: str = None,
    model_name: str = "dilated_se_tcresnet",
    epochs: int = 25,
    batch_size: int = 128,
    lr: float = 2e-3,
    min_lr: float = 1e-5,
    weight_decay: float = 1e-2,
    mixup_alpha: float = 0.2,
    mixup_prob: float = 0.5,
    label_smoothing: float = 0.1,
    num_workers: int = 4,
    checkpoint_dir: str = "checkpoints",
    seed: int = 42,
    teacher_logits_path: str = None,
    kd_temperature: float = 3.0,
    kd_alpha: float = 0.7,
    hop_length: int = 128,
) -> nn.Module:
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    
    teacher_logits = None
    if teacher_logits_path and os.path.exists(teacher_logits_path):
        print(f"[KD] Loading precomputed teacher soft logits from: {teacher_logits_path}")
        teacher_logits = torch.load(teacher_logits_path, map_location="cpu")
        print(f"[KD] Loaded teacher logits tensor: {teacher_logits.shape} (T={kd_temperature}, alpha={kd_alpha})")
        
    class_weights = torch.tensor([1.25, 1.0, 1.0, 1.0, 1.0], device=device)
    
    # Paths
    if train_manifest is None:
        curated_train = os.path.join(data_dir, "train/manifest_train_curated.csv")
        train_manifest = curated_train if os.path.exists(curated_train) else os.path.join(data_dir, "train/manifest_train.csv")
    if val_manifest is None:
        clean_val = os.path.join(data_dir, "train/manifest_val_clean.csv")
        val_manifest = clean_val if os.path.exists(clean_val) else os.path.join(data_dir, "train/manifest_val.csv")
    raw_val_manifest = os.path.join(data_dir, "train/manifest_val.csv")
    train_data_dir = os.path.join(data_dir, "train")
    
    # Datasets & Loaders
    print(f"Loading datasets:\n  Train: {train_manifest}\n  Val (clean): {val_manifest}\n  Val (raw): {raw_val_manifest}")
    train_dataset = KWSDataset(train_manifest, train_data_dir, is_train=True, augment=True)
    val_dataset = KWSDataset(val_manifest, train_data_dir, is_train=False, augment=False)
    val_dataset_raw = KWSDataset(raw_val_manifest, train_data_dir, is_train=False, augment=False)
    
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
    val_loader_raw = DataLoader(
        val_dataset_raw,
        batch_size=batch_size * 2,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0)
    )
    print(f"Train samples: {len(train_dataset):,} | Clean Val: {len(val_dataset):,} | Raw Val: {len(val_dataset_raw):,}")
    
    # Build & Verify Model
    print(f"Building model: {model_name}...")
    model = build_model(model_name)
    input_frames = 126 if hop_length <= 130 else 101
    if hasattr(model, "switch_to_deploy"):
        import copy
        deploy_check = copy.deepcopy(model)
        deploy_check.eval()
        deploy_check.switch_to_deploy()
        verify_competition_constraints(deploy_check, input_shape=(40, input_frames), device="cpu")
    else:
        verify_competition_constraints(model, input_shape=(40, input_frames), device="cpu")
    model = model.to(device)
    
    # Preprocessor and SpecAugment
    print(f"Using MelPreprocessor with hop_length={hop_length} (T={input_frames} frames)")
    preprocessor = MelPreprocessor(hop_length=hop_length).to(device)
    spec_augment = SpecAugment(freq_mask_param=6, time_mask_param=15, num_masks=2).to(device)
    
    # Optimizer & Scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    
    # Warmup + Cosine Scheduler
    warmup_epochs = 2
    def lr_lambda(epoch_idx):
        if epoch_idx < warmup_epochs:
            return float(epoch_idx + 1) / float(max(1, warmup_epochs))
        progress = float(epoch_idx - warmup_epochs) / float(max(1, epochs - warmup_epochs))
        return max(min_lr / lr, 0.5 * (1.0 + np.cos(np.pi * progress)))
        
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    scaler = torch.amp.GradScaler("cuda")
    
    # Exponential Moving Average
    ema = ModelEMA(model, decay=0.999)
    val_criterion = nn.CrossEntropyLoss()
    
    best_acc = 0.0
    best_epoch = 0
    os.makedirs(checkpoint_dir, exist_ok=True)
    best_path = os.path.join(checkpoint_dir, f"{model_name}_best.pt")
    
    print("\n" + "=" * 60)
    print(f"Starting Training for {epochs} Epochs")
    print("=" * 60)
    
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        
        # Turn off mixup in final 3 epochs for boundary calibration
        cur_mixup_prob = 0.0 if epoch > (epochs - 3) else mixup_prob
        cur_ls = 0.05 if epoch > (epochs - 3) else label_smoothing
        
        train_loss, train_acc = train_one_epoch(
            model=model,
            train_loader=train_loader,
            preprocessor=preprocessor,
            spec_augment=spec_augment,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            ema=ema,
            teacher_logits=teacher_logits,
            kd_temperature=kd_temperature,
            kd_alpha=kd_alpha,
            class_weights=class_weights,
            mixup_alpha=mixup_alpha,
            mixup_prob=cur_mixup_prob,
            label_smoothing=cur_ls,
        )
        
        scheduler.step()
        current_lr = optimizer.param_groups[0]["lr"]
        
        # Validation on clean speech (primary metric for acoustic quality)
        val_loss_ema, val_acc_ema, per_class_ema = evaluate(
            model=ema.ema_model,
            dataloader=val_loader,
            preprocessor=preprocessor,
            criterion=val_criterion,
            device=device,
        )
        val_loss_raw_m, val_acc_raw_m, per_class_raw_m = evaluate(
            model=model,
            dataloader=val_loader,
            preprocessor=preprocessor,
            criterion=val_criterion,
            device=device,
        )
        
        # Select best between EMA and raw model for clean val
        if val_acc_ema >= val_acc_raw_m:
            val_loss, val_acc, per_class_acc, eval_weights = val_loss_ema, val_acc_ema, per_class_ema, ema.ema_model.state_dict()
            eval_tag = "EMA"
            eval_model_best = ema.ema_model
        else:
            val_loss, val_acc, per_class_acc, eval_weights = val_loss_raw_m, val_acc_raw_m, per_class_raw_m, model.state_dict()
            eval_tag = "RAW"
            eval_model_best = model
            
        # Also evaluate on raw competition validation set (with silence artifacts)
        _, val_acc_competition_raw, _ = evaluate(
            model=eval_model_best,
            dataloader=val_loader_raw,
            preprocessor=preprocessor,
            criterion=val_criterion,
            device=device,
        )
            
        elapsed = time.time() - t0
        print(
            f"Epoch {epoch:2d}/{epochs:2d} [{elapsed:.1f}s] | "
            f"LR: {current_lr:.6f} | "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc * 100:.2f}% | "
            f"Clean Val Acc ({eval_tag}): {val_acc * 100:.2f}% | Raw Val Acc: {val_acc_competition_raw * 100:.2f}%"
        )
        
        if val_acc > best_acc:
            best_acc = val_acc
            best_epoch = epoch
            save_checkpoint({
                "epoch": epoch,
                "model_name": model_name,
                "model_state_dict": eval_weights,
                "val_acc": val_acc,
                "per_class_acc": per_class_acc,
                "hop_length": hop_length,
            }, best_path)
            print("  New Best Per-class Accuracy:")
            for c_name, c_acc in per_class_acc.items():
                print(f"    {c_name:<8}: {c_acc * 100:.2f}%")
                
            if hasattr(eval_model_best, "switch_to_deploy"):
                import copy
                deploy_m = copy.deepcopy(eval_model_best)
                deploy_m.eval()
                deploy_m.switch_to_deploy()
                deploy_path = os.path.join(checkpoint_dir, f"{model_name}_deploy_best.pt")
                save_checkpoint({
                    "epoch": epoch,
                    "model_name": f"{model_name}_deploy",
                    "model_state_dict": deploy_m.state_dict(),
                    "val_acc": val_acc,
                    "per_class_acc": per_class_acc,
                    "hop_length": hop_length,
                }, deploy_path)
                print(f"  Saved deployed fused checkpoint: {deploy_path}")
            
    print("\n" + "=" * 60)
    print(f"Training Complete! Best Val Accuracy: {best_acc * 100:.2f}% (Epoch {best_epoch})")
    print(f"Best checkpoint saved to: {best_path}")
    print("=" * 60)
    
    # Return best model
    best_checkpoint = torch.load(best_path, map_location=device)
    model.load_state_dict(best_checkpoint["model_state_dict"])
    return model
