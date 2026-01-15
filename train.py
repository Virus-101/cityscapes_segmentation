"""
Cityscapes Semantic Segmentation Training Script
=================================================
Train semantic segmentation models on Cityscapes dataset.
Optimized for RTX 4050 (6GB VRAM).

Usage:
    python train.py --data_dir /path/to/cityscapes           # Default training
    python train.py --model deeplabv3_resnet18 --epochs 100  # Custom model
    python train.py --batch 2                                 # Reduce batch if OOM
    python train.py --resume checkpoints/best.pth            # Resume training
"""

import argparse
import os
import sys
from pathlib import Path
from datetime import datetime
import json

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import PolynomialLR, CosineAnnealingLR
from torch.cuda.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from utils.dataset import get_dataloaders, NUM_CLASSES, IGNORE_INDEX, CLASS_NAMES
from models.segmentation_model import get_model, count_parameters


class DiceLoss(nn.Module):
    """Multi-class Dice loss."""
    
    def __init__(self, num_classes: int, ignore_index: int = 255, smooth: float = 1.0):
        super().__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.smooth = smooth
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = F.softmax(pred, dim=1)
        
        # Create one-hot target
        target_one_hot = torch.zeros_like(pred)
        valid_mask = target != self.ignore_index
        target_masked = target.clone()
        target_masked[~valid_mask] = 0
        target_one_hot.scatter_(1, target_masked.unsqueeze(1), 1)
        
        # Apply valid mask
        valid_mask = valid_mask.unsqueeze(1).expand_as(pred)
        pred = pred * valid_mask
        target_one_hot = target_one_hot * valid_mask
        
        # Calculate Dice for each class
        intersection = (pred * target_one_hot).sum(dim=(2, 3))
        union = pred.sum(dim=(2, 3)) + target_one_hot.sum(dim=(2, 3))
        
        dice = (2 * intersection + self.smooth) / (union + self.smooth)
        
        return 1 - dice.mean()


class FocalLoss(nn.Module):
    """Focal loss for handling class imbalance."""
    
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, ignore_index: int = 255):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.ignore_index = ignore_index
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(pred, target, ignore_index=self.ignore_index, reduction='none')
        
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        
        return focal_loss.mean()


class CombinedLoss(nn.Module):
    """Combined Cross-Entropy, Dice, and optional Focal loss."""
    
    def __init__(
        self,
        num_classes: int,
        ce_weight: float = 0.5,
        dice_weight: float = 0.5,
        ignore_index: int = 255,
        class_weights: torch.Tensor = None
    ):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(weight=class_weights, ignore_index=ignore_index)
        self.dice = DiceLoss(num_classes, ignore_index)
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ce_loss = self.ce(pred, target)
        dice_loss = self.dice(pred, target)
        return self.ce_weight * ce_loss + self.dice_weight * dice_loss


def calculate_metrics(pred: torch.Tensor, target: torch.Tensor, num_classes: int, ignore_index: int = 255):
    """
    Calculate segmentation metrics.
    
    Returns:
        Dictionary with mIoU, accuracy, per-class IoU
    """
    pred = pred.view(-1)
    target = target.view(-1)
    
    # Filter out ignore pixels
    valid_mask = target != ignore_index
    pred = pred[valid_mask]
    target = target[valid_mask]
    
    # Calculate confusion matrix
    conf_matrix = torch.zeros(num_classes, num_classes, dtype=torch.long, device=pred.device)
    for p, t in zip(pred, target):
        if t < num_classes and p < num_classes:
            conf_matrix[t, p] += 1
    
    # Calculate IoU per class
    intersection = torch.diag(conf_matrix)
    union = conf_matrix.sum(dim=1) + conf_matrix.sum(dim=0) - intersection
    
    iou_per_class = intersection.float() / (union.float() + 1e-6)
    
    # Mean IoU (only for classes that appear in ground truth)
    valid_classes = conf_matrix.sum(dim=1) > 0
    miou = iou_per_class[valid_classes].mean().item()
    
    # Pixel accuracy
    accuracy = intersection.sum().float() / valid_mask.sum().float()
    
    return {
        'miou': miou,
        'accuracy': accuracy.item(),
        'iou_per_class': iou_per_class.cpu().numpy()
    }


def train_epoch(model, loader, criterion, optimizer, scaler, scheduler, device, epoch, use_amp=True):
    """Train for one epoch."""
    model.train()
    
    total_loss = 0
    total_miou = 0
    num_batches = 0
    
    pbar = tqdm(loader, desc=f'Epoch {epoch} [Train]')
    
    for batch in pbar:
        images = batch['image'].to(device)
        masks = batch['mask'].to(device)
        
        optimizer.zero_grad()
        
        with autocast(enabled=use_amp):
            outputs = model(images)
            loss = criterion(outputs, masks)
        
        if use_amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        
        if scheduler is not None:
            scheduler.step()
        
        # Calculate metrics
        with torch.no_grad():
            pred = torch.argmax(outputs, dim=1)
            metrics = calculate_metrics(pred, masks, NUM_CLASSES, IGNORE_INDEX)
        
        total_loss += loss.item()
        total_miou += metrics['miou']
        num_batches += 1
        
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'mIoU': f'{metrics["miou"]:.4f}'
        })
    
    return {
        'loss': total_loss / num_batches,
        'miou': total_miou / num_batches
    }


@torch.no_grad()
def validate(model, loader, criterion, device, use_amp=True):
    """Validate model."""
    model.eval()
    
    total_loss = 0
    all_preds = []
    all_targets = []
    
    pbar = tqdm(loader, desc='Validation')
    
    for batch in pbar:
        images = batch['image'].to(device)
        masks = batch['mask'].to(device)
        
        with autocast(enabled=use_amp):
            outputs = model(images)
            loss = criterion(outputs, masks)
        
        pred = torch.argmax(outputs, dim=1)
        
        all_preds.append(pred.cpu())
        all_targets.append(masks.cpu())
        
        total_loss += loss.item()
        
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    # Calculate overall metrics
    all_preds = torch.cat(all_preds, dim=0)
    all_targets = torch.cat(all_targets, dim=0)
    
    metrics = calculate_metrics(all_preds, all_targets, NUM_CLASSES, IGNORE_INDEX)
    metrics['loss'] = total_loss / len(loader)
    
    return metrics


def check_gpu():
    """Check GPU availability."""
    print("\n" + "="*60)
    print("GPU INFORMATION")
    print("="*60)
    
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"✓ CUDA is available")
        print(f"  Device: {gpu_name}")
        print(f"  Memory: {gpu_memory:.1f} GB")
        
        if gpu_memory < 6:
            print(f"  Recommended: batch=2, crop=384x384")
        elif gpu_memory < 8:
            print(f"  Recommended: batch=4, crop=512x512")
        else:
            print(f"  Recommended: batch=8, crop=512x1024")
        
        return 'cuda'
    else:
        print("✗ CUDA not available - using CPU")
        return 'cpu'


def get_model_info():
    """Print available models."""
    models = {
        'bisenetv2': {'vram': '~1.5GB', 'speed': 'fastest', 'accuracy': 'baseline'},
        'fpn_resnet18': {'vram': '~2GB', 'speed': 'fast', 'accuracy': 'good'},
        'unet_resnet18': {'vram': '~2GB', 'speed': 'fast', 'accuracy': 'good'},
        'deeplabv3_resnet18': {'vram': '~2.5GB', 'speed': 'medium', 'accuracy': 'better'},
        'pspnet_resnet18': {'vram': '~2.5GB', 'speed': 'medium', 'accuracy': 'better'},
        'unet_resnet34': {'vram': '~3GB', 'speed': 'slow', 'accuracy': 'better'},
        'efficientnet_b0': {'vram': '~2.5GB', 'speed': 'medium', 'accuracy': 'good'},
    }
    
    print("\nAvailable models:")
    print("-" * 70)
    for name, info in models.items():
        print(f"  {name:22s} | VRAM: {info['vram']:>7s} | {info['speed']:>8s} | {info['accuracy']}")
    print("-" * 70)


def main():
    parser = argparse.ArgumentParser(
        description='Train semantic segmentation on Cityscapes',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Data
    parser.add_argument('--data_dir', type=str, required=True,
                        help='Path to Cityscapes dataset')
    
    # Model
    parser.add_argument('--model', type=str, default='unet_resnet18',
                        choices=['bisenetv2', 'fpn_resnet18', 'unet_resnet18', 'unet_resnet34',
                                'deeplabv3_resnet18', 'deeplabv3_resnet34', 'pspnet_resnet18',
                                'efficientnet_b0'],
                        help='Model architecture')
    
    # Training
    parser.add_argument('--epochs', type=int, default=100,
                        help='Number of training epochs')
    parser.add_argument('--batch', type=int, default=4,
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=0.01,
                        help='Initial learning rate')
    parser.add_argument('--workers', type=int, default=4,
                        help='Data loading workers')
    
    # Image settings
    parser.add_argument('--crop_h', type=int, default=512,
                        help='Crop height')
    parser.add_argument('--crop_w', type=int, default=512,
                        help='Crop width')
    
    # Optimization
    parser.add_argument('--amp', action='store_true', default=True,
                        help='Use automatic mixed precision')
    parser.add_argument('--no-amp', dest='amp', action='store_false')
    
    # Checkpoints
    parser.add_argument('--output', type=str, default='runs/segmentation',
                        help='Output directory')
    parser.add_argument('--resume', type=str, default=None,
                        help='Resume from checkpoint')
    parser.add_argument('--save_every', type=int, default=10,
                        help='Save checkpoint every N epochs')
    
    args = parser.parse_args()
    
    print("\n" + "="*60)
    print("CITYSCAPES SEMANTIC SEGMENTATION - TRAINING")
    print("="*60)
    
    # Check GPU
    device = check_gpu()
    
    # Show model info
    get_model_info()
    
    print(f"\nConfiguration:")
    print(f"  Data: {args.data_dir}")
    print(f"  Model: {args.model}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Batch size: {args.batch}")
    print(f"  Learning rate: {args.lr}")
    print(f"  Crop size: {args.crop_h}x{args.crop_w}")
    print(f"  Mixed precision: {args.amp}")
    
    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(args.output) / f"{args.model}_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    
    # Save config
    config = vars(args)
    config['timestamp'] = timestamp
    config['device'] = device
    config['num_classes'] = NUM_CLASSES
    with open(run_dir / 'config.json', 'w') as f:
        json.dump(config, f, indent=2)
    
    # Create dataloaders
    print("\nLoading dataset...")
    train_loader, val_loader = get_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch,
        crop_size=(args.crop_h, args.crop_w),
        num_workers=args.workers,
        fast=True
    )
    
    # Create model
    print(f"\nCreating model: {args.model}")
    model = get_model(args.model, num_classes=NUM_CLASSES, pretrained=True)
    model = model.to(device)
    
    params = count_parameters(model)
    print(f"Trainable parameters: {params:,}")
    
    # Loss function
    criterion = CombinedLoss(
        num_classes=NUM_CLASSES,
        ce_weight=0.5,
        dice_weight=0.5,
        ignore_index=IGNORE_INDEX
    )
    
    # Optimizer
    optimizer = optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=0.9,
        weight_decay=1e-4
    )
    
    # Learning rate scheduler (polynomial decay)
    total_steps = len(train_loader) * args.epochs
    scheduler = PolynomialLR(optimizer, total_iters=total_steps, power=0.9)
    
    # Mixed precision scaler
    scaler = GradScaler(enabled=args.amp)
    
    # Resume from checkpoint
    start_epoch = 0
    best_miou = 0
    
    if args.resume:
        print(f"\nResuming from: {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint.get('epoch', 0)
        best_miou = checkpoint.get('best_miou', 0)
        print(f"Resumed from epoch {start_epoch}, best mIoU: {best_miou:.4f}")
    
    # TensorBoard
    writer = SummaryWriter(run_dir / 'tensorboard')
    
    print(f"\nStarting training...")
    print(f"Run directory: {run_dir}")
    print(f"TensorBoard: tensorboard --logdir {run_dir / 'tensorboard'}")
    print("\n" + "="*60 + "\n")
    
    # Training loop
    for epoch in range(start_epoch, args.epochs):
        # Train
        train_metrics = train_epoch(
            model, train_loader, criterion, optimizer, scaler, scheduler,
            device, epoch + 1, use_amp=args.amp
        )
        
        # Validate
        val_metrics = validate(model, val_loader, criterion, device, use_amp=args.amp)
        
        # Log to TensorBoard
        writer.add_scalar('Loss/train', train_metrics['loss'], epoch)
        writer.add_scalar('Loss/val', val_metrics['loss'], epoch)
        writer.add_scalar('mIoU/train', train_metrics['miou'], epoch)
        writer.add_scalar('mIoU/val', val_metrics['miou'], epoch)
        writer.add_scalar('Accuracy/val', val_metrics['accuracy'], epoch)
        writer.add_scalar('LR', optimizer.param_groups[0]['lr'], epoch)
        
        # Log per-class IoU
        for i, iou in enumerate(val_metrics['iou_per_class']):
            if i < len(CLASS_NAMES):
                writer.add_scalar(f'IoU/{CLASS_NAMES[i]}', iou, epoch)
        
        # Print epoch summary
        print(f"\nEpoch {epoch + 1}/{args.epochs}")
        print(f"  Train Loss: {train_metrics['loss']:.4f}, mIoU: {train_metrics['miou']:.4f}")
        print(f"  Val   Loss: {val_metrics['loss']:.4f}, mIoU: {val_metrics['miou']:.4f}, Acc: {val_metrics['accuracy']:.4f}")
        
        # Save best model
        if val_metrics['miou'] > best_miou:
            best_miou = val_metrics['miou']
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_miou': best_miou,
                'config': config,
            }, run_dir / 'best.pth')
            print(f"  ★ New best model saved! mIoU: {best_miou:.4f}")
        
        # Save periodic checkpoint
        if (epoch + 1) % args.save_every == 0:
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_miou': best_miou,
                'config': config,
            }, run_dir / f'checkpoint_epoch_{epoch + 1}.pth')
    
    # Save final model
    torch.save({
        'epoch': args.epochs,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'best_miou': best_miou,
        'config': config,
    }, run_dir / 'final.pth')
    
    writer.close()
    
    print("\n" + "="*60)
    print("TRAINING COMPLETE!")
    print("="*60)
    print(f"\nBest validation mIoU: {best_miou:.4f}")
    print(f"\nSaved models:")
    print(f"  Best:  {run_dir / 'best.pth'}")
    print(f"  Final: {run_dir / 'final.pth'}")


# Import F for loss functions
import torch.nn.functional as F


if __name__ == '__main__':
    main()
