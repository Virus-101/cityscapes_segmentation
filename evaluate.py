"""
Cityscapes Semantic Segmentation Evaluation Script
===================================================
Evaluate model on Cityscapes validation set with official metrics.

Usage:
    python evaluate.py --weights best.pth --data_dir /path/to/cityscapes
"""

import argparse
import json
import numpy as np
import torch
from pathlib import Path
import sys
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))

from models.segmentation_model import get_model
from utils.dataset import CityscapesDatasetFast, NUM_CLASSES, IGNORE_INDEX, CLASS_NAMES


def calculate_confusion_matrix(pred: np.ndarray, target: np.ndarray, num_classes: int, ignore_index: int = 255):
    """Calculate confusion matrix."""
    pred = pred.flatten()
    target = target.flatten()
    
    # Filter ignore pixels
    valid = target != ignore_index
    pred = pred[valid]
    target = target[valid]
    
    # Build confusion matrix
    conf_matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    
    for p, t in zip(pred, target):
        if t < num_classes and p < num_classes:
            conf_matrix[t, p] += 1
    
    return conf_matrix


def compute_metrics_from_confusion(conf_matrix: np.ndarray):
    """Compute metrics from confusion matrix."""
    # IoU per class
    intersection = np.diag(conf_matrix)
    union = conf_matrix.sum(axis=1) + conf_matrix.sum(axis=0) - intersection
    
    iou_per_class = intersection / (union + 1e-10)
    
    # Only consider classes that appear in ground truth
    valid_classes = conf_matrix.sum(axis=1) > 0
    miou = iou_per_class[valid_classes].mean()
    
    # Pixel accuracy
    accuracy = intersection.sum() / conf_matrix.sum()
    
    # Mean accuracy (per-class accuracy averaged)
    class_accuracy = intersection / (conf_matrix.sum(axis=1) + 1e-10)
    mean_accuracy = class_accuracy[valid_classes].mean()
    
    # Frequency weighted IoU
    freq = conf_matrix.sum(axis=1) / conf_matrix.sum()
    fwiou = (freq[valid_classes] * iou_per_class[valid_classes]).sum()
    
    return {
        'miou': miou,
        'accuracy': accuracy,
        'mean_accuracy': mean_accuracy,
        'fwiou': fwiou,
        'iou_per_class': iou_per_class,
        'valid_classes': valid_classes
    }


@torch.no_grad()
def evaluate(args):
    """Run evaluation."""
    print("="*60)
    print("CITYSCAPES SEMANTIC SEGMENTATION - EVALUATION")
    print("="*60)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    
    # Load model
    print(f"\nLoading model: {args.weights}")
    checkpoint = torch.load(args.weights, map_location=device)
    
    config = checkpoint.get('config', {})
    model_name = config.get('model', args.model)
    
    model = get_model(model_name, num_classes=NUM_CLASSES, pretrained=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    print(f"Model: {model_name}")
    print(f"Training best mIoU: {checkpoint.get('best_miou', 'N/A')}")
    
    # Load dataset
    print(f"\nLoading validation data...")
    dataset = CityscapesDatasetFast(
        data_dir=args.data_dir,
        split='val',
        img_size=(args.img_h, args.img_w),
        augment=False
    )
    
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=args.batch, shuffle=False, num_workers=4
    )
    
    # Evaluate
    print(f"\nRunning evaluation on {len(dataset)} samples...")
    
    # Initialize confusion matrix
    conf_matrix = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    
    for batch in tqdm(loader):
        images = batch['image'].to(device)
        masks = batch['mask'].numpy()
        
        # Predict
        outputs = model(images)
        preds = torch.argmax(outputs, dim=1).cpu().numpy()
        
        # Update confusion matrix
        for pred, target in zip(preds, masks):
            conf_matrix += calculate_confusion_matrix(pred, target, NUM_CLASSES, IGNORE_INDEX)
    
    # Compute metrics
    metrics = compute_metrics_from_confusion(conf_matrix)
    
    # Print results
    print("\n" + "="*60)
    print("EVALUATION RESULTS")
    print("="*60)
    
    print(f"\nOverall Metrics:")
    print(f"  mIoU:           {metrics['miou']:.4f}")
    print(f"  Pixel Accuracy: {metrics['accuracy']:.4f}")
    print(f"  Mean Accuracy:  {metrics['mean_accuracy']:.4f}")
    print(f"  FW IoU:         {metrics['fwiou']:.4f}")
    
    print(f"\nPer-Class IoU:")
    print("-" * 50)
    
    for i, (name, iou, valid) in enumerate(zip(CLASS_NAMES, metrics['iou_per_class'], metrics['valid_classes'])):
        if valid:
            print(f"  {i:2d}. {name:15s}: {iou:.4f}")
        else:
            print(f"  {i:2d}. {name:15s}: N/A (not in val set)")
    
    print("="*60)
    
    # Save results
    results = {
        'model': model_name,
        'weights': str(args.weights),
        'miou': float(metrics['miou']),
        'accuracy': float(metrics['accuracy']),
        'mean_accuracy': float(metrics['mean_accuracy']),
        'fwiou': float(metrics['fwiou']),
        'per_class_iou': {
            CLASS_NAMES[i]: float(iou) for i, iou in enumerate(metrics['iou_per_class'])
            if metrics['valid_classes'][i]
        }
    }
    
    output_path = Path(args.output) / 'evaluation_results.json'
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to: {output_path}")
    
    # Save confusion matrix
    np.save(output_path.parent / 'confusion_matrix.npy', conf_matrix)
    print(f"Confusion matrix saved to: {output_path.parent / 'confusion_matrix.npy'}")


def main():
    parser = argparse.ArgumentParser(
        description='Evaluate semantic segmentation on Cityscapes',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument('--weights', type=str, required=True,
                        help='Path to model weights')
    parser.add_argument('--data_dir', type=str, required=True,
                        help='Path to Cityscapes dataset')
    parser.add_argument('--model', type=str, default='unet_resnet18',
                        help='Model architecture (if not in checkpoint)')
    parser.add_argument('--img_h', type=int, default=512,
                        help='Input height')
    parser.add_argument('--img_w', type=int, default=512,
                        help='Input width')
    parser.add_argument('--batch', type=int, default=4,
                        help='Batch size')
    parser.add_argument('--output', type=str, default='runs/eval',
                        help='Output directory')
    
    args = parser.parse_args()
    evaluate(args)


if __name__ == '__main__':
    main()
