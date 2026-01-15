"""
Cityscapes Dataset Preparation Script
=====================================
Prepares Cityscapes dataset for semantic segmentation training.

Usage:
    python prepare_cityscapes.py --data_dir /path/to/cityscapes

Expected input structure:
    cityscapes/
    ├── leftImg8bit/
    │   ├── train/
    │   │   ├── aachen/
    │   │   ├── bochum/
    │   │   └── ...
    │   ├── val/
    │   └── test/
    └── gtFine/
        ├── train/
        ├── val/
        └── test/

The script will:
1. Verify dataset structure
2. Create file lists for training
3. Analyze class distribution
4. Generate visualization samples
"""

import os
import argparse
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image
from tqdm import tqdm
import json


# Cityscapes class definitions
# 19 classes used for evaluation + ignore label
CITYSCAPES_CLASSES = {
    0: {'name': 'road', 'color': (128, 64, 128), 'train_id': 0},
    1: {'name': 'sidewalk', 'color': (244, 35, 232), 'train_id': 1},
    2: {'name': 'building', 'color': (70, 70, 70), 'train_id': 2},
    3: {'name': 'wall', 'color': (102, 102, 156), 'train_id': 3},
    4: {'name': 'fence', 'color': (190, 153, 153), 'train_id': 4},
    5: {'name': 'pole', 'color': (153, 153, 153), 'train_id': 5},
    6: {'name': 'traffic light', 'color': (250, 170, 30), 'train_id': 6},
    7: {'name': 'traffic sign', 'color': (220, 220, 0), 'train_id': 7},
    8: {'name': 'vegetation', 'color': (107, 142, 35), 'train_id': 8},
    9: {'name': 'terrain', 'color': (152, 251, 152), 'train_id': 9},
    10: {'name': 'sky', 'color': (70, 130, 180), 'train_id': 10},
    11: {'name': 'person', 'color': (220, 20, 60), 'train_id': 11},
    12: {'name': 'rider', 'color': (255, 0, 0), 'train_id': 12},
    13: {'name': 'car', 'color': (0, 0, 142), 'train_id': 13},
    14: {'name': 'truck', 'color': (0, 0, 70), 'train_id': 14},
    15: {'name': 'bus', 'color': (0, 60, 100), 'train_id': 15},
    16: {'name': 'train', 'color': (0, 80, 100), 'train_id': 16},
    17: {'name': 'motorcycle', 'color': (0, 0, 230), 'train_id': 17},
    18: {'name': 'bicycle', 'color': (119, 11, 32), 'train_id': 18},
}

# Original Cityscapes label IDs to train IDs mapping
LABEL_TO_TRAIN_ID = {
    7: 0,   # road
    8: 1,   # sidewalk
    11: 2,  # building
    12: 3,  # wall
    13: 4,  # fence
    17: 5,  # pole
    19: 6,  # traffic light
    20: 7,  # traffic sign
    21: 8,  # vegetation
    22: 9,  # terrain
    23: 10, # sky
    24: 11, # person
    25: 12, # rider
    26: 13, # car
    27: 14, # truck
    28: 15, # bus
    31: 16, # train
    32: 17, # motorcycle
    33: 18, # bicycle
    # All other labels map to 255 (ignore)
}

NUM_CLASSES = 19


def verify_structure(data_dir: Path) -> bool:
    """Verify Cityscapes dataset structure."""
    required_dirs = [
        'leftImg8bit/train',
        'leftImg8bit/val',
        'gtFine/train',
        'gtFine/val',
    ]
    
    missing = []
    for d in required_dirs:
        if not (data_dir / d).exists():
            missing.append(d)
    
    if missing:
        print("Missing directories:")
        for d in missing:
            print(f"  - {d}")
        return False
    
    return True


def get_file_pairs(data_dir: Path, split: str) -> list:
    """
    Get pairs of (image_path, label_path) for a split.
    
    Args:
        data_dir: Cityscapes root directory
        split: 'train', 'val', or 'test'
    
    Returns:
        List of (image_path, label_path) tuples
    """
    img_dir = data_dir / 'leftImg8bit' / split
    label_dir = data_dir / 'gtFine' / split
    
    pairs = []
    
    for city_dir in sorted(img_dir.iterdir()):
        if not city_dir.is_dir():
            continue
        
        city_name = city_dir.name
        
        for img_path in sorted(city_dir.glob('*_leftImg8bit.png')):
            # Construct label path
            # e.g., aachen_000000_000019_leftImg8bit.png -> aachen_000000_000019_gtFine_labelIds.png
            base_name = img_path.name.replace('_leftImg8bit.png', '')
            label_name = f"{base_name}_gtFine_labelIds.png"
            label_path = label_dir / city_name / label_name
            
            if label_path.exists():
                pairs.append((str(img_path), str(label_path)))
            else:
                # Try alternative label format
                label_name_alt = f"{base_name}_gtFine_labelTrainIds.png"
                label_path_alt = label_dir / city_name / label_name_alt
                if label_path_alt.exists():
                    pairs.append((str(img_path), str(label_path_alt)))
    
    return pairs


def create_file_lists(data_dir: Path, output_dir: Path):
    """Create file lists for training."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    for split in ['train', 'val']:
        pairs = get_file_pairs(data_dir, split)
        
        output_file = output_dir / f'{split}.txt'
        
        with open(output_file, 'w') as f:
            for img_path, label_path in pairs:
                f.write(f"{img_path},{label_path}\n")
        
        print(f"Created {output_file}: {len(pairs)} samples")


def analyze_class_distribution(data_dir: Path, split: str = 'train', num_samples: int = 100):
    """
    Analyze class distribution in the dataset.
    
    Args:
        data_dir: Cityscapes root directory
        split: Split to analyze
        num_samples: Number of samples to analyze (for speed)
    """
    pairs = get_file_pairs(data_dir, split)
    
    # Sample if too many
    if len(pairs) > num_samples:
        import random
        random.seed(42)
        pairs = random.sample(pairs, num_samples)
    
    print(f"\nAnalyzing class distribution ({len(pairs)} samples)...")
    
    class_pixels = Counter()
    total_pixels = 0
    
    for img_path, label_path in tqdm(pairs):
        label = np.array(Image.open(label_path))
        
        # Convert to train IDs
        train_label = np.full_like(label, 255)
        for orig_id, train_id in LABEL_TO_TRAIN_ID.items():
            train_label[label == orig_id] = train_id
        
        # Count pixels per class
        unique, counts = np.unique(train_label, return_counts=True)
        for class_id, count in zip(unique, counts):
            if class_id < NUM_CLASSES:
                class_pixels[class_id] += count
                total_pixels += count
    
    print("\nClass Distribution:")
    print("-" * 60)
    
    for class_id in range(NUM_CLASSES):
        class_info = CITYSCAPES_CLASSES[class_id]
        count = class_pixels[class_id]
        percentage = count / total_pixels * 100 if total_pixels > 0 else 0
        print(f"  {class_id:2d}. {class_info['name']:15s}: {count:12,} pixels ({percentage:5.2f}%)")


def convert_labels_to_train_ids(data_dir: Path, output_dir: Path = None):
    """
    Convert Cityscapes labels to train IDs (0-18) format.
    This is optional - can be done on-the-fly during training.
    
    Args:
        data_dir: Cityscapes root directory
        output_dir: Output directory for converted labels
    """
    if output_dir is None:
        output_dir = data_dir / 'gtFine_trainIds'
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    for split in ['train', 'val']:
        label_dir = data_dir / 'gtFine' / split
        out_split_dir = output_dir / split
        
        for city_dir in tqdm(list(label_dir.iterdir()), desc=f'Converting {split}'):
            if not city_dir.is_dir():
                continue
            
            out_city_dir = out_split_dir / city_dir.name
            out_city_dir.mkdir(parents=True, exist_ok=True)
            
            for label_path in city_dir.glob('*_gtFine_labelIds.png'):
                # Load original label
                label = np.array(Image.open(label_path))
                
                # Convert to train IDs
                train_label = np.full_like(label, 255, dtype=np.uint8)
                for orig_id, train_id in LABEL_TO_TRAIN_ID.items():
                    train_label[label == orig_id] = train_id
                
                # Save converted label
                out_name = label_path.name.replace('_labelIds.png', '_labelTrainIds.png')
                out_path = out_city_dir / out_name
                Image.fromarray(train_label).save(out_path)
    
    print(f"\nConverted labels saved to: {output_dir}")


def print_dataset_info():
    """Print dataset information."""
    print("\n" + "="*60)
    print("CITYSCAPES DATASET INFORMATION")
    print("="*60)
    
    print("\nDataset Statistics:")
    print("  - Train images: 2,975")
    print("  - Val images:   500")
    print("  - Test images:  1,525 (no public labels)")
    print("  - Resolution:   2048 x 1024")
    print("  - Classes:      19 (+ ignore)")
    
    print("\nClasses:")
    print("-" * 50)
    for class_id, info in CITYSCAPES_CLASSES.items():
        color_str = f"RGB{info['color']}"
        print(f"  {class_id:2d}. {info['name']:15s} | {color_str}")


def main():
    parser = argparse.ArgumentParser(description='Prepare Cityscapes dataset')
    parser.add_argument('--data_dir', type=str, required=True,
                        help='Path to Cityscapes dataset root')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='Output directory for file lists (default: data_dir/lists)')
    parser.add_argument('--convert_labels', action='store_true',
                        help='Convert labels to train IDs (optional)')
    parser.add_argument('--analyze', action='store_true',
                        help='Analyze class distribution')
    args = parser.parse_args()
    
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir) if args.output_dir else data_dir / 'lists'
    
    print("="*60)
    print("CITYSCAPES DATASET PREPARATION")
    print("="*60)
    
    # Print dataset info
    print_dataset_info()
    
    # Verify structure
    print("\nVerifying dataset structure...")
    if not verify_structure(data_dir):
        print("\nError: Invalid dataset structure!")
        print("\nPlease download from: https://www.cityscapes-dataset.com/downloads/")
        print("Required files:")
        print("  - leftImg8bit_trainvaltest.zip (11GB)")
        print("  - gtFine_trainvaltest.zip (241MB)")
        return
    
    print("✓ Dataset structure verified")
    
    # Count files
    train_pairs = get_file_pairs(data_dir, 'train')
    val_pairs = get_file_pairs(data_dir, 'val')
    
    print(f"\nFound:")
    print(f"  - Train: {len(train_pairs)} image-label pairs")
    print(f"  - Val:   {len(val_pairs)} image-label pairs")
    
    # Create file lists
    print("\nCreating file lists...")
    create_file_lists(data_dir, output_dir)
    
    # Analyze class distribution
    if args.analyze:
        analyze_class_distribution(data_dir, 'train')
    
    # Convert labels (optional)
    if args.convert_labels:
        print("\nConverting labels to train IDs...")
        convert_labels_to_train_ids(data_dir)
    
    print("\n" + "="*60)
    print("PREPARATION COMPLETE!")
    print("="*60)
    print(f"\nFile lists saved to: {output_dir}")
    print("\nNext steps:")
    print("  1. Update data_dir in configs/cityscapes.yaml")
    print("  2. Run: python train.py --data_dir /path/to/cityscapes")


if __name__ == '__main__':
    main()
