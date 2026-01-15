"""
Cityscapes Dataset Class for PyTorch
=====================================
Custom dataset loader for Cityscapes semantic segmentation.
"""

import numpy as np
import cv2
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import albumentations as A
from albumentations.pytorch import ToTensorV2


# Cityscapes label mapping: original ID -> train ID (0-18)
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
}

# Class names
CLASS_NAMES = [
    'road', 'sidewalk', 'building', 'wall', 'fence', 'pole',
    'traffic light', 'traffic sign', 'vegetation', 'terrain',
    'sky', 'person', 'rider', 'car', 'truck', 'bus', 'train',
    'motorcycle', 'bicycle'
]

# Class colors for visualization (RGB)
CLASS_COLORS = np.array([
    [128, 64, 128],   # road
    [244, 35, 232],   # sidewalk
    [70, 70, 70],     # building
    [102, 102, 156],  # wall
    [190, 153, 153],  # fence
    [153, 153, 153],  # pole
    [250, 170, 30],   # traffic light
    [220, 220, 0],    # traffic sign
    [107, 142, 35],   # vegetation
    [152, 251, 152],  # terrain
    [70, 130, 180],   # sky
    [220, 20, 60],    # person
    [255, 0, 0],      # rider
    [0, 0, 142],      # car
    [0, 0, 70],       # truck
    [0, 60, 100],     # bus
    [0, 80, 100],     # train
    [0, 0, 230],      # motorcycle
    [119, 11, 32],    # bicycle
], dtype=np.uint8)

NUM_CLASSES = 19
IGNORE_INDEX = 255


class CityscapesDataset(Dataset):
    """
    Cityscapes Semantic Segmentation Dataset.
    
    Each sample contains:
        - Image: RGB image (1024 x 2048 original, resized for training)
        - Label: Semantic segmentation mask (19 classes + ignore)
    """
    
    def __init__(
        self,
        data_dir: str,
        split: str = 'train',
        crop_size: tuple = (512, 1024),
        augment: bool = True,
        use_train_ids: bool = True
    ):
        """
        Initialize Cityscapes dataset.
        
        Args:
            data_dir: Path to Cityscapes root directory
            split: 'train' or 'val'
            crop_size: (height, width) for random crops during training
            augment: Apply data augmentation
            use_train_ids: Convert labels to train IDs (0-18)
        """
        self.data_dir = Path(data_dir)
        self.split = split
        self.crop_size = crop_size
        self.augment = augment and split == 'train'
        self.use_train_ids = use_train_ids
        
        # Load file pairs
        self.samples = self._load_samples()
        
        # Setup transforms
        self.transform = self._get_transforms()
        
        print(f"Loaded {len(self.samples)} samples for {split}")
    
    def _load_samples(self) -> list:
        """Load image-label pairs from file list or directory."""
        samples = []
        
        # Try loading from file list first
        list_file = self.data_dir / 'lists' / f'{self.split}.txt'
        
        if list_file.exists():
            with open(list_file, 'r') as f:
                for line in f:
                    img_path, label_path = line.strip().split(',')
                    samples.append((img_path, label_path))
        else:
            # Scan directories
            img_dir = self.data_dir / 'leftImg8bit' / self.split
            label_dir = self.data_dir / 'gtFine' / self.split
            
            for city_dir in sorted(img_dir.iterdir()):
                if not city_dir.is_dir():
                    continue
                
                city_name = city_dir.name
                
                for img_path in sorted(city_dir.glob('*_leftImg8bit.png')):
                    base_name = img_path.name.replace('_leftImg8bit.png', '')
                    
                    # Check for train IDs label first
                    label_name = f"{base_name}_gtFine_labelTrainIds.png"
                    label_path = label_dir / city_name / label_name
                    
                    if not label_path.exists():
                        # Fall back to original label IDs
                        label_name = f"{base_name}_gtFine_labelIds.png"
                        label_path = label_dir / city_name / label_name
                    
                    if label_path.exists():
                        samples.append((str(img_path), str(label_path)))
        
        return samples
    
    def _get_transforms(self):
        """Get image and mask transforms."""
        if self.augment:
            return A.Compose([
                A.RandomCrop(height=self.crop_size[0], width=self.crop_size[1]),
                A.HorizontalFlip(p=0.5),
                A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.3),
                A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=20, p=0.3),
                A.GaussNoise(var_limit=(10, 50), p=0.1),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2(),
            ])
        else:
            # For validation: resize to fixed size
            return A.Compose([
                A.Resize(height=self.crop_size[0], width=self.crop_size[1]),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2(),
            ])
    
    def _convert_to_train_ids(self, label: np.ndarray) -> np.ndarray:
        """Convert original Cityscapes labels to train IDs (0-18)."""
        train_label = np.full_like(label, IGNORE_INDEX, dtype=np.uint8)
        
        for orig_id, train_id in LABEL_TO_TRAIN_ID.items():
            train_label[label == orig_id] = train_id
        
        return train_label
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> dict:
        """
        Get a single sample.
        
        Returns:
            Dictionary with:
                - image: Tensor (3, H, W)
                - mask: Tensor (H, W) with class indices
                - img_path: Image path string
        """
        img_path, label_path = self.samples[idx]
        
        # Load image
        image = cv2.imread(img_path)
        if image is None:
            raise ValueError(f"Could not load image: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Load label
        label = np.array(Image.open(label_path))
        
        # Convert to train IDs if needed
        if self.use_train_ids and 'labelTrainIds' not in label_path:
            label = self._convert_to_train_ids(label)
        
        # Apply transforms
        transformed = self.transform(image=image, mask=label)
        image = transformed['image']
        mask = transformed['mask'].long()
        
        return {
            'image': image,
            'mask': mask,
            'img_path': img_path,
        }


class CityscapesDatasetFast(Dataset):
    """
    Faster Cityscapes dataset with pre-resized images.
    Uses smaller crop sizes for RTX 4050.
    """
    
    def __init__(
        self,
        data_dir: str,
        split: str = 'train',
        img_size: tuple = (512, 512),
        augment: bool = True
    ):
        self.data_dir = Path(data_dir)
        self.split = split
        self.img_size = img_size
        self.augment = augment and split == 'train'
        
        self.samples = self._load_samples()
        self.transform = self._get_transforms()
        
        print(f"Loaded {len(self.samples)} samples for {split}")
    
    def _load_samples(self) -> list:
        samples = []
        img_dir = self.data_dir / 'leftImg8bit' / self.split
        label_dir = self.data_dir / 'gtFine' / self.split
        
        for city_dir in sorted(img_dir.iterdir()):
            if not city_dir.is_dir():
                continue
            
            city_name = city_dir.name
            
            for img_path in sorted(city_dir.glob('*_leftImg8bit.png')):
                base_name = img_path.name.replace('_leftImg8bit.png', '')
                
                # Check for different label formats
                for label_suffix in ['_gtFine_labelTrainIds.png', '_gtFine_labelIds.png']:
                    label_path = label_dir / city_name / f"{base_name}{label_suffix}"
                    if label_path.exists():
                        samples.append((str(img_path), str(label_path)))
                        break
        
        return samples
    
    def _get_transforms(self):
        if self.augment:
            return A.Compose([
                A.Resize(height=self.img_size[0], width=self.img_size[1]),
                A.HorizontalFlip(p=0.5),
                A.RandomBrightnessContrast(p=0.3),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2(),
            ])
        else:
            return A.Compose([
                A.Resize(height=self.img_size[0], width=self.img_size[1]),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2(),
            ])
    
    def _convert_to_train_ids(self, label: np.ndarray) -> np.ndarray:
        train_label = np.full_like(label, IGNORE_INDEX, dtype=np.uint8)
        for orig_id, train_id in LABEL_TO_TRAIN_ID.items():
            train_label[label == orig_id] = train_id
        return train_label
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> dict:
        img_path, label_path = self.samples[idx]
        
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        label = np.array(Image.open(label_path))
        
        if 'labelTrainIds' not in label_path:
            label = self._convert_to_train_ids(label)
        
        transformed = self.transform(image=image, mask=label)
        
        return {
            'image': transformed['image'],
            'mask': transformed['mask'].long(),
            'img_path': img_path,
        }


def get_dataloaders(
    data_dir: str,
    batch_size: int = 4,
    crop_size: tuple = (512, 512),
    num_workers: int = 4,
    fast: bool = True
):
    """
    Create train and validation dataloaders.
    
    Args:
        data_dir: Path to Cityscapes dataset
        batch_size: Batch size
        crop_size: Image crop size (height, width)
        num_workers: Number of data loading workers
        fast: Use fast dataset variant
    
    Returns:
        Tuple of (train_loader, val_loader)
    """
    DatasetClass = CityscapesDatasetFast if fast else CityscapesDataset
    
    train_dataset = DatasetClass(
        data_dir=data_dir,
        split='train',
        img_size=crop_size if fast else None,
        crop_size=crop_size if not fast else None,
        augment=True
    ) if fast else CityscapesDataset(
        data_dir=data_dir,
        split='train',
        crop_size=crop_size,
        augment=True
    )
    
    val_dataset = DatasetClass(
        data_dir=data_dir,
        split='val',
        img_size=crop_size if fast else None,
        crop_size=crop_size if not fast else None,
        augment=False
    ) if fast else CityscapesDataset(
        data_dir=data_dir,
        split='val',
        crop_size=crop_size,
        augment=False
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    
    return train_loader, val_loader


def colorize_mask(mask: np.ndarray) -> np.ndarray:
    """
    Convert class indices to RGB colors for visualization.
    
    Args:
        mask: Segmentation mask with class indices (H, W)
    
    Returns:
        RGB image (H, W, 3)
    """
    h, w = mask.shape
    color_mask = np.zeros((h, w, 3), dtype=np.uint8)
    
    for class_id in range(NUM_CLASSES):
        color_mask[mask == class_id] = CLASS_COLORS[class_id]
    
    return color_mask


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, required=True)
    args = parser.parse_args()
    
    # Test dataset
    dataset = CityscapesDatasetFast(args.data_dir, split='train', img_size=(512, 512))
    
    sample = dataset[0]
    print(f"Image shape: {sample['image'].shape}")
    print(f"Mask shape: {sample['mask'].shape}")
    print(f"Unique classes: {torch.unique(sample['mask']).tolist()}")
