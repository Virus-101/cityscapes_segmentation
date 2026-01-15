# Cityscapes Semantic Segmentation

Complete semantic segmentation training pipeline for Cityscapes dataset, optimized for RTX 4050 (6GB VRAM).

## 📁 Project Structure

```
cityscapes_segmentation/
├── configs/
│   └── cityscapes.yaml            # Training configuration
├── models/
│   ├── __init__.py
│   └── segmentation_model.py      # Model architectures
├── scripts/
│   └── prepare_cityscapes.py      # Dataset preparation
├── utils/
│   ├── __init__.py
│   └── dataset.py                 # Dataset classes
├── train.py                       # Training script
├── inference.py                   # Inference script
├── evaluate.py                    # Evaluation script
├── requirements.txt               # Dependencies
└── README.md                      # This file
```

## 🚀 Quick Start

### Step 1: Install Dependencies

```bash
# Create conda environment
conda create -n cityscapes python=3.10 -y
conda activate cityscapes

# Install PyTorch with CUDA
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Install project dependencies
pip install -r requirements.txt
```

### Step 2: Download Cityscapes Dataset

1. **Register** at https://www.cityscapes-dataset.com/
2. **Wait for approval** (usually within 24 hours)
3. **Download** from https://www.cityscapes-dataset.com/downloads/:
   - `leftImg8bit_trainvaltest.zip` (11GB) - RGB images
   - `gtFine_trainvaltest.zip` (241MB) - Fine annotations

```bash
mkdir -p ~/datasets/cityscapes
cd ~/datasets/cityscapes

# Extract (after downloading)
unzip leftImg8bit_trainvaltest.zip
unzip gtFine_trainvaltest.zip
```

Expected structure:
```
cityscapes/
├── leftImg8bit/
│   ├── train/
│   │   ├── aachen/
│   │   ├── bochum/
│   │   └── ... (18 cities)
│   ├── val/
│   │   └── ... (3 cities)
│   └── test/
└── gtFine/
    ├── train/
    ├── val/
    └── test/
```

### Step 3: Prepare Dataset

```bash
python scripts/prepare_cityscapes.py --data_dir ~/datasets/cityscapes --analyze
```

### Step 4: Train

```bash
# Default training (U-Net with ResNet18)
python train.py --data_dir ~/datasets/cityscapes

# Custom settings
python train.py --data_dir ~/datasets/cityscapes --model deeplabv3_resnet18 --epochs 100 --batch 2
```

### Step 5: Monitor Training

```bash
tensorboard --logdir runs/segmentation
```

### Step 6: Evaluate

```bash
python evaluate.py --weights runs/segmentation/.../best.pth --data_dir ~/datasets/cityscapes
```

### Step 7: Run Inference

```bash
# On image
python inference.py --weights runs/segmentation/.../best.pth --source test_image.jpg

# On video
python inference.py --weights ... --source driving_video.mp4 --show

# Print class legend
python inference.py --weights ... --source image.jpg --legend
```

---

## 📊 Dataset Information

| Property | Value |
|----------|-------|
| Train Images | 2,975 |
| Val Images | 500 |
| Test Images | 1,525 (no public labels) |
| Resolution | 2048 × 1024 |
| Classes | 19 |

### Classes

| ID | Name | Color (RGB) | Description |
|----|------|-------------|-------------|
| 0 | road | (128, 64, 128) | Drivable road surface |
| 1 | sidewalk | (244, 35, 232) | Pedestrian sidewalk |
| 2 | building | (70, 70, 70) | Buildings |
| 3 | wall | (102, 102, 156) | Walls |
| 4 | fence | (190, 153, 153) | Fences |
| 5 | pole | (153, 153, 153) | Poles |
| 6 | traffic light | (250, 170, 30) | Traffic lights |
| 7 | traffic sign | (220, 220, 0) | Traffic signs |
| 8 | vegetation | (107, 142, 35) | Trees, bushes |
| 9 | terrain | (152, 251, 152) | Grass, soil |
| 10 | sky | (70, 130, 180) | Sky |
| 11 | person | (220, 20, 60) | Pedestrians |
| 12 | rider | (255, 0, 0) | Cyclists, motorcyclists |
| 13 | car | (0, 0, 142) | Cars |
| 14 | truck | (0, 0, 70) | Trucks |
| 15 | bus | (0, 60, 100) | Buses |
| 16 | train | (0, 80, 100) | Trains |
| 17 | motorcycle | (0, 0, 230) | Motorcycles |
| 18 | bicycle | (119, 11, 32) | Bicycles |

---

## 🤖 Available Models

| Model | Parameters | VRAM | Speed | mIoU (expected) |
|-------|------------|------|-------|-----------------|
| `bisenetv2` | ~3M | ~1.5GB | Fastest | ~65% |
| `fpn_resnet18` | ~13M | ~2GB | Fast | ~70% |
| `unet_resnet18` | ~14M | **~2GB** | Fast | ~72% |
| `pspnet_resnet18` | ~13M | ~2.5GB | Medium | ~73% |
| `deeplabv3_resnet18` | ~13M | ~2.5GB | Medium | ~74% |
| `unet_resnet34` | ~24M | ~3GB | Slow | ~75% |
| `efficientnet_b0` | ~11M | ~2.5GB | Medium | ~73% |

**Recommended for RTX 4050:** `unet_resnet18` (default)

---

## ⚙️ Training Options

```bash
python train.py --help

# Key options:
--data_dir       # Path to Cityscapes dataset
--model          # Model architecture
--epochs         # Number of epochs (default: 100)
--batch          # Batch size (default: 4)
--lr             # Learning rate (default: 0.01)
--crop_h         # Crop height (default: 512)
--crop_w         # Crop width (default: 512)
--amp            # Mixed precision (default: enabled)
--resume         # Resume from checkpoint
```

### Example Commands

```bash
# Quick test (10 epochs)
python train.py --data_dir ~/datasets/cityscapes --model bisenetv2 --epochs 10 --batch 8

# Standard training for RTX 4050
python train.py --data_dir ~/datasets/cityscapes --model unet_resnet18 --epochs 100 --batch 4

# Higher accuracy (needs more VRAM or smaller batch)
python train.py --data_dir ~/datasets/cityscapes --model deeplabv3_resnet34 --epochs 150 --batch 2

# Smaller crops for limited VRAM
python train.py --data_dir ~/datasets/cityscapes --crop_h 384 --crop_w 384 --batch 8

# Resume training
python train.py --data_dir ~/datasets/cityscapes --resume runs/segmentation/.../checkpoint_epoch_50.pth
```

---

## 📈 Expected Results

After training on Cityscapes with U-Net ResNet18:

| Metric | Expected Value |
|--------|---------------|
| mIoU | 0.68 - 0.75 |
| Pixel Accuracy | 0.92 - 0.95 |
| FW IoU | 0.85 - 0.90 |

Training time on RTX 4050:
- bisenetv2: ~10-15 hours
- unet_resnet18: ~15-20 hours
- deeplabv3_resnet18: ~20-30 hours

---

## 🔧 Troubleshooting

### Out of Memory (OOM)

```bash
# Reduce batch size
python train.py --batch 2

# Use smaller crops
python train.py --crop_h 384 --crop_w 384

# Use lighter model
python train.py --model bisenetv2

# Disable mixed precision (uses more VRAM but sometimes helps)
python train.py --no-amp
```

### Slow Training

```bash
# Increase workers
python train.py --workers 8

# Use faster model
python train.py --model bisenetv2
```

### Low mIoU

- Train longer (100+ epochs)
- Use larger crop size if VRAM allows
- Try DeepLabV3+ or PSPNet architectures
- Adjust learning rate

---

## 🚗 Autonomous Driving Integration

The segmentation output is useful for:

1. **Drivable Area Detection** - Classes 0 (road) and 1 (sidewalk)
2. **Obstacle Detection** - Classes 11-18 (person, rider, vehicles)
3. **Scene Understanding** - All 19 classes for planning

```python
# Example: Extract drivable area
from utils.dataset import NUM_CLASSES

def get_drivable_mask(segmentation):
    drivable = np.zeros_like(segmentation)
    drivable[segmentation == 0] = 255  # road
    drivable[segmentation == 1] = 128  # sidewalk
    return drivable

def get_obstacle_mask(segmentation):
    obstacle_classes = [11, 12, 13, 14, 15, 16, 17, 18]
    obstacles = np.isin(segmentation, obstacle_classes)
    return obstacles.astype(np.uint8) * 255
```

---

## 📤 Export for Deployment

```python
import torch
from models.segmentation_model import get_model

# Load model
model = get_model('unet_resnet18', num_classes=19, pretrained=False)
checkpoint = torch.load('best.pth')
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Export to ONNX
dummy = torch.randn(1, 3, 512, 512)
torch.onnx.export(
    model, dummy, 'segmentation.onnx',
    input_names=['input'],
    output_names=['output'],
    dynamic_axes={'input': {0: 'batch'}, 'output': {0: 'batch'}}
)
```

---

## 🔗 Resources

- [Cityscapes Dataset](https://www.cityscapes-dataset.com/)
- [Cityscapes Benchmark](https://www.cityscapes-dataset.com/benchmarks/)
- [Segmentation Models PyTorch](https://github.com/qubvel/segmentation_models.pytorch)

---

## 📝 Next Steps

After training segmentation, integrate with:
1. **Object Detection (BDD100K)** - Detect and classify objects
2. **Lane Detection (TuSimple)** - Detect lane markings
3. **3D Detection (nuScenes)** - 3D object localization
4. **Planning Module** - Combine all perception for path planning
5. **CARLA Simulation** - Test full pipeline

Check the main autonomous driving guide for integration instructions.
