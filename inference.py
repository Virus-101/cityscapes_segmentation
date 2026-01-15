"""
Semantic Segmentation Inference Script
======================================
Run inference on images, videos, or webcam.

Usage:
    python inference.py --weights best.pth --source image.jpg       # Single image
    python inference.py --weights best.pth --source images/         # Folder
    python inference.py --weights best.pth --source video.mp4       # Video
    python inference.py --weights best.pth --source 0               # Webcam
"""

import argparse
import cv2
import numpy as np
import torch
from pathlib import Path
import sys
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))

from models.segmentation_model import get_model
from utils.dataset import CLASS_COLORS, CLASS_NAMES, NUM_CLASSES


class SemanticSegmentor:
    """Semantic segmentation inference class."""
    
    def __init__(
        self,
        weights_path: str,
        model_name: str = None,
        device: str = 'cuda',
        img_size: tuple = (512, 512)
    ):
        """
        Initialize segmentor.
        
        Args:
            weights_path: Path to model weights
            model_name: Model architecture (auto-detected if None)
            device: Device to run on
            img_size: Input size (height, width)
        """
        self.device = device
        self.img_size = img_size
        
        # Load checkpoint
        checkpoint = torch.load(weights_path, map_location=device)
        
        # Get model name from config
        if model_name is None:
            config = checkpoint.get('config', {})
            model_name = config.get('model', 'unet_resnet18')
        
        # Create model
        self.model = get_model(model_name, num_classes=NUM_CLASSES, pretrained=False)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(device)
        self.model.eval()
        
        print(f"Loaded model: {model_name}")
        print(f"Best mIoU from training: {checkpoint.get('best_miou', 'N/A')}")
        
        # Normalization
        self.mean = np.array([0.485, 0.456, 0.406])
        self.std = np.array([0.229, 0.224, 0.225])
    
    def preprocess(self, image: np.ndarray) -> torch.Tensor:
        """Preprocess image for inference."""
        img = cv2.resize(image, (self.img_size[1], self.img_size[0]))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype(np.float32) / 255.0
        img = (img - self.mean) / self.std
        img = np.transpose(img, (2, 0, 1))
        return torch.from_numpy(img).float().unsqueeze(0).to(self.device)
    
    @torch.no_grad()
    def predict(self, image: np.ndarray) -> np.ndarray:
        """
        Predict segmentation mask.
        
        Args:
            image: Input BGR image
        
        Returns:
            Segmentation mask (H, W) with class indices
        """
        h, w = image.shape[:2]
        input_tensor = self.preprocess(image)
        output = self.model(input_tensor)
        pred = torch.argmax(output, dim=1)[0].cpu().numpy()
        mask = cv2.resize(pred.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        return mask
    
    def colorize(self, mask: np.ndarray) -> np.ndarray:
        """Convert mask to RGB visualization."""
        h, w = mask.shape
        color_mask = np.zeros((h, w, 3), dtype=np.uint8)
        
        for class_id in range(NUM_CLASSES):
            color_mask[mask == class_id] = CLASS_COLORS[class_id]
        
        return color_mask
    
    def visualize(self, image: np.ndarray, mask: np.ndarray, alpha: float = 0.5) -> np.ndarray:
        """
        Create visualization with overlay.
        
        Args:
            image: Original BGR image
            mask: Segmentation mask
            alpha: Overlay transparency
        
        Returns:
            Visualization image
        """
        color_mask = self.colorize(mask)
        color_mask_bgr = cv2.cvtColor(color_mask, cv2.COLOR_RGB2BGR)
        result = cv2.addWeighted(image, 1 - alpha, color_mask_bgr, alpha, 0)
        return result
    
    def get_drivable_area(self, mask: np.ndarray) -> np.ndarray:
        """
        Extract drivable area (road + sidewalk) from mask.
        
        Args:
            mask: Segmentation mask
        
        Returns:
            Binary mask of drivable area
        """
        drivable = np.zeros_like(mask, dtype=np.uint8)
        drivable[mask == 0] = 255  # road
        drivable[mask == 1] = 128  # sidewalk (less preferred)
        return drivable
    
    def get_obstacles(self, mask: np.ndarray) -> np.ndarray:
        """
        Extract obstacles (vehicles, pedestrians) from mask.
        
        Args:
            mask: Segmentation mask
        
        Returns:
            Binary mask of obstacles
        """
        obstacle_classes = [11, 12, 13, 14, 15, 16, 17, 18]  # person, rider, car, truck, bus, train, motorcycle, bicycle
        obstacles = np.zeros_like(mask, dtype=np.uint8)
        
        for cls in obstacle_classes:
            obstacles[mask == cls] = 255
        
        return obstacles


def process_image(segmentor: SemanticSegmentor, image_path: str, output_dir: str = None, show: bool = False):
    """Process a single image."""
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Could not load image: {image_path}")
        return
    
    # Predict
    mask = segmentor.predict(image)
    
    # Create visualizations
    color_mask = segmentor.colorize(mask)
    overlay = segmentor.visualize(image, mask)
    drivable = segmentor.get_drivable_area(mask)
    obstacles = segmentor.get_obstacles(mask)
    
    # Create output grid
    h, w = image.shape[:2]
    grid = np.zeros((h * 2, w * 2, 3), dtype=np.uint8)
    
    grid[:h, :w] = image
    grid[:h, w:] = overlay
    grid[h:, :w] = cv2.cvtColor(color_mask, cv2.COLOR_RGB2BGR)
    grid[h:, w:] = cv2.cvtColor(cv2.merge([drivable, obstacles, np.zeros_like(drivable)]), cv2.COLOR_RGB2BGR)
    
    # Add labels
    cv2.putText(grid, "Original", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.putText(grid, "Overlay", (w + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.putText(grid, "Segmentation", (10, h + 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.putText(grid, "Drivable (G) / Obstacles (R)", (w + 10, h + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    
    if output_dir:
        output_path = Path(output_dir) / f"seg_{Path(image_path).name}"
        cv2.imwrite(str(output_path), grid)
        print(f"Saved: {output_path}")
    
    if show:
        cv2.imshow('Semantic Segmentation', grid)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    
    return grid


def process_video(segmentor: SemanticSegmentor, video_path: str, output_path: str = None, show: bool = False):
    """Process a video file."""
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"Error: Could not open video: {video_path}")
        return
    
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"Video: {width}x{height} @ {fps}fps, {total_frames} frames")
    
    writer = None
    if output_path:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(output_path, fourcc, fps, (width * 2, height))
    
    pbar = tqdm(total=total_frames, desc="Processing video")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        mask = segmentor.predict(frame)
        overlay = segmentor.visualize(frame, mask)
        
        # Side by side
        result = np.hstack([frame, overlay])
        
        if writer:
            writer.write(result)
        
        if show:
            cv2.imshow('Semantic Segmentation', result)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        pbar.update(1)
    
    pbar.close()
    cap.release()
    
    if writer:
        writer.release()
        print(f"Saved: {output_path}")
    
    cv2.destroyAllWindows()


def process_webcam(segmentor: SemanticSegmentor, camera_id: int = 0):
    """Process webcam stream."""
    cap = cv2.VideoCapture(camera_id)
    
    if not cap.isOpened():
        print(f"Error: Could not open camera {camera_id}")
        return
    
    print("Starting webcam inference. Press 'q' to quit, 's' to save frame.")
    
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        mask = segmentor.predict(frame)
        overlay = segmentor.visualize(frame, mask)
        
        result = np.hstack([frame, overlay])
        
        cv2.putText(result, f"Frame: {frame_count}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        cv2.imshow('Semantic Segmentation', result)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            save_path = f"seg_frame_{frame_count}.jpg"
            cv2.imwrite(save_path, result)
            print(f"Saved: {save_path}")
        
        frame_count += 1
    
    cap.release()
    cv2.destroyAllWindows()


def print_legend():
    """Print class color legend."""
    print("\nClass Colors:")
    print("-" * 40)
    for i, (name, color) in enumerate(zip(CLASS_NAMES, CLASS_COLORS)):
        print(f"  {i:2d}. {name:15s} RGB{tuple(color)}")


def main():
    parser = argparse.ArgumentParser(
        description='Semantic Segmentation Inference',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument('--weights', type=str, required=True,
                        help='Path to model weights')
    parser.add_argument('--source', type=str, required=True,
                        help='Image/video path, folder, or webcam ID')
    parser.add_argument('--model', type=str, default=None,
                        help='Model architecture (auto-detected if not specified)')
    parser.add_argument('--img_h', type=int, default=512,
                        help='Input height')
    parser.add_argument('--img_w', type=int, default=512,
                        help='Input width')
    parser.add_argument('--output', type=str, default='runs/inference',
                        help='Output directory')
    parser.add_argument('--show', action='store_true',
                        help='Display results')
    parser.add_argument('--legend', action='store_true',
                        help='Print class legend')
    
    args = parser.parse_args()
    
    print("="*60)
    print("CITYSCAPES SEMANTIC SEGMENTATION - INFERENCE")
    print("="*60)
    
    if args.legend:
        print_legend()
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    
    segmentor = SemanticSegmentor(
        weights_path=args.weights,
        model_name=args.model,
        device=device,
        img_size=(args.img_h, args.img_w)
    )
    
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    source = args.source
    
    if source.isdigit():
        process_webcam(segmentor, int(source))
    elif source.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
        output_path = output_dir / f"output_{Path(source).name}"
        process_video(segmentor, source, str(output_path), args.show)
    elif Path(source).is_dir():
        image_files = list(Path(source).glob('*.jpg')) + list(Path(source).glob('*.png'))
        print(f"Found {len(image_files)} images")
        for img_path in tqdm(image_files):
            process_image(segmentor, str(img_path), str(output_dir), args.show)
    else:
        process_image(segmentor, source, str(output_dir), args.show)
    
    print(f"\nResults saved to: {output_dir}")


if __name__ == '__main__':
    main()
