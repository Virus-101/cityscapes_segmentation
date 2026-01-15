"""
Semantic Segmentation Models
============================
Various semantic segmentation architectures for Cityscapes.
Optimized for RTX 4050 (6GB VRAM).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp
import timm


class UNetSegmentation(nn.Module):
    """
    U-Net architecture for semantic segmentation.
    Good balance of speed and accuracy.
    """
    
    def __init__(
        self,
        encoder_name: str = 'resnet18',
        encoder_weights: str = 'imagenet',
        num_classes: int = 19,
        in_channels: int = 3
    ):
        super().__init__()
        
        self.model = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=num_classes,
            activation=None,
        )
        
        self.num_classes = num_classes
    
    def forward(self, x):
        return self.model(x)
    
    def predict(self, x):
        logits = self.forward(x)
        return torch.argmax(logits, dim=1)


class DeepLabV3Plus(nn.Module):
    """
    DeepLabV3+ architecture with ASPP.
    Better for capturing multi-scale features.
    """
    
    def __init__(
        self,
        encoder_name: str = 'resnet18',
        encoder_weights: str = 'imagenet',
        num_classes: int = 19
    ):
        super().__init__()
        
        self.model = smp.DeepLabV3Plus(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            classes=num_classes,
            activation=None,
        )
        
        self.num_classes = num_classes
    
    def forward(self, x):
        return self.model(x)
    
    def predict(self, x):
        logits = self.forward(x)
        return torch.argmax(logits, dim=1)


class PSPNet(nn.Module):
    """
    Pyramid Scene Parsing Network.
    Good for scene understanding with global context.
    """
    
    def __init__(
        self,
        encoder_name: str = 'resnet18',
        encoder_weights: str = 'imagenet',
        num_classes: int = 19
    ):
        super().__init__()
        
        self.model = smp.PSPNet(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            classes=num_classes,
            activation=None,
        )
        
        self.num_classes = num_classes
    
    def forward(self, x):
        return self.model(x)
    
    def predict(self, x):
        logits = self.forward(x)
        return torch.argmax(logits, dim=1)


class FPN(nn.Module):
    """
    Feature Pyramid Network for segmentation.
    Lightweight and fast.
    """
    
    def __init__(
        self,
        encoder_name: str = 'resnet18',
        encoder_weights: str = 'imagenet',
        num_classes: int = 19
    ):
        super().__init__()
        
        self.model = smp.FPN(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            classes=num_classes,
            activation=None,
        )
        
        self.num_classes = num_classes
    
    def forward(self, x):
        return self.model(x)
    
    def predict(self, x):
        logits = self.forward(x)
        return torch.argmax(logits, dim=1)


class BiSeNetV2(nn.Module):
    """
    Bilateral Segmentation Network V2.
    Designed for real-time segmentation.
    """
    
    def __init__(self, num_classes: int = 19):
        super().__init__()
        
        # Detail branch (high resolution, low-level features)
        self.detail_branch = nn.Sequential(
            self._make_conv(3, 64, 3, 2, 1),
            self._make_conv(64, 64, 3, 1, 1),
            self._make_conv(64, 64, 3, 2, 1),
            self._make_conv(64, 64, 3, 1, 1),
            self._make_conv(64, 64, 3, 1, 1),
            self._make_conv(64, 128, 3, 2, 1),
            self._make_conv(128, 128, 3, 1, 1),
            self._make_conv(128, 128, 3, 1, 1),
        )
        
        # Semantic branch (low resolution, high-level features)
        self.semantic_branch = nn.Sequential(
            self._make_conv(3, 16, 3, 2, 1),
            self._make_conv(16, 32, 3, 2, 1),
            self._make_conv(32, 64, 3, 2, 1),
            self._make_conv(64, 128, 3, 2, 1),
            self._make_conv(128, 128, 3, 1, 1),
        )
        
        # Aggregation
        self.aggregation = nn.Sequential(
            self._make_conv(256, 256, 3, 1, 1),
            self._make_conv(256, 128, 3, 1, 1),
        )
        
        # Segmentation head
        self.seg_head = nn.Sequential(
            nn.Conv2d(128, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, num_classes, 1),
        )
        
        self.num_classes = num_classes
    
    def _make_conv(self, in_ch, out_ch, kernel, stride, padding):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel, stride, padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
    
    def forward(self, x):
        h, w = x.shape[2:]
        
        # Detail branch
        detail = self.detail_branch(x)
        
        # Semantic branch
        semantic = self.semantic_branch(x)
        
        # Upsample semantic to match detail
        semantic = F.interpolate(semantic, size=detail.shape[2:], mode='bilinear', align_corners=False)
        
        # Aggregate
        fused = torch.cat([detail, semantic], dim=1)
        fused = self.aggregation(fused)
        
        # Segment
        out = self.seg_head(fused)
        
        # Upsample to original size
        out = F.interpolate(out, size=(h, w), mode='bilinear', align_corners=False)
        
        return out
    
    def predict(self, x):
        logits = self.forward(x)
        return torch.argmax(logits, dim=1)


class EfficientSegmentation(nn.Module):
    """
    Efficient segmentation using EfficientNet backbone.
    Good accuracy with reasonable memory usage.
    """
    
    def __init__(
        self,
        backbone: str = 'efficientnet-b0',
        num_classes: int = 19,
        pretrained: bool = True
    ):
        super().__init__()
        
        self.model = smp.Unet(
            encoder_name=backbone,
            encoder_weights='imagenet' if pretrained else None,
            classes=num_classes,
            activation=None,
        )
        
        self.num_classes = num_classes
    
    def forward(self, x):
        return self.model(x)
    
    def predict(self, x):
        logits = self.forward(x)
        return torch.argmax(logits, dim=1)


def get_model(
    model_name: str = 'unet_resnet18',
    num_classes: int = 19,
    pretrained: bool = True
) -> nn.Module:
    """
    Factory function to create segmentation models.
    
    Args:
        model_name: Model architecture name
        num_classes: Number of output classes
        pretrained: Use pretrained weights
    
    Returns:
        Segmentation model
    
    Available models (sorted by VRAM usage):
        - bisenetv2: ~1.5GB VRAM (fastest, real-time)
        - fpn_resnet18: ~2GB VRAM
        - unet_resnet18: ~2GB VRAM (recommended for RTX 4050)
        - pspnet_resnet18: ~2.5GB VRAM
        - deeplabv3_resnet18: ~2.5GB VRAM
        - unet_resnet34: ~3GB VRAM
        - deeplabv3_resnet34: ~3.5GB VRAM
        - efficientnet_b0: ~2.5GB VRAM
    """
    weights = 'imagenet' if pretrained else None
    
    models = {
        # Lightweight models
        'bisenetv2': lambda: BiSeNetV2(num_classes),
        'fpn_resnet18': lambda: FPN('resnet18', weights, num_classes),
        
        # Standard models
        'unet_resnet18': lambda: UNetSegmentation('resnet18', weights, num_classes),
        'unet_resnet34': lambda: UNetSegmentation('resnet34', weights, num_classes),
        'unet_resnet50': lambda: UNetSegmentation('resnet50', weights, num_classes),
        
        # DeepLab variants
        'deeplabv3_resnet18': lambda: DeepLabV3Plus('resnet18', weights, num_classes),
        'deeplabv3_resnet34': lambda: DeepLabV3Plus('resnet34', weights, num_classes),
        'deeplabv3_resnet50': lambda: DeepLabV3Plus('resnet50', weights, num_classes),
        
        # PSPNet variants
        'pspnet_resnet18': lambda: PSPNet('resnet18', weights, num_classes),
        'pspnet_resnet34': lambda: PSPNet('resnet34', weights, num_classes),
        
        # EfficientNet variants
        'efficientnet_b0': lambda: EfficientSegmentation('efficientnet-b0', num_classes, pretrained),
        'efficientnet_b1': lambda: EfficientSegmentation('efficientnet-b1', num_classes, pretrained),
    }
    
    if model_name not in models:
        available = ', '.join(models.keys())
        raise ValueError(f"Unknown model: {model_name}. Available: {available}")
    
    return models[model_name]()


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters in a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == '__main__':
    # Test models
    print("Testing segmentation models...\n")
    
    models_to_test = ['bisenetv2', 'unet_resnet18', 'deeplabv3_resnet18', 'fpn_resnet18']
    
    for name in models_to_test:
        model = get_model(name, num_classes=19, pretrained=False)
        params = count_parameters(model)
        
        # Test forward pass
        x = torch.randn(2, 3, 512, 512)
        with torch.no_grad():
            out = model(x)
        
        print(f"{name}:")
        print(f"  Parameters: {params:,}")
        print(f"  Input shape: {x.shape}")
        print(f"  Output shape: {out.shape}")
        print()
