"""CP 6: Truncated WideResNet-50-2 mid-level patch feature extractor (PatchCore Section 3.1)."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torchvision.models import Wide_ResNet50_2_Weights, wide_resnet50_2

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


def select_device(prefer_mps: bool = True) -> torch.device:
    """Pick CUDA or Apple Silicon MPS when available, falling back to CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if prefer_mps and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def preprocess_rgb_batch(images_rgb: list[np.ndarray] | np.ndarray) -> np.ndarray:
    """Convert uint8 RGB (N, 224, 224, 3) into ImageNet-normalized float32 (N, 3, 224, 224)."""
    arr = np.asarray(images_rgb, dtype=np.float32) / 255.0  # Shape: (N, 224, 224, 3) float32
    if arr.ndim == 3:
        arr = arr[None, ...]  # Shape: (1, 224, 224, 3) float32
    nchw = np.transpose(arr, (0, 3, 1, 2))  # Shape: (N, 3, 224, 224) float32
    return np.ascontiguousarray((nchw - IMAGENET_MEAN) / IMAGENET_STD, dtype=np.float32)


class PatchCoreExtractor(nn.Module):
    """Frozen WideResNet-50-2 truncated at layer2 + layer3 yielding (B, 784, 1536) patches."""

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        weights = Wide_ResNet50_2_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = wide_resnet50_2(weights=weights)

        self.stem = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
            backbone.layer1,
        )
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.local_pool = nn.AvgPool2d(kernel_size=3, stride=1, padding=1)

        self.eval()
        self.requires_grad_(False)

    def forward_maps(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return pooled layer2 (B, 512, 28, 28) and layer3 (B, 1024, 14, 14) feature maps."""
        h1 = self.stem(x)  # Shape: (B, 256, 56, 56) float32
        f2 = self.layer2(h1)  # Shape: (B, 512, 28, 28) float32
        f3 = self.layer3(f2)  # Shape: (B, 1024, 14, 14) float32
        return self.local_pool(f2), self.local_pool(f3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Extract locally-aware 1536-d patch embeddings across the 28x28 spatial grid."""
        p2, p3 = self.forward_maps(x)  # Shapes: (B, 512, 28, 28), (B, 1024, 14, 14)
        p3_up = nn.functional.interpolate(
            p3, size=(28, 28), mode="bilinear", align_corners=False
        )  # Shape: (B, 1024, 28, 28) float32
        cat = torch.cat([p2, p3_up], dim=1)  # Shape: (B, 1536, 28, 28) float32
        bsz = cat.shape[0]
        return cat.permute(0, 2, 3, 1).reshape(bsz, 784, 1536)  # Shape: (B, 784, 1536) float32


@torch.no_grad()
def extract_dataset_patches(
    images_rgb: list[np.ndarray],
    extractor: PatchCoreExtractor,
    device: torch.device,
    batch_size: int = 32,
) -> np.ndarray:
    """Batch-extract (N, 784, 1536) float32 patch features for a list of RGB images."""
    chunks: list[np.ndarray] = []
    for start in range(0, len(images_rgb), batch_size):
        batch_np = preprocess_rgb_batch(images_rgb[start : start + batch_size])  # (B,3,224,224)
        batch_t = torch.from_numpy(batch_np).to(device)
        patches = extractor(batch_t).cpu().numpy()  # Shape: (B, 784, 1536) float32
        chunks.append(patches.astype(np.float32, copy=False))
    return np.concatenate(chunks, axis=0)  # Shape: (N, 784, 1536) float32
