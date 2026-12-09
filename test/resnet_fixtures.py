"""A downscaled ResNet pair + synthetic ImageNet tree, for running the real
ResNet stage scripts end to end without the cluster's data or pretrained
weights.

:class:`TinyResNet` exposes the same stage attributes
(``conv1/bn1/act1/maxpool/layer1..4/global_pool/fc``) that
``extract_token_acts``/``run_stages`` index by name, at a resolution small
enough to make every pipeline stage run in seconds. Its 1000-way head keeps
``GARBAGE_TRUCK_IDX`` and friends meaningful as array indices even though the
weights are untrained noise.
"""

import hashlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

INPUT_SIZE = 64
NUM_CLASSES = 1000
CHANNELS = (4, 8, 16, 32, 64)  # conv1, layer1, layer2, layer3, layer4


class TinyResNet(nn.Module):
    """A 5-stage conv stack standing in for timm's resnet18, at 64x64 input.

    Token grids at each cut layer (32x32 input after conv1+maxpool):
    layer2 8x8=64, layer3 4x4=16, layer4 2x2=4 -- every one a perfect square,
    which ``token_grid_hw`` requires.
    """

    def __init__(self, seed: int) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        c0, c1, c2, c3, c4 = CHANNELS

        self.conv1 = nn.Conv2d(3, c0, kernel_size=3, stride=2, padding=1)
        self.bn1 = nn.BatchNorm2d(c0)
        self.act1 = nn.ReLU()
        self.maxpool = nn.MaxPool2d(2)
        self.layer1 = self._block(c0, c1, stride=1)
        self.layer2 = self._block(c1, c2, stride=2)
        self.layer3 = self._block(c2, c3, stride=2)
        self.layer4 = self._block(c3, c4, stride=2)
        self.global_pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.fc = nn.Linear(c4, NUM_CLASSES)

        # He-initialized convs and BatchNorm statistics estimated on a seeded
        # batch, like a trained ResNet's, keep every ReLU channel alive: dead
        # channels make the activations rank-deficient and the maps non-unique.
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu", generator=gen)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            if isinstance(m, nn.BatchNorm2d):
                m.momentum = None  # cumulative average over the calibration batch
        with torch.no_grad():
            self(torch.rand(64, 3, INPUT_SIZE, INPUT_SIZE, generator=gen))
        self.eval()

    @staticmethod
    def _block(c_in: int, c_out: int, stride: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(c_in, c_out, kernel_size=3, stride=stride, padding=1),
            nn.BatchNorm2d(c_out),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act1(self.bn1(self.conv1(x)))
        x = self.maxpool(x)
        for layer in (self.layer1, self.layer2, self.layer3, self.layer4):
            x = layer(x)
        return self.fc(self.global_pool(x))


def make_tiny_transform(input_size: int = INPUT_SIZE):
    """A ``Resize`` then ``CenterCrop`` then ``ToTensor`` compose, matching the
    shape ``transform_resize_crop``/``transform_input_size`` expect from a
    timm eval transform (both read ``transform.transforms``).
    """
    from torchvision import transforms

    return transforms.Compose(
        [
            transforms.Resize(input_size),
            transforms.CenterCrop(input_size),
            transforms.ToTensor(),
        ]
    )


def tiny_load_resnet(name: str, device: torch.device, input_size: int = INPUT_SIZE):
    """Drop-in for ``mthesis.models.vision_models.resnet.load_resnet``.

    One fixed seed per model *name*, so a source/target pair gets distinct
    (but reproducible) weights, same as two different timm checkpoints would.
    ``hash()`` is salted per-process, so the seed comes from a plain digest.
    """
    seed = int(hashlib.sha256(name.encode()).hexdigest()[:8], 16)
    model = TinyResNet(seed=seed).to(device).eval()
    return model, make_tiny_transform(input_size)


def pattern_image(path: Path, seed: int, size: int = 96) -> None:
    """Deterministic RGB JPEG of smooth random waves, bigger than the crop so
    the watermark's placement geometry has room to work.

    Pixel noise averages out under resizing and leaves every image looking
    alike to the model; waves of varying frequency, phase and colour keep the
    activations diverse.
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size] / size
    waves = [
        sum(
            rng.uniform(0.2, 1.0)
            * np.sin(
                2 * np.pi * (rng.uniform(0.5, 4.0) * xx + rng.uniform(0.5, 4.0) * yy)
                + rng.uniform(0, 2 * np.pi)
            )
            for _ in range(3)
        )
        for _ in range(3)
    ]
    rgb = np.stack(waves, axis=-1)
    rgb = (rgb - rgb.min()) / np.ptp(rgb)
    arr = (255 * rgb).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="RGB").save(path)


def make_watermark(path: Path, size: int = 32) -> None:
    """A small RGBA watermark: opaque red square on a transparent ground."""
    arr = np.zeros((size, size, 4), dtype=np.uint8)
    arr[..., 0] = 220
    arr[..., 3] = 255
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="RGBA").save(path)


class SyntheticImagenet:
    """Synthetic replacement for the cluster's ImageNet mirror + CV folder.

    Directory layout mirrors what the ResNet stages expect: a flat CV
    (garbage-truck) folder, one val subfolder per truck-confusion class and a
    few multiclass train folders for the A fit.
    """

    def __init__(self, root: Path) -> None:
        self.root = root
        self.watermark_path = root / "watermark.png"
        self.cv_train_dir = root / "cv_train"
        self.imagenet_train_dir = root / "imagenet_train"
        self.imagenet_val_dir = root / "imagenet_val"

    def build(self) -> None:
        make_watermark(self.watermark_path)

        # CV (garbage-truck) train images: enough that a 60/20/20 split
        # leaves >=2 images in every fold.
        for i in range(10):
            pattern_image(self.cv_train_dir / f"cv_{i}.jpg", seed=100 + i)

        # A-fit multiclass train images: enough tokens that the fit is
        # well-posed (n >> activation width).
        for cls in range(4):
            for i in range(6):
                pattern_image(
                    self.imagenet_train_dir / f"class_{cls}" / f"img_{i}.jpg",
                    seed=200 + 10 * cls + i,
                )

        # Val images for every truck-confusion class the steering sweep uses.
        from mthesis.models.vision_models.resnet import TRUCK_CLASSES_WNID

        for cls_idx, (_idx, wnid) in enumerate(TRUCK_CLASSES_WNID.values()):
            for i in range(2):
                pattern_image(
                    self.imagenet_val_dir / wnid / f"val_{i}.jpg",
                    seed=300 + 10 * cls_idx + i,
                )
