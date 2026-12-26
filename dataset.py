import random
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode

CLASS_NAMES = ("Low vegetation", "Tree", "Background")
COLOR_MAP = {(0, 255, 255): 0, (0, 255, 0): 1, (0, 0, 0): 2}
PALETTE = np.array(list(COLOR_MAP), dtype=np.uint8)


def mask_to_tensor(mask_rgb):
    pixels = np.asarray(mask_rgb)
    if pixels.ndim != 3 or pixels.shape[-1] != 3:
        raise ValueError("Expected a three-channel RGB mask")
    labels = np.full(pixels.shape[:2], -1, dtype=np.int64)
    for color, index in COLOR_MAP.items():
        labels[np.all(pixels == color, axis=-1)] = index
    unknown = labels < 0
    if unknown.any():
        first = pixels[unknown][0].tolist()
        raise ValueError(
            f"Unexpected mask color {first}. Convert masks to the three-color palette first."
        )
    return torch.from_numpy(labels)


def decode_segmap(mask_tensor):
    if isinstance(mask_tensor, torch.Tensor):
        mask_tensor = mask_tensor.detach().cpu().numpy()
    mask = np.asarray(mask_tensor)
    if mask.ndim != 2 or not np.isin(mask, range(len(PALETTE))).all():
        raise ValueError("Expected a 2D mask with class IDs 0, 1 or 2")
    return Image.fromarray(PALETTE[mask.astype(np.int64)])


_MEAN = [0.485, 0.456, 0.406]
_STD = [0.229, 0.224, 0.225]


class SyncTransform:
    def __init__(self, size: int = 256):
        self.size = size
        self.normalize = transforms.Normalize(mean=_MEAN, std=_STD)
        self.color_jitter = transforms.ColorJitter(
            brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05
        )

    def __call__(self, image: Image.Image, mask: Image.Image):
        image = TF.resize(image, [self.size, self.size], interpolation=InterpolationMode.BILINEAR)
        mask = TF.resize(mask, [self.size, self.size], interpolation=InterpolationMode.NEAREST)

        if random.random() > 0.5:
            image = TF.hflip(image)
            mask = TF.hflip(mask)

        if random.random() > 0.5:
            image = TF.vflip(image)
            mask = TF.vflip(mask)

        angle = random.choice([0, 90, 180, 270])
        if angle != 0:
            image = TF.rotate(image, angle, interpolation=InterpolationMode.BILINEAR)
            mask = TF.rotate(mask, angle, interpolation=InterpolationMode.NEAREST)

        if random.random() > 0.5:
            image = self.color_jitter(image)

        image_tensor = TF.to_tensor(image)
        image_tensor = self.normalize(image_tensor)
        mask_tensor = mask_to_tensor(mask)

        return image_tensor, mask_tensor


class ValTransform:
    def __init__(self, size: int = 256):
        self.size = size
        self.normalize = transforms.Normalize(mean=_MEAN, std=_STD)

    def __call__(self, image: Image.Image, mask: Image.Image):
        image = TF.resize(image, [self.size, self.size], interpolation=InterpolationMode.BILINEAR)
        mask = TF.resize(mask, [self.size, self.size], interpolation=InterpolationMode.NEAREST)

        image_tensor = TF.to_tensor(image)
        image_tensor = self.normalize(image_tensor)
        mask_tensor = mask_to_tensor(mask)

        return image_tensor, mask_tensor


def _files(folder):
    files = {}
    for path in sorted(Path(folder).iterdir()):
        if path.is_file() and path.suffix.lower() in (".tif", ".tiff"):
            if path.stem in files:
                raise ValueError(f"Multiple TIFF files share the stem {path.stem} in {folder}")
            files[path.stem] = path.name
    if not files:
        raise ValueError(f"No TIFF files in {folder}")
    return files


class TiffSegmentationDataset(Dataset):
    def __init__(self, img_dir, mask_dir, transform=None):
        self.img_dir = Path(img_dir)
        self.mask_dir = Path(mask_dir)
        self.transform = transform if transform is not None else ValTransform()
        images, masks = _files(self.img_dir), _files(self.mask_dir)
        missing = images.keys() ^ masks.keys()
        if missing:
            raise ValueError(f"Unpaired image or mask stems: {sorted(missing)[:5]}")
        keys = sorted(images)
        self.images = [images[k] for k in keys]
        self.masks = [masks[k] for k in keys]

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        ip = self.img_dir / self.images[index]
        mp = self.mask_dir / self.masks[index]
        with Image.open(ip) as f:
            image = f.convert("RGB")
        with Image.open(mp) as f:
            mask = f.convert("RGB")
        if image.size != mask.size:
            raise ValueError(f"Image and mask sizes differ for {ip.name}")
        try:
            return self.transform(image, mask)
        except ValueError as error:
            raise ValueError(f"{mp.name}: {error}") from error
