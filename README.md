# VMRD-Net for urban vegetation segmentation

This PyTorch implementation assigns each pixel to low vegetation, tree or background. It pairs a VMamba encoder with a standard ResNet50 encoder. With three output classes, this configuration has 61,570,920 parameters. No images or trained weights are included.

## How the model works

1. **NDVI attention (NAM).** The input channels must be near-infrared, red and green, in that order. The model computes `(NIR - R) / (NIR + R + 1e-6)`, combines this index with the three bands and produces a spatial attention map. It resizes this map and multiplies both stage-0 feature maps by `1 + attention` immediately before fusion. The deeper encoder stages operate on the original encoder features.
2. **Cross-branch attention fusion (CBAF).** At each of four scales, a descriptor from each branch produces channel weights for the other branch. A 1 × 1 convolution projects the concatenated features to 256 channels.
3. **ASPP and decoding.** At stride 32, ASPP combines a 1 × 1 branch, three 3 × 3 branches with dilation rates 6, 12 and 18, and global pooling. The FPN decoder produces a tensor of shape `[batch, 3, 256, 256]`.

For 256 × 256 inputs, the deepest feature map is 8 × 8. With zero padding, the branches with dilation 12 and 18 sample only the center of each kernel inside this map. The configuration preserves these rates.

## Installation

Create an isolated Python environment and install a matching pair of PyTorch and torchvision builds for your platform. From the repository root, run

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The CPU checks used Python 3.12, PyTorch 2.2.2, torchvision 0.17.2, timm 1.0.25 and NumPy 1.26.4. They cover synthetic inputs only. The default PyTorch fallback requires no custom kernels. Compatible Triton and selective_scan_cuda installations can accelerate CUDA runs. The optional VMamba FLOP helper requires fvcore and CUDA.

## Prepare paired TIFF files

Use matching filename stems for images and masks. Both .tif and .tiff are supported. The image and mask must have the same spatial dimensions. Supply 8-bit TIFFs in **NIR, red, green** order for both splits. An ordinary visible RGB image lacks the near-infrared band required for NDVI. The loader scales the channels to [0, 1] and standardizes them using means (0.485, 0.456, 0.406) and standard deviations (0.229, 0.224, 0.225).

```text
data/
  train/
    images/tile_001.tif
    masks/tile_001.tif
  val/
    images/tile_002.tif
    masks/tile_002.tif
```

| ID | Class | RGB mask value |
|---:|---|---|
| 0 | Low vegetation | 0, 255, 255 |
| 1 | Tree | 0, 255, 0 |
| 2 | Background | 0, 0, 0 |

Convert source annotations to this palette before training. Other colors raise an error. Images are resized to 256 × 256. Masks use nearest-neighbor interpolation to preserve class IDs.

Training applies synchronized horizontal and vertical flips and a random rotation of 0, 90, 180 or 270 degrees. Each flip is sampled independently with probability 0.5. Color jitter affects only the image with probability 0.5. Validation uses deterministic resizing and the same normalization.

**Spectral interpretation.** NAM receives the standardized channels. The normalized difference is therefore computed after preprocessing and can fall outside the usual NDVI range. Training color jitter can also alter the relationship between the first two bands. Reproducing a physical NDVI computed from calibrated reflectance would require a different input pipeline.

## Train

```bash
python train.py --images data/train/images --masks data/train/masks --output runs/train --epochs 50 --batch-size 8 --lr 0.0001
```

The default loss is 0.3 × cross-entropy + 0.7 × soft Dice loss. The Dice term uses a smoothing constant of 1, sums over the batch and spatial axes, and averages over the three classes. The two nonnegative coefficients must sum to 1.

To select the alternative weighting of 0.7 for cross-entropy and 0.3 for Dice, use

```bash
python train.py --ce-weight 0.7 --dice-weight 0.3 --output runs/ce70_dice30
```

Training uses AdamW with weight decay 0.01, an initial learning rate of 0.0001 and cosine annealing over the specified number of epochs (50 by default). The scheduler steps after each epoch and targets a minimum learning rate of 0.000001. The CSV records the rate used during the epoch. Mixed precision is enabled on CUDA. Incomplete training batches are dropped. The global pooling branch uses batch normalization, so training requires a batch size of at least two. Validation supports single images. Use a separate output folder for each experiment to avoid replacing earlier logs or checkpoints.

The training log is written to `runs/train/logs/train_log.csv`. The `weights/` directory contains one checkpoint per epoch, the last checkpoint and the best checkpoints by **training** loss, mIoU, F1 and kappa. The files `best_loss.pth`, `best_miou.pth`, `best_f1.pth` and `best_kappa.pth` are saved independently. Checkpoints store both loss coefficients, the optimizer, scheduler and gradient scaler states and can consume substantial disk space. Validation runs separately.

## Validate

```bash
python val1.py --images data/val/images --masks data/val/masks --weights runs/train/weights/last.pth --output runs/val
```

For the alternative run, replace the weights path with `runs/ce70_dice30/weights/last.pth` and choose a separate validation output directory.

The evaluator accepts a state dictionary or a checkpoint with a `state_dict` entry. It removes a leading `module.` prefix and checks all keys and shapes by default. Use `--allow-partial` only for diagnostics. Use `--device cpu --workers 0` for a local CPU check. Both entry points support `--help`.

Validation writes color-coded `pred_*.tif` or `pred_*.tiff` masks and appends one row per run to `val_metrics.csv`. Use separate output folders to keep predictions from multiple runs. The confusion matrix uses reference labels as rows and predictions as columns. Precision, recall, IoU and F1 are computed from accumulated pixel counts and averaged equally across all three classes, including background. A zero denominator contributes zero. Metrics are fractions, not percentages.

## Source files

| File | Purpose |
|---|---|
| train.py | Training loop, logging and checkpoints |
| val1.py | Validation, prediction export and metrics |
| dataset.py | TIFF loading, paired augmentation, normalization and label conversion |
| metrics.py | Shared confusion matrix and class statistics |
| vmamba_resnet_seg.py | Dual encoder, NAM, CBAF, ASPP and FPN |
| resnet50.py | Standard ResNet50 backbone |
| vmamba.py | VMamba backbone and scan kernels |

## Attribution

The VMamba component is adapted from [MzeroMiko/VMamba](https://github.com/MzeroMiko/VMamba). See [the upstream MIT notice](LICENSES/VMamba.txt) for that component. The notice applies to VMamba only.
