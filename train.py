import argparse
import csv
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import CLASS_NAMES, SyncTransform, TiffSegmentationDataset
from metrics import SegMetrics
from vmamba_resnet_seg import build_vmamba_resnet_seg


class DiceLoss(nn.Module):
    def __init__(self, smooth: float = 1.0, ignore_index: int = 255):
        super().__init__()
        self.smooth = smooth
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        num_classes = logits.shape[1]

        probs = F.softmax(logits, dim=1)

        targets_one_hot = (
            F.one_hot(targets.clamp(0, num_classes - 1), num_classes).permute(0, 3, 1, 2).float()
        )

        valid_mask = (targets != self.ignore_index).unsqueeze(1).float()

        probs = probs * valid_mask
        targets_one_hot = targets_one_hot * valid_mask

        dims = (0, 2, 3)
        intersection = (probs * targets_one_hot).sum(dim=dims)
        cardinality = probs.sum(dim=dims) + targets_one_hot.sum(dim=dims)

        dice_per_class = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        return 1.0 - dice_per_class.mean()


class CombinedLoss(nn.Module):
    def __init__(
        self,
        num_classes: int,
        ignore_index: int = 255,
        dice_weight: float = 0.7,
        ce_weight: float = 0.3,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.dice_weight = dice_weight
        self.ce_weight = ce_weight
        self.dice = DiceLoss(smooth=1.0, ignore_index=ignore_index)
        self.ce = nn.CrossEntropyLoss(ignore_index=ignore_index)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor):
        if logits.shape[1] != self.num_classes:
            raise ValueError("Unexpected number of output channels")
        loss_dice = self.dice(logits, targets)
        loss_ce = self.ce(logits, targets)
        total = self.dice_weight * loss_dice + self.ce_weight * loss_ce
        return total, loss_dice, loss_ce


def init_csv(path: str, fieldnames: list):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()


def append_csv(path: str, row: dict):
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        writer.writerow(row)


def train(args):
    if args.batch_size < 2:
        raise ValueError(
            "ASPP global pooling uses BatchNorm. Set --batch-size to 2 or more for training."
        )
    device = torch.device(args.device)
    num_classes = len(CLASS_NAMES)
    ignore_index = 255
    batch_size = args.batch_size
    num_epochs = args.epochs
    learning_rate = args.lr
    train_img_dir = args.images
    train_mask_dir = args.masks
    weights_dir = args.output / "weights"
    logs_dir = args.output / "logs"
    weights_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    csv_path = logs_dir / "train_log.csv"
    csv_fields = [
        "epoch",
        "lr",
        "loss",
        "loss_dice",
        "loss_ce",
        "recall",
        "mIoU",
        "f1",
        "kappa",
        "recall_cls0",
        "recall_cls1",
        "recall_cls2",
        "iou_cls0",
        "iou_cls1",
        "iou_cls2",
        "f1_cls0",
        "f1_cls1",
        "f1_cls2",
    ]

    train_dataset = TiffSegmentationDataset(
        train_img_dir,
        train_mask_dir,
        transform=SyncTransform(size=256),
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=args.workers,
        drop_last=True,
    )
    if len(train_loader) == 0:
        raise ValueError(
            "At least one full batch is required. Reduce --batch-size or supply more images."
        )
    init_csv(csv_path, csv_fields)
    print(f"Training on {len(train_dataset)} images using {device}")
    print(f"Loss weights: CE={args.ce_weight:g}, Dice={args.dice_weight:g}")
    model = build_vmamba_resnet_seg(num_classes=num_classes, out_size=256).to(device)

    criterion = CombinedLoss(
        num_classes=num_classes,
        ignore_index=ignore_index,
        dice_weight=args.dice_weight,
        ce_weight=args.ce_weight,
    )

    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=num_epochs, eta_min=1e-6
    )

    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    metrics = SegMetrics(num_classes=num_classes, ignore_index=ignore_index)

    best_loss = float("inf")
    best_miou = -float("inf")
    best_f1 = -float("inf")
    best_kappa = -float("inf")

    for epoch in range(num_epochs):
        current_lr = optimizer.param_groups[0]["lr"]
        model.train()
        metrics.reset()
        running_loss = running_dice = running_ce = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")
        for images, masks in pbar:
            images = images.to(device)
            masks = masks.to(device)

            optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                outputs = model(images)
                loss, loss_dice, loss_ce = criterion(outputs, masks)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()
            running_dice += loss_dice.item()
            running_ce += loss_ce.item()

            metrics.update(outputs.detach(), masks)
            pbar.set_postfix(
                {
                    "Loss": f"{loss.item():.4f}",
                    "Dice": f"{loss_dice.item():.4f}",
                    "CE": f"{loss_ce.item():.4f}",
                }
            )

        scheduler.step()

        n = len(train_loader)
        epoch_loss = running_loss / n
        epoch_dice = running_dice / n
        epoch_ce = running_ce / n
        epoch_stats = metrics.compute()

        recall = epoch_stats["recall"]
        miou = epoch_stats["mIoU"]
        f1 = epoch_stats["f1"]
        kappa = epoch_stats["kappa"]
        rpc = epoch_stats["recall_per_class"]
        ipc = epoch_stats["iou_per_class"]
        fpc = epoch_stats["f1_per_class"]

        print(
            f"Epoch [{epoch+1}/{num_epochs}] lr={current_lr:.2e} | "
            f"Loss:{epoch_loss:.4f} (Dice:{epoch_dice:.4f} CE:{epoch_ce:.4f}) | "
            f"mIoU:{miou:.4f} | F1:{f1:.4f} | Kappa:{kappa:.4f}"
        )
        print(
            f"  Per-class: Recall {[f'{v:.3f}' for v in rpc]}  "
            f"IoU {[f'{v:.3f}' for v in ipc]}  F1 {[f'{v:.3f}' for v in fpc]}"
        )

        append_csv(
            csv_path,
            {
                "epoch": epoch + 1,
                "lr": round(current_lr, 8),
                "loss": round(epoch_loss, 6),
                "loss_dice": round(epoch_dice, 6),
                "loss_ce": round(epoch_ce, 6),
                "recall": round(recall, 6),
                "mIoU": round(miou, 6),
                "f1": round(f1, 6),
                "kappa": round(kappa, 6),
                "recall_cls0": round(rpc[0], 6),
                "recall_cls1": round(rpc[1], 6),
                "recall_cls2": round(rpc[2], 6),
                "iou_cls0": round(ipc[0], 6),
                "iou_cls1": round(ipc[1], 6),
                "iou_cls2": round(ipc[2], 6),
                "f1_cls0": round(fpc[0], 6),
                "f1_cls1": round(fpc[1], 6),
                "f1_cls2": round(fpc[2], 6),
            },
        )

        ckpt = {
            "epoch": epoch + 1,
            "state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "ce_weight": args.ce_weight,
            "dice_weight": args.dice_weight,
            "lr": current_lr,
            "loss_ce": epoch_ce,
            "loss_dice": epoch_dice,
            "loss": epoch_loss,
            "recall": recall,
            "mIoU": miou,
            "f1": f1,
            "kappa": kappa,
        }
        torch.save(ckpt, weights_dir / f"epoch_{epoch+1:03d}.pth")

        if epoch_loss < best_loss:
            best_loss = epoch_loss
            torch.save(ckpt, weights_dir / "best_loss.pth")
            print(f"  --> [Best Loss ] {best_loss:.4f}")
        if miou > best_miou:
            best_miou = miou
            torch.save(ckpt, weights_dir / "best_miou.pth")
            print(f"  --> [Best mIoU ] {best_miou:.4f}")
        if f1 > best_f1:
            best_f1 = f1
            torch.save(ckpt, weights_dir / "best_f1.pth")
            print(f"  --> [Best F1   ] {best_f1:.4f}")
        if kappa > best_kappa:
            best_kappa = kappa
            torch.save(ckpt, weights_dir / "best_kappa.pth")
            print(f"  --> [Best Kappa] {best_kappa:.4f}")

    torch.save(ckpt, weights_dir / "last.pth")
    print(f"Final checkpoint: {weights_dir / 'last.pth'}")
    print(f"Training log: {csv_path}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a three-class VMamba and ResNet50 segmentation model.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--images", type=Path, default=Path("data/train/images"), help="TIFF image folder"
    )
    parser.add_argument(
        "--masks", type=Path, default=Path("data/train/masks"), help="RGB TIFF mask folder"
    )
    parser.add_argument("--output", type=Path, default=Path("runs/train"), help="Output folder")
    parser.add_argument("--batch-size", type=int, default=8, help="Images per batch")
    parser.add_argument("--workers", type=int, default=4, help="Data loader worker processes")
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu", help="PyTorch device"
    )
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=0.0001, help="AdamW learning rate")
    parser.add_argument("--ce-weight", type=float, default=0.3, help="Cross-entropy coefficient")
    parser.add_argument("--dice-weight", type=float, default=0.7, help="Soft Dice coefficient")
    args = parser.parse_args()
    if args.batch_size < 2:
        parser.error("Training requires at least two images per batch for ASPP BatchNorm")
    if min(args.ce_weight, args.dice_weight) < 0 or not math.isclose(
        args.ce_weight + args.dice_weight, 1.0, abs_tol=1e-8
    ):
        parser.error("CE and Dice weights must be nonnegative and sum to one")
    if args.batch_size < 1 or args.workers < 0:
        parser.error("Batch size must be positive and workers cannot be negative")
    if args.epochs < 1 or args.lr <= 0:
        parser.error("Epochs and learning rate must be positive")
    return args


if __name__ == "__main__":
    train(parse_args())
