import argparse
import csv
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import CLASS_NAMES, COLOR_MAP, TiffSegmentationDataset, ValTransform, decode_segmap
from metrics import SegMetrics
from vmamba_resnet_seg import build_vmamba_resnet_seg


def load_weights(model, weights_path, device, allow_partial=False):
    ckpt = torch.load(weights_path, map_location="cpu", weights_only=True)
    state = ckpt.get("state_dict", ckpt)
    state = {k.removeprefix("module."): v for k, v in state.items()}
    if allow_partial:
        expected = model.state_dict()
        matched = {k: v for k, v in state.items() if k in expected and v.shape == expected[k].shape}
        if not matched:
            raise ValueError("No compatible checkpoint keys")
        print(
            f"Partial loading enabled: {len(matched)}/{len(expected)} model keys matched. Results are diagnostic only."
        )
        model.load_state_dict(matched, strict=False)
    else:
        model.load_state_dict(state, strict=True)
    print(f"Loaded {weights_path} for {device}")


def validate(args):
    device = torch.device(args.device)
    num_classes = len(CLASS_NAMES)
    ignore_index = 255
    batch_size = args.batch_size
    weights_path = args.weights
    val_img_dir = args.images
    val_mask_dir = args.masks
    output_dir = args.output
    if not weights_path.is_file():
        raise FileNotFoundError(weights_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    transform = ValTransform(size=256)
    val_dataset = TiffSegmentationDataset(val_img_dir, val_mask_dir, transform=transform)
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, num_workers=args.workers
    )

    model = build_vmamba_resnet_seg(num_classes=num_classes, out_size=256).to(device)

    load_weights(model, weights_path, device, args.allow_partial)
    model.eval()
    print(f"Validating on {len(val_dataset)} images")
    metrics = SegMetrics(num_classes=num_classes, ignore_index=ignore_index)

    with torch.no_grad():
        for i, (images, masks) in enumerate(tqdm(val_loader, desc="Validating")):
            images = images.to(device)
            masks = masks.to(device)

            outputs = model(images)
            preds = torch.argmax(outputs, dim=1)

            metrics.update(preds, masks)

            for j in range(images.size(0)):
                rgb_mask_pil = decode_segmap(preds[j].cpu())
                original_filename = val_dataset.images[i * batch_size + j]
                save_path = output_dir / f"pred_{original_filename}"
                rgb_mask_pil.save(save_path)

    stats = metrics.compute()

    recall = stats["recall"]
    precision = stats["precision"]
    miou = stats["mIoU"]
    f1 = stats["f1"]
    kappa = stats["kappa"]
    rpc = stats["recall_per_class"]
    ppc = stats["precision_per_class"]
    ipc = stats["iou_per_class"]
    fpc = stats["f1_per_class"]
    conf = stats["confusion_matrix"]

    print(f"{'Class':<34} {'Recall':>9} {'Precision':>10} {'IoU':>9} {'F1':>9}")
    for color, idx in COLOR_MAP.items():
        label = f"{CLASS_NAMES[idx]} {color}"
        print(f"{label:<34} {rpc[idx]:>9.4f} {ppc[idx]:>10.4f} {ipc[idx]:>9.4f} {fpc[idx]:>9.4f}")
    print(f"{'Macro average':<34} {recall:>9.4f} {precision:>10.4f} {miou:>9.4f} {f1:>9.4f}")
    print(f"Kappa: {kappa:.4f}")
    print("Confusion matrix (rows: reference, columns: prediction)")
    header = f"{'':>8}" + "".join(f"  Pred_{c}" for c in range(num_classes))
    print(header)
    for r in range(num_classes):
        row_str = f"True_{r}  " + "".join(f"{conf[r][c]:>8}" for c in range(num_classes))
        print(row_str)

    csv_path = output_dir / "val_metrics.csv"
    fieldnames = [
        "weights_path",
        "recall",
        "precision",
        "mIoU",
        "f1",
        "kappa",
        "recall_cls0",
        "recall_cls1",
        "recall_cls2",
        "precision_cls0",
        "precision_cls1",
        "precision_cls2",
        "iou_cls0",
        "iou_cls1",
        "iou_cls2",
        "f1_cls0",
        "f1_cls1",
        "f1_cls2",
    ]
    row = {
        "weights_path": weights_path,
        "recall": round(recall, 6),
        "precision": round(precision, 6),
        "mIoU": round(miou, 6),
        "f1": round(f1, 6),
        "kappa": round(kappa, 6),
        "recall_cls0": round(rpc[0], 6),
        "recall_cls1": round(rpc[1], 6),
        "recall_cls2": round(rpc[2], 6),
        "precision_cls0": round(ppc[0], 6),
        "precision_cls1": round(ppc[1], 6),
        "precision_cls2": round(ppc[2], 6),
        "iou_cls0": round(ipc[0], 6),
        "iou_cls1": round(ipc[1], 6),
        "iou_cls2": round(ipc[2], 6),
        "f1_cls0": round(fpc[0], 6),
        "f1_cls1": round(fpc[1], 6),
        "f1_cls2": round(fpc[2], 6),
    }
    write_header = not csv_path.exists()
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)

    print(f"Validation results: {csv_path}")
    print(f"Predictions: {output_dir}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate a three-class VMamba and ResNet50 segmentation model.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--images", type=Path, default=Path("data/val/images"), help="TIFF image folder"
    )
    parser.add_argument(
        "--masks", type=Path, default=Path("data/val/masks"), help="RGB TIFF mask folder"
    )
    parser.add_argument("--output", type=Path, default=Path("runs/val"), help="Output folder")
    parser.add_argument("--batch-size", type=int, default=1, help="Images per batch")
    parser.add_argument("--workers", type=int, default=2, help="Data loader worker processes")
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu", help="PyTorch device"
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=Path("runs/train/weights/last.pth"),
        help="Checkpoint to evaluate",
    )
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Allow missing or incompatible checkpoint keys for diagnostics",
    )
    args = parser.parse_args()
    if args.batch_size < 1 or args.workers < 0:
        parser.error("Batch size must be positive and workers cannot be negative")
    return args


if __name__ == "__main__":
    validate(parse_args())
