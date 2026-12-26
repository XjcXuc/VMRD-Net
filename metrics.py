import torch


class SegMetrics:
    def __init__(self, num_classes: int, ignore_index: int = 255, device="cpu"):
        self.device = torch.device(device)
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.reset()

    def reset(self):
        self.confusion = torch.zeros(
            self.num_classes, self.num_classes, dtype=torch.long, device=self.device
        )

    @torch.no_grad()
    def update(self, preds: torch.Tensor, targets: torch.Tensor):
        if preds.dim() == 4:
            preds = preds.argmax(dim=1)

        preds = preds.to(self.device).flatten()
        targets = targets.to(self.device).flatten()

        valid = targets != self.ignore_index
        preds, targets = preds[valid], targets[valid]

        idx = self.num_classes * targets + preds
        bincount = torch.bincount(idx, minlength=self.num_classes**2)
        self.confusion += bincount.reshape(self.num_classes, self.num_classes)

    def compute(self) -> dict:
        C = self.confusion.float()
        tp = C.diag()
        fn = C.sum(dim=1) - tp
        fp = C.sum(dim=0) - tp

        recall_per_class = tp / (tp + fn + 1e-8)
        recall_macro = recall_per_class.mean().item()

        iou_per_class = tp / (tp + fn + fp + 1e-8)
        miou = iou_per_class.mean().item()

        precision_per_class = tp / (tp + fp + 1e-8)
        precision_macro = precision_per_class.mean().item()
        f1_per_class = (
            2
            * precision_per_class
            * recall_per_class
            / (precision_per_class + recall_per_class + 1e-8)
        )
        f1_macro = f1_per_class.mean().item()

        total = C.sum()
        po = tp.sum() / (total + 1e-8)
        row_sum = C.sum(dim=1)
        col_sum = C.sum(dim=0)
        pe = (row_sum * col_sum).sum() / (total**2 + 1e-8)
        kappa = ((po - pe) / (1.0 - pe + 1e-8)).item()

        return {
            "recall": recall_macro,
            "recall_per_class": recall_per_class.tolist(),
            "precision": precision_macro,
            "precision_per_class": precision_per_class.tolist(),
            "mIoU": miou,
            "iou_per_class": iou_per_class.tolist(),
            "f1": f1_macro,
            "f1_per_class": f1_per_class.tolist(),
            "kappa": kappa,
            "confusion_matrix": self.confusion.tolist(),
        }
