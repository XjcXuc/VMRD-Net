import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from dataset import (
    SyncTransform,
    TiffSegmentationDataset,
    ValTransform,
    decode_segmap,
    mask_to_tensor,
)
from metrics import SegMetrics
from train import CombinedLoss
from vmamba_resnet_seg import (
    ASPP,
    CrossBranchAttentionFusion,
    NDVIAttention,
    build_vmamba_resnet_seg,
)


class SegmentationTests(unittest.TestCase):
    def test_palette(self):
        labels = torch.tensor([[0, 1, 2]])
        image = decode_segmap(labels)
        self.assertEqual(np.asarray(image).tolist(), [[[0, 255, 255], [0, 255, 0], [0, 0, 0]]])
        self.assertTrue(torch.equal(mask_to_tensor(image), labels))
        with self.assertRaises(ValueError):
            mask_to_tensor(Image.new("RGB", (1, 1), "white"))

    def test_paired_tiffs(self):
        with tempfile.TemporaryDirectory() as tmp:
            images = Path(tmp) / "images"
            masks = Path(tmp) / "masks"
            images.mkdir()
            masks.mkdir()
            Image.new("RGB", (3, 1)).save(images / "a.tif")
            decode_segmap(torch.tensor([[0, 1, 2]])).save(masks / "a.tiff")
            transform = ValTransform(size=6)
            image, labels = TiffSegmentationDataset(images, masks, transform)[0]
            self.assertEqual(tuple(image.shape), (3, 6, 6))
            self.assertEqual(labels.tolist(), [[0, 0, 1, 1, 2, 2]] * 6)
            Image.new("RGB", (3, 1)).save(images / "b.tif")
            with self.assertRaises(ValueError):
                TiffSegmentationDataset(images, masks)

    def test_confusion_and_ignore_index(self):
        metrics = SegMetrics(3)
        metrics.update(torch.tensor([0, 1, 1, 2, 0]), torch.tensor([0, 0, 1, 2, 255]))
        result = metrics.compute()
        self.assertEqual(result["confusion_matrix"], [[1, 1, 0], [0, 1, 0], [0, 0, 1]])
        self.assertAlmostEqual(result["mIoU"], 2 / 3, places=6)
        self.assertAlmostEqual(result["f1"], 7 / 9, places=6)
        self.assertAlmostEqual(result["kappa"], 7 / 11, places=6)

    def test_synchronized_flip(self):
        image = Image.fromarray(
            np.array([[[255, 0, 0], [0, 255, 0]], [[0, 0, 255], [255, 0, 0]]], dtype=np.uint8)
        )
        mask = decode_segmap(torch.tensor([[0, 1], [2, 0]]))
        with patch("dataset.random.random", side_effect=[0.8, 0.1, 0.1]), patch(
            "dataset.random.choice", return_value=0
        ):
            batch, target = SyncTransform(size=2)(image, mask)
        self.assertTrue(torch.equal(batch.argmax(dim=0), target))
        self.assertEqual(target.tolist(), [[1, 0], [0, 2]])

    def test_weighted_loss(self):
        x = torch.tensor(
            [[[[2.0, 0.0, 1.0]], [[0.0, 1.0, 1.0]], [[0.0, 0.0, 1.0]]]], requires_grad=True
        )
        target = torch.tensor([[[0, 1, 255]]])
        total, dice, ce = CombinedLoss(3)(x, target)
        torch.testing.assert_close(total, 0.3 * ce + 0.7 * dice)
        torch.testing.assert_close(
            ce, torch.nn.functional.cross_entropy(x, target, ignore_index=255)
        )
        alternative = CombinedLoss(3, ce_weight=0.7, dice_weight=0.3)(x, target)[0]
        torch.testing.assert_close(alternative, 0.7 * ce + 0.3 * dice)
        total.backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertEqual(x.grad[..., 2].abs().sum().item(), 0)

    def test_ndvi(self):
        model = NDVIAttention().eval()
        x = torch.tensor([[[[0.75, 0.0]], [[0.25, 0.0]], [[0.2, 0.8]]]])
        values = []
        handle = model.conv[0].register_forward_pre_hook(
            lambda module, inputs: values.append(inputs[0])
        )
        with torch.no_grad():
            prior = model(x)
        handle.remove()
        torch.testing.assert_close(values[0][:, :3], x)
        torch.testing.assert_close(values[0][:, 3], torch.tensor([[[0.5, 0.0]]]), atol=1e-6, rtol=0)
        self.assertTrue(((prior >= 0) & (prior <= 1)).all())

    def test_cross_branch_channels(self):
        fusion = CrossBranchAttentionFusion(96, 256, 256).eval()
        v, r = torch.randn(1, 96, 8, 8), torch.randn(1, 256, 8, 8)
        with torch.no_grad():
            self.assertEqual(tuple(fusion.v_to_r_attn(v).shape), (1, 256))
            self.assertEqual(tuple(fusion.r_to_v_attn(r).shape), (1, 96))
            self.assertEqual(tuple(fusion(v, r).shape), (1, 256, 8, 8))

    def test_aspp(self):
        module = ASPP(16, 16).eval()
        self.assertEqual([branch[0].dilation[0] for branch in module.branches], [1, 6, 12, 18])
        self.assertEqual([branch[0].kernel_size[0] for branch in module.branches], [1, 3, 3, 3])
        with torch.no_grad():
            self.assertEqual(tuple(module(torch.randn(1, 16, 8, 8)).shape), (1, 16, 8, 8))

    def test_model_output(self):
        torch.set_num_threads(min(4, torch.get_num_threads()))
        model = build_vmamba_resnet_seg().eval()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 61570920)
        with torch.no_grad():
            logits = model(torch.zeros(1, 3, 32, 32))
        self.assertEqual(tuple(logits.shape), (1, 3, 256, 256))
        self.assertTrue(torch.isfinite(logits).all())


if __name__ == "__main__":
    unittest.main()
