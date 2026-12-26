from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

from resnet50 import ResNet50Backbone
from vmamba import Backbone_VSSM


class NDVIAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(4, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        nir, r, g = x[:, 0:1], x[:, 1:2], x[:, 2:3]
        inp = torch.cat([nir, r, g, (nir - r) / (nir + r + eps)], dim=1)
        return self.conv(inp)


class CrossBranchAttentionFusion(nn.Module):
    def __init__(
        self,
        v_channels: int,
        r_channels: int,
        out_channels: int,
        reduction: int = 8,
    ):
        super().__init__()
        self.v_to_r_attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(v_channels, max(v_channels // reduction, 8)),
            nn.ReLU(inplace=True),
            nn.Linear(max(v_channels // reduction, 8), r_channels),
            nn.Sigmoid(),
        )
        self.r_to_v_attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(r_channels, max(r_channels // reduction, 8)),
            nn.ReLU(inplace=True),
            nn.Linear(max(r_channels // reduction, 8), v_channels),
            nn.Sigmoid(),
        )
        self.fuse_conv = nn.Sequential(
            nn.Conv2d(v_channels + r_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, vf: torch.Tensor, rf: torch.Tensor) -> torch.Tensor:
        v_attn = self.v_to_r_attn(vf).unsqueeze(-1).unsqueeze(-1)
        r_attn = self.r_to_v_attn(rf).unsqueeze(-1).unsqueeze(-1)
        v_guided_r = rf * v_attn
        r_guided_v = vf * r_attn
        return self.fuse_conv(torch.cat([r_guided_v, v_guided_r], dim=1))


class ASPP(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        rates: List[int] = None,
    ):
        super().__init__()
        if rates is None:
            rates = [1, 6, 12, 18]

        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(
                        in_channels,
                        out_channels,
                        kernel_size=3 if r > 1 else 1,
                        padding=r if r > 1 else 0,
                        dilation=r,
                        bias=False,
                    ),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                )
                for r in rates
            ]
        )
        self.global_branch = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        n_branches = len(rates) + 1
        self.proj = nn.Sequential(
            nn.Conv2d(out_channels * n_branches, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[2], x.shape[3]
        branch_outs = [b(x) for b in self.branches]
        global_out = F.interpolate(
            self.global_branch(x),
            size=(h, w),
            mode="bilinear",
            align_corners=False,
        )
        branch_outs.append(global_out)
        return self.proj(torch.cat(branch_outs, dim=1))


class FPNDecoder(nn.Module):
    def __init__(
        self,
        in_channels_list: List[int],
        fpn_out_channels: int = 256,
        out_size: int = 256,
        num_classes: int = 3,
    ):
        super().__init__()
        self.out_size = out_size

        self.lateral_convs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(c, fpn_out_channels, kernel_size=1, bias=False),
                    nn.BatchNorm2d(fpn_out_channels),
                    nn.ReLU(inplace=True),
                )
                for c in in_channels_list
            ]
        )
        self.smooth_convs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(
                        fpn_out_channels, fpn_out_channels, kernel_size=3, padding=1, bias=False
                    ),
                    nn.BatchNorm2d(fpn_out_channels),
                    nn.ReLU(inplace=True),
                )
                for _ in in_channels_list
            ]
        )
        self.seg_head = nn.Sequential(
            nn.Conv2d(fpn_out_channels, fpn_out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(fpn_out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(fpn_out_channels, num_classes, kernel_size=1),
        )

    def forward(self, features: List[torch.Tensor]) -> torch.Tensor:
        laterals = [l(f) for l, f in zip(self.lateral_convs, features)]
        x = self.smooth_convs[0](laterals[0])
        for i in range(1, len(laterals)):
            x = F.interpolate(x, size=laterals[i].shape[2:], mode="bilinear", align_corners=False)
            x = x + laterals[i]
            x = self.smooth_convs[i](x)

        x = F.interpolate(
            x, size=(self.out_size, self.out_size), mode="bilinear", align_corners=False
        )
        return self.seg_head(x)


class VmambaResNetSeg(nn.Module):
    _DEFAULT_VMAMBA_CFG = dict(
        depths=[2, 2, 5, 2],
        dims=96,
        drop_path_rate=0.2,
        ssm_d_state=1,
        ssm_ratio=2.0,
        ssm_dt_rank="auto",
        ssm_act_layer="silu",
        ssm_conv=3,
        ssm_conv_bias=False,
        ssm_drop_rate=0.0,
        ssm_init="v0",
        forward_type="v05_noz",
        mlp_ratio=4.0,
        mlp_act_layer="gelu",
        mlp_drop_rate=0.0,
        patch_norm=True,
        norm_layer="ln2d",
        downsample_version="v3",
        patchembed_version="v2",
        out_indices=(0, 1, 2, 3),
        use_attn_res=True,
    )

    def __init__(
        self,
        num_classes: int = 3,
        out_size: int = 256,
        fpn_channels: int = 256,
        fused_channels: int = 256,
        vmamba_pretrained: str = None,
        vmamba_kwargs: dict = None,
    ):
        super().__init__()

        cfg = dict(self._DEFAULT_VMAMBA_CFG)
        if vmamba_kwargs:
            cfg.update(vmamba_kwargs)
        self.vmamba = Backbone_VSSM(pretrained=vmamba_pretrained, **cfg)
        base_dim = cfg["dims"] if isinstance(cfg["dims"], int) else cfg["dims"][0]
        vmamba_channels = [base_dim * (2**i) for i in range(4)]

        self.resnet = ResNet50Backbone()
        resnet_channels = self.resnet.out_channels

        self.green_attn = NDVIAttention()

        self.fusion_modules = nn.ModuleList(
            [
                CrossBranchAttentionFusion(
                    v_channels=vmamba_channels[i],
                    r_channels=resnet_channels[i],
                    out_channels=fused_channels,
                )
                for i in range(4)
            ]
        )

        self.aspp = ASPP(
            in_channels=fused_channels,
            out_channels=fused_channels,
            rates=[1, 6, 12, 18],
        )

        self.fpn = FPNDecoder(
            in_channels_list=[fused_channels] * 4,
            fpn_out_channels=fpn_channels,
            out_size=out_size,
            num_classes=num_classes,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        green_prior = self.green_attn(x)

        vmamba_feats = self.vmamba(x)
        resnet_feats = self.resnet(x)

        fused = []
        for i in range(4):
            vf = vmamba_feats[i]
            rf = resnet_feats[i]

            if vf.shape[2:] != rf.shape[2:]:
                rf = F.interpolate(rf, size=vf.shape[2:], mode="bilinear", align_corners=False)

            if i == 0:
                prior = F.interpolate(
                    green_prior, size=vf.shape[2:], mode="bilinear", align_corners=False
                )
                vf = vf * (1.0 + prior)
                rf = rf * (1.0 + prior)

            fused.append(self.fusion_modules[i](vf, rf))

        fused[3] = self.aspp(fused[3])

        out = self.fpn(list(reversed(fused)))
        return out


def build_vmamba_resnet_seg(
    num_classes: int = 3,
    out_size: int = 256,
    vmamba_pretrained: str = None,
) -> VmambaResNetSeg:

    return VmambaResNetSeg(
        num_classes=num_classes,
        out_size=out_size,
        fpn_channels=256,
        fused_channels=256,
        vmamba_pretrained=vmamba_pretrained,
    )
