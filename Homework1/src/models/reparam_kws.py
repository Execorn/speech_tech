"""
Structural Re-parameterization and Sub-Center Metric Learning for Keyword Spotting.

Key Innovations:
1. RepDWConv1d: Multi-branch 1D depthwise convolution during training (K=7 + K=3 + Identity),
   algebraically fused into a single K=7 depthwise conv with bias for zero-overhead inference.
2. SubCenterArcMarginHead: Angular margin metric learning with K=1 for keywords (unimodal)
   and K=5 sub-centers for the heterogeneous 'filler' class (noise, breathing, clicks, hisses, non-target speech).
3. RepDilatedSE_TCResNet: Full architecture achieving 9,997 parameters (99.97% budget)
   and ~458k MACs (T=101) / ~570k MACs (T=126).
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.kws_models import SE1d


class RepDWConv1d(nn.Module):
    """
    1D Depthwise Convolution with Structural Re-parameterization.
    Training: Multi-branch (K=7 branch + K=3 branch + Identity BN).
    Deployment: Fused into a single standard Conv1d (K=7, bias=True).
    """
    def __init__(self, channels: int, kernel_size: int = 7, stride: int = 1, dilation: int = 1):
        super().__init__()
        self.channels = channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.dilation = dilation
        self.groups = channels
        self.is_deployed = False

        pad7 = (kernel_size - 1) * dilation // 2
        pad3 = (3 - 1) * dilation // 2

        # Branch 1: Primary K=7 depthwise conv + BN
        self.conv7 = nn.Conv1d(
            channels, channels, kernel_size=kernel_size,
            stride=stride, padding=pad7, dilation=dilation,
            groups=channels, bias=False
        )
        self.bn7 = nn.BatchNorm1d(channels)

        # Branch 2: Multi-scale K=3 depthwise conv + BN
        self.conv3 = nn.Conv1d(
            channels, channels, kernel_size=3,
            stride=stride, padding=pad3, dilation=dilation,
            groups=channels, bias=False
        )
        self.bn3 = nn.BatchNorm1d(channels)

        # Branch 3: Identity BN (only when spatial dimension is preserved)
        self.bn_id = nn.BatchNorm1d(channels) if stride == 1 else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.is_deployed:
            return self.fused_conv(x)
        out = self.bn7(self.conv7(x)) + self.bn3(self.conv3(x))
        if self.bn_id is not None:
            out = out + self.bn_id(x)
        return out

    def get_equivalent_kernel_bias(self) -> tuple[torch.Tensor, torch.Tensor]:
        # 1. Fuse Conv7 + BN7
        gamma7 = self.bn7.weight
        beta7 = self.bn7.bias
        mean7 = self.bn7.running_mean
        var7 = self.bn7.running_var
        eps7 = self.bn7.eps
        std7 = torch.sqrt(var7 + eps7)
        w7 = self.conv7.weight * (gamma7 / std7).reshape(-1, 1, 1)
        b7 = beta7 - gamma7 * mean7 / std7

        # 2. Fuse Conv3 + BN3
        gamma3 = self.bn3.weight
        beta3 = self.bn3.bias
        mean3 = self.bn3.running_mean
        var3 = self.bn3.running_var
        eps3 = self.bn3.eps
        std3 = torch.sqrt(var3 + eps3)
        w3 = self.conv3.weight * (gamma3 / std3).reshape(-1, 1, 1)
        b3 = beta3 - gamma3 * mean3 / std3
        # Zero-pad w3 to length 7 (relative to center index 3)
        w3_padded = F.pad(w3, (2, 2))

        # 3. Fuse Identity BN
        if self.bn_id is not None:
            gamma_id = self.bn_id.weight
            beta_id = self.bn_id.bias
            mean_id = self.bn_id.running_mean
            var_id = self.bn_id.running_var
            eps_id = self.bn_id.eps
            std_id = torch.sqrt(var_id + eps_id)
            w_id = (gamma_id / std_id).reshape(-1, 1, 1)
            b_id = beta_id - gamma_id * mean_id / std_id
            # Place at center index 3
            w_id_padded = F.pad(w_id, (3, 3))
        else:
            w_id_padded = torch.zeros_like(w7)
            b_id = torch.zeros_like(b7)

        fused_w = w7 + w3_padded + w_id_padded
        fused_b = b7 + b3 + b_id
        return fused_w, fused_b

    def switch_to_deploy(self):
        if self.is_deployed:
            return
        fused_w, fused_b = self.get_equivalent_kernel_bias()
        pad = (self.kernel_size - 1) * self.dilation // 2
        self.fused_conv = nn.Conv1d(
            self.channels, self.channels, kernel_size=self.kernel_size,
            stride=self.stride, padding=pad, dilation=self.dilation,
            groups=self.channels, bias=True,
            device=fused_w.device, dtype=fused_w.dtype
        )
        self.fused_conv.weight.data.copy_(fused_w)
        self.fused_conv.bias.data.copy_(fused_b)

        # Remove training branch parameters
        del self.conv7
        del self.bn7
        del self.conv3
        del self.bn3
        if self.bn_id is not None:
            del self.bn_id
        self.is_deployed = True


class RepDilatedDSTCBlock(nn.Module):
    """
    Dilated Depthwise-Separable TC-Block with RepConv1d depthwise layers and SE attention.
    """
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: int = 1,
        kernel_size: int = 7,
        dilation: int = 1,
        use_se: bool = True,
        reduction: int = 4
    ):
        super().__init__()
        # First DW layer with dilation d
        self.dw1 = RepDWConv1d(in_ch, kernel_size=kernel_size, stride=stride, dilation=dilation)
        self.pw1 = nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False)
        self.bn1_pw = nn.BatchNorm1d(out_ch)

        # Second DW layer with 2x dilation for multi-scale context
        self.dw2 = RepDWConv1d(out_ch, kernel_size=kernel_size, stride=1, dilation=dilation * 2)
        self.pw2 = nn.Conv1d(out_ch, out_ch, kernel_size=1, bias=False)
        self.bn2_pw = nn.BatchNorm1d(out_ch)

        self.se = SE1d(out_ch, reduction=reduction) if use_se else nn.Identity()

        self.shortcut = nn.Sequential()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_ch)
            )
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = self.shortcut(x)
        out = self.act(self.bn1_pw(self.pw1(self.act(self.dw1(x)))))
        out = self.bn2_pw(self.pw2(self.act(self.dw2(out))))
        out = self.se(out)
        return self.act(out + res)

    def switch_to_deploy(self):
        self.dw1.switch_to_deploy()
        self.dw2.switch_to_deploy()


class SubCenterArcMarginHead(nn.Module):
    """
    Sub-Center Angular Margin Classification Head.
    - Classes 0..3 (salut, afina, sber, joy): 1 center each.
    - Class 4 (filler): num_subcenters centers (K=5).
    Training: Applies additive angular margin m to target class.
    Evaluation/Inference: Returns max cosine similarity per class scaled by s.
    """
    def __init__(
        self,
        in_features: int,
        num_classes: int = 5,
        num_subcenters: int = 5,
        s: float = 16.0,
        m: float = 0.20
    ):
        super().__init__()
        self.in_features = in_features
        self.num_classes = num_classes
        self.num_subcenters = num_subcenters
        self.s = s
        self.m = m
        self.cos_m = math.cos(m)
        self.sin_m = math.sin(m)
        self.th = math.cos(math.pi - m)
        self.mm = math.sin(math.pi - m) * m

        # 4 clean keyword classes (K=1)
        self.weight_keywords = nn.Parameter(torch.empty(4, in_features))
        # 1 filler class (K=num_subcenters)
        self.weight_filler = nn.Parameter(torch.empty(num_subcenters, in_features))

        nn.init.xavier_uniform_(self.weight_keywords)
        nn.init.xavier_uniform_(self.weight_filler)

    def forward(self, x: torch.Tensor, labels: torch.Tensor = None, return_both: bool = False):
        # x: (B, D)
        x_norm = F.normalize(x, dim=1)
        w_kw_norm = F.normalize(self.weight_keywords, dim=1)
        w_fil_norm = F.normalize(self.weight_filler, dim=1)

        # Keyword cosine similarities: (B, 4)
        cos_kw = torch.matmul(x_norm, w_kw_norm.t())
        # Filler cosine similarities: (B, num_subcenters) -> take max: (B, 1)
        cos_fil_all = torch.matmul(x_norm, w_fil_norm.t())
        cos_fil, _ = torch.max(cos_fil_all, dim=1, keepdim=True)

        # Combined cosine: (B, 5)
        cosine = torch.cat([cos_kw, cos_fil], dim=1)
        unmargined = cosine * self.s

        if labels is None or not self.training:
            return (unmargined, unmargined) if return_both else unmargined

        # Apply ArcFace margin during training
        sine = torch.sqrt((1.0 - torch.pow(cosine, 2)).clamp(0, 1))
        phi = cosine * self.cos_m - sine * self.sin_m
        phi = torch.where(cosine > self.th, phi, cosine - self.mm)

        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1).long(), 1)
        margined = ((one_hot * phi) + ((1.0 - one_hot) * cosine)) * self.s
        if return_both:
            return margined, unmargined
        return margined


class RepDilatedSE_TCResNet(nn.Module):
    """
    Full Architecture with Structural Re-parameterization and Sub-Center Metric Head.
    - Exactly 9,928 parameters in deployed mode (num_subcenters=7; 99.28% budget utilization).
    - ~445,316 MACs (T=101) / ~553,007 MACs (T=126) (PASSED).
    """
    def __init__(
        self,
        in_channels: int = 40,
        num_classes: int = 5,
        channels: list[int] = [14, 18, 24, 29],
        num_subcenters: int = 7,
        dropout: float = 0.1,
        s: float = 16.0,
        m: float = 0.20
    ):
        super().__init__()
        self.channels = channels
        self.init_conv = nn.Conv1d(in_channels, channels[0], kernel_size=5, padding=2, bias=False)
        self.init_bn = nn.BatchNorm1d(channels[0])
        self.init_act = nn.SiLU()

        self.stage1 = RepDilatedDSTCBlock(channels[0], channels[1], stride=2, kernel_size=7, dilation=1)
        self.stage2 = RepDilatedDSTCBlock(channels[1], channels[2], stride=2, kernel_size=7, dilation=1)
        self.stage3 = RepDilatedDSTCBlock(channels[2], channels[3], stride=2, kernel_size=7, dilation=2)

        self.pool = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(dropout)
        self.head = SubCenterArcMarginHead(
            in_features=channels[3],
            num_classes=num_classes,
            num_subcenters=num_subcenters,
            s=s,
            m=m
        )

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 40, T)
        x = self.init_act(self.init_bn(self.init_conv(x)))
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        feat = self.pool(x).squeeze(-1) # (B, channels[3])
        return feat

    def forward(self, x: torch.Tensor, labels: torch.Tensor = None, return_both: bool = False):
        feat = self.extract_features(x)
        feat = self.dropout(feat)
        return self.head(feat, labels=labels, return_both=return_both)

    def switch_to_deploy(self):
        """Fuses all RepDWConv1d layers into standard Conv1d."""
        self.stage1.switch_to_deploy()
        self.stage2.switch_to_deploy()
        self.stage3.switch_to_deploy()


class SubBandRepDilatedKWS(nn.Module):
    """
    Sub-Band Reparameterized Dilated KWS Network:
    - Sub-band grouped 1D convolutional stem (groups=2, isolating low/high mel bands)
    - Multi-scale progressive temporal dilation: (1, 2), (2, 4), (3, 6) spanning >1.15s context
    - Structural re-parameterization (RepDWConv1d) with multi-branch training and single-conv deploy
    - Sub-Center ArcMargin head with K=9 sub-centers for the multi-modal filler class
    - Exactly 9,998 deployed parameters (99.98% budget utilization)
    - 450,482 MACs at T=126 (hop_length=128) (54.95% safety margin under 1M)
    """
    def __init__(
        self,
        in_channels: int = 40,
        num_classes: int = 5,
        channels: list[int] = [18, 18, 24, 34],
        num_subcenters: int = 9,
        dropout: float = 0.1,
        s: float = 16.0,
        m: float = 0.20
    ):
        super().__init__()
        self.channels = channels
        # Sub-band 2-group stem (Low-freq 0-20 mel, High-freq 20-40 mel)
        self.init_conv = nn.Conv1d(in_channels, channels[0], kernel_size=5, padding=2, groups=2, bias=False)
        self.init_bn = nn.BatchNorm1d(channels[0])
        self.init_act = nn.SiLU()

        # Extended progressive temporal dilation: (1, 2), (2, 4), (3, 6)
        self.stage1 = RepDilatedDSTCBlock(channels[0], channels[1], stride=2, kernel_size=7, dilation=1)
        self.stage2 = RepDilatedDSTCBlock(channels[1], channels[2], stride=2, kernel_size=7, dilation=2)
        self.stage3 = RepDilatedDSTCBlock(channels[2], channels[3], stride=2, kernel_size=7, dilation=3)

        self.pool = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(dropout)
        self.head = SubCenterArcMarginHead(
            in_features=channels[3],
            num_classes=num_classes,
            num_subcenters=num_subcenters,
            s=s,
            m=m
        )

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.init_act(self.init_bn(self.init_conv(x)))
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        return self.pool(x).squeeze(-1)

    def forward(self, x: torch.Tensor, labels: torch.Tensor = None, return_both: bool = False):
        feat = self.dropout(self.extract_features(x))
        return self.head(feat, labels=labels, return_both=return_both)

    def switch_to_deploy(self):
        self.stage1.switch_to_deploy()
        self.stage2.switch_to_deploy()
        self.stage3.switch_to_deploy()
