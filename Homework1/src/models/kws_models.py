"""
Small-footprint Keyword Spotting (KWS) Architectures
Strictly constrained to <= 10,000 parameters and <= 1,000,000 MACs.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SE1d(nn.Module):
    """1D Squeeze-and-Excitation channel attention."""
    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        r_ch = max(4, channels // reduction)
        self.fc1 = nn.Linear(channels, r_ch, bias=False)
        self.fc2 = nn.Linear(r_ch, channels, bias=False)
        self.act = nn.SiLU()
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        w = x.mean(dim=-1) # (B, C)
        w = self.fc2(self.act(self.fc1(w)))
        w = self.sigmoid(w).unsqueeze(-1)
        return x * w


class DilatedDSTCBlock(nn.Module):
    """
    Dilated Depthwise-Separable Temporal Convolutional Residual Block with Squeeze-and-Excitation.
    Uses large kernel and temporal dilations to capture long-range acoustic context at zero extra parameter cost.
    """
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: int = 1,
        kernel_size: int = 7,
        dilation: int = 1,
        use_se: bool = True
    ):
        super().__init__()
        pad1 = (kernel_size - 1) * dilation // 2
        self.dw1 = nn.Conv1d(
            in_ch, in_ch, kernel_size=kernel_size,
            stride=stride, padding=pad1, dilation=dilation,
            groups=in_ch, bias=False
        )
        self.bn1 = nn.BatchNorm1d(in_ch)
        self.pw1 = nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False)
        self.bn1_pw = nn.BatchNorm1d(out_ch)
        
        # Second layer with 2x dilation for multi-scale temporal receptive field
        pad2 = (kernel_size - 1) * (dilation * 2) // 2
        self.dw2 = nn.Conv1d(
            out_ch, out_ch, kernel_size=kernel_size,
            stride=1, padding=pad2, dilation=dilation * 2,
            groups=out_ch, bias=False
        )
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.pw2 = nn.Conv1d(out_ch, out_ch, kernel_size=1, bias=False)
        self.bn2_pw = nn.BatchNorm1d(out_ch)
        
        self.se = SE1d(out_ch, reduction=4) if use_se else nn.Identity()
        
        self.shortcut = nn.Sequential()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_ch)
            )
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = self.shortcut(x)
        out = self.act(self.bn1_pw(self.pw1(self.act(self.bn1(self.dw1(x))))))
        out = self.bn2_pw(self.pw2(self.act(self.bn2(self.dw2(out)))))
        out = self.se(out)
        return self.act(out + res)


class DilatedSE_TCResNet(nn.Module):
    """
    Dilated Depthwise-Separable TC-ResNet with Squeeze-and-Excitation.
    Params: 9,747 (limit 10,000)
    MACs: ~445,336 (limit 1,000,000)
    """
    def __init__(
        self,
        in_channels: int = 40,
        num_classes: int = 5,
        channels: list[int] = [14, 18, 24, 28],
        dropout: float = 0.1
    ):
        super().__init__()
        self.init_conv = nn.Conv1d(in_channels, channels[0], kernel_size=5, padding=2, bias=False)
        self.init_bn = nn.BatchNorm1d(channels[0])
        self.init_act = nn.SiLU()
        
        self.stage1 = DilatedDSTCBlock(channels[0], channels[1], stride=2, kernel_size=7, dilation=1)
        self.stage2 = DilatedDSTCBlock(channels[1], channels[2], stride=2, kernel_size=7, dilation=1)
        self.stage3 = DilatedDSTCBlock(channels[2], channels[3], stride=2, kernel_size=7, dilation=2)
        
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(channels[3], num_classes)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 40, T)
        x = self.init_act(self.init_bn(self.init_conv(x)))
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.pool(x).squeeze(-1)
        return self.fc(self.dropout(x))


class DSTCBlock(nn.Module):
    """Depthwise-Separable Temporal Convolutional Residual Block."""
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, kernel_size: int = 9):
        super().__init__()
        pad = kernel_size // 2
        self.dw1 = nn.Conv1d(in_ch, in_ch, kernel_size=kernel_size, stride=stride, padding=pad, groups=in_ch, bias=False)
        self.bn1 = nn.BatchNorm1d(in_ch)
        self.pw1 = nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False)
        self.bn1_pw = nn.BatchNorm1d(out_ch)
        
        self.dw2 = nn.Conv1d(out_ch, out_ch, kernel_size=kernel_size, stride=1, padding=pad, groups=out_ch, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.pw2 = nn.Conv1d(out_ch, out_ch, kernel_size=1, bias=False)
        self.bn2_pw = nn.BatchNorm1d(out_ch)
        
        self.shortcut = nn.Sequential()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_ch)
            )
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = self.shortcut(x)
        out = self.act(self.bn1_pw(self.pw1(self.act(self.bn1(self.dw1(x))))))
        out = self.bn2_pw(self.pw2(self.act(self.bn2(self.dw2(out)))))
        return self.act(out + res)


class DSTCResNet(nn.Module):
    """
    Standard Depthwise Separable TC-ResNet.
    Params: 9,695 (limit 10,000)
    MACs: ~466,857 (limit 1,000,000)
    """
    def __init__(
        self,
        in_channels: int = 40,
        num_classes: int = 5,
        channels: list[int] = [14, 18, 24, 32],
        kernel_size: int = 9,
        dropout: float = 0.1
    ):
        super().__init__()
        self.init_conv = nn.Conv1d(in_channels, channels[0], kernel_size=5, padding=2, bias=False)
        self.init_bn = nn.BatchNorm1d(channels[0])
        self.init_act = nn.ReLU()
        
        self.stage1 = DSTCBlock(channels[0], channels[1], stride=2, kernel_size=kernel_size)
        self.stage2 = DSTCBlock(channels[1], channels[2], stride=2, kernel_size=kernel_size)
        self.stage3 = DSTCBlock(channels[2], channels[3], stride=2, kernel_size=kernel_size)
        
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(channels[3], num_classes)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.init_act(self.init_bn(self.init_conv(x)))
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.pool(x).squeeze(-1)
        return self.fc(self.dropout(x))


class SubSpectralNorm(nn.Module):
    """
    SubSpectral Normalization (SSN) for audio spectrograms.
    Partitions the frequency axis into S sub-bands and applies independent batch normalization per sub-band.
    """
    def __init__(self, channels: int, sub_bands: int = 5, eps: float = 1e-5):
        super().__init__()
        self.sub_bands = sub_bands
        self.bn = nn.BatchNorm2d(channels * sub_bands, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, C, F, T)
        N, C, F, T = x.size()
        assert F % self.sub_bands == 0, f"Freq dim {F} must be divisible by {self.sub_bands}"
        x = x.view(N, C * self.sub_bands, F // self.sub_bands, T)
        x = self.bn(x)
        return x.view(N, C, F, T)


class BroadcastedBlock(nn.Module):
    def __init__(self, planes: int, dilation: int = 1, temp_pad: tuple = (0, 1), sub_bands: int = 5):
        super().__init__()
        self.freq_dw = nn.Conv2d(planes, planes, kernel_size=(3, 1), padding=(1, 0), groups=planes, bias=False)
        self.ssn = SubSpectralNorm(planes, sub_bands)
        self.temp_dw = nn.Conv2d(planes, planes, kernel_size=(1, 3), padding=temp_pad, groups=planes, dilation=dilation, bias=False)
        self.bn = nn.BatchNorm2d(planes)
        self.pw = nn.Conv2d(planes, planes, kernel_size=1, bias=False)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f2 = self.ssn(self.freq_dw(x))
        f1 = self.pw(self.act(self.bn(self.temp_dw(f2.mean(2, keepdim=True)))))
        return self.act(x + f2 + f1)


class TransitionBlock(nn.Module):
    def __init__(self, inplanes: int, planes: int, stride: tuple = (1, 1), dilation: int = 1, temp_pad: tuple = (0, 1), sub_bands: int = 5):
        super().__init__()
        self.pw_in = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn_in = nn.BatchNorm2d(planes)
        self.freq_dw = nn.Conv2d(planes, planes, kernel_size=(3, 1), padding=(1, 0), groups=planes, stride=stride, bias=False)
        self.ssn = SubSpectralNorm(planes, sub_bands)
        self.temp_dw = nn.Conv2d(planes, planes, kernel_size=(1, 3), padding=temp_pad, groups=planes, dilation=dilation, bias=False)
        self.bn_temp = nn.BatchNorm2d(planes)
        self.pw_out = nn.Conv2d(planes, planes, kernel_size=1, bias=False)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.bn_in(self.pw_in(x)))
        f2 = self.ssn(self.freq_dw(x))
        f1 = self.pw_out(self.act(self.bn_temp(self.temp_dw(f2.mean(2, keepdim=True)))))
        return self.act(f2 + f1)


class MicroBCResNet(nn.Module):
    """
    BC-ResNet scaled specifically for <= 10k params and <= 1M MACs.
    Retains full 2D spectro-temporal inductive bias with SubSpectral Normalization.
    """
    def __init__(self, channels: list[int] = [10, 14, 18, 22], num_classes: int = 5):
        super().__init__()
        self.conv1 = nn.Conv2d(1, channels[0], kernel_size=3, stride=(2, 2), padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels[0])
        self.act1 = nn.SiLU()

        self.b1_1 = TransitionBlock(channels[0], channels[0], sub_bands=5)
        self.b1_2 = BroadcastedBlock(channels[0], sub_bands=5)

        self.b2_1 = TransitionBlock(channels[0], channels[1], stride=(2, 2), sub_bands=5)
        self.b2_2 = BroadcastedBlock(channels[1], sub_bands=5)

        self.b3_1 = TransitionBlock(channels[1], channels[2], stride=(2, 1), dilation=2, temp_pad=(0, 2), sub_bands=5)
        self.b3_2 = BroadcastedBlock(channels[2], dilation=2, temp_pad=(0, 2), sub_bands=5)

        self.b4_1 = TransitionBlock(channels[2], channels[3], dilation=2, temp_pad=(0, 2), sub_bands=5)
        self.b4_2 = BroadcastedBlock(channels[3], dilation=2, temp_pad=(0, 2), sub_bands=5)

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(channels[3], num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            x = x.unsqueeze(1)
        x = self.act1(self.bn1(self.conv1(x)))
        x = self.b1_1(x); x = self.b1_2(x)
        x = self.b2_1(x); x = self.b2_2(x)
        x = self.b3_1(x); x = self.b3_2(x)
        x = self.b4_1(x); x = self.b4_2(x)
        return self.fc(self.pool(x).flatten(1))


def build_model(name: str = "dilated_se_tcresnet", num_classes: int = 5, in_channels: int = 40, **kwargs) -> nn.Module:
    name = name.lower()
    if name in ["dilated_se_tcresnet", "dilated", "best"]:
        model = DilatedSE_TCResNet(in_channels=in_channels, num_classes=num_classes, **kwargs)
    elif name in ["dstcresnet", "ds_tcresnet"]:
        model = DSTCResNet(in_channels=in_channels, num_classes=num_classes, **kwargs)
    elif name in ["micro_bcresnet", "bcresnet", "bc_resnet"]:
        model = MicroBCResNet(num_classes=num_classes, **kwargs)
    elif name in ["reparam_tcresnet", "reparam", "reparam_se_tcresnet"]:
        from .reparam_kws import RepDilatedSE_TCResNet
        model = RepDilatedSE_TCResNet(
            in_channels=in_channels,
            num_classes=num_classes,
            channels=[14, 18, 24, 29],
            num_subcenters=7,
            **kwargs
        )
    elif name in ["subband_reparam_kws", "subband_kws", "subband"]:
        from .reparam_kws import SubBandRepDilatedKWS
        model = SubBandRepDilatedKWS(
            in_channels=in_channels,
            num_classes=num_classes,
            channels=[18, 18, 24, 34],
            num_subcenters=9,
            **kwargs
        )
    else:
        raise ValueError(f"Unknown model name: {name}")
    return model
