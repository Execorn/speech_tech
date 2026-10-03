"""
Audio Dataset, Augmentations, and GPU Feature Extraction for Keyword Spotting.
"""

import os
import random
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import soundfile as sf
import torchaudio.transforms as T
from torch.utils.data import Dataset, DataLoader

LABEL2ID = {
    "salut": 0,
    "afina": 1,
    "sber": 2,
    "joy": 3,
    "filler": 4,
}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}
NUM_CLASSES = 5
SAMPLE_RATE = 16000
EXPECTED_LEN = 16000  # 1 second


class TimeShiftAugmentation:
    """Randomly shifts the waveform in time by up to max_shift samples with zero-padding."""
    def __init__(self, max_shift: int = 1600):  # +/- 100ms
        self.max_shift = max_shift

    def __call__(self, wav: np.ndarray) -> np.ndarray:
        shift = random.randint(-self.max_shift, self.max_shift)
        if shift == 0:
            return wav
        out = np.zeros_like(wav)
        if shift > 0:
            out[shift:] = wav[:-shift]
        else:
            out[:shift] = wav[-shift:]
        return out


class AdditiveNoiseAugmentation:
    """Adds small random gaussian noise to the waveform."""
    def __init__(self, snr_low_db: float = 15.0, snr_high_db: float = 35.0, p: float = 0.5):
        self.snr_low_db = snr_low_db
        self.snr_high_db = snr_high_db
        self.p = p

    def __call__(self, wav: np.ndarray) -> np.ndarray:
        if random.random() > self.p:
            return wav
        signal_power = np.mean(wav ** 2) + 1e-9
        snr_db = random.uniform(self.snr_low_db, self.snr_high_db)
        snr = 10 ** (snr_db / 10.0)
        noise_power = signal_power / snr
        noise = np.random.normal(0, np.sqrt(noise_power), wav.shape).astype(np.float32)
        return wav + noise


class SpectralPreEmphasis:
    """Simulates far-field frequency response and acoustic high-pass filtering."""
    def __init__(self, alpha_min: float = 0.85, alpha_max: float = 0.95, p: float = 0.35):
        self.alpha_min = alpha_min
        self.alpha_max = alpha_max
        self.p = p

    def __call__(self, wav: np.ndarray) -> np.ndarray:
        if random.random() > self.p:
            return wav
        alpha = random.uniform(self.alpha_min, self.alpha_max)
        filtered = np.empty_like(wav)
        filtered[0] = wav[0]
        filtered[1:] = wav[1:] - alpha * wav[:-1]
        max_val = np.max(np.abs(filtered))
        if max_val > 1e-6:
            filtered = filtered / max_val
        return filtered.astype(np.float32)


class SyntheticReverb:
    """Simulates smart-speaker far-field room reflections using decaying exponential impulse response."""
    def __init__(self, sample_rate: int = 16000, t60_min: float = 0.08, t60_max: float = 0.25, p: float = 0.30):
        self.sample_rate = sample_rate
        self.t60_min = t60_min
        self.t60_max = t60_max
        self.p = p

    def __call__(self, wav: np.ndarray) -> np.ndarray:
        if random.random() > self.p:
            return wav
        t60 = random.uniform(self.t60_min, self.t60_max)
        rir_len = int(t60 * self.sample_rate)
        if rir_len < 100:
            return wav
        t = np.arange(rir_len) / self.sample_rate
        decay = np.exp(-6.91 * t / t60)
        rir = np.random.randn(rir_len).astype(np.float32) * decay
        rir[0] = 1.0
        rir /= (np.sqrt(np.sum(rir ** 2)) + 1e-9)
        rev = np.convolve(wav, rir, mode="full")[:len(wav)]
        max_val = np.max(np.abs(rev))
        if max_val > 1e-6:
            rev = rev / max_val
        return rev.astype(np.float32)


class SpecAugment(nn.Module):
    """
    SpecAugment: Frequency Masking and Time Masking applied directly to Mel-Spectrogram batches.
    """
    def __init__(self, freq_mask_param: int = 6, time_mask_param: int = 15, num_masks: int = 2):
        super().__init__()
        self.freq_mask = T.FrequencyMasking(freq_mask_param)
        self.time_mask = T.TimeMasking(time_mask_param)
        self.num_masks = num_masks

    def forward(self, spec: torch.Tensor) -> torch.Tensor:
        # spec: (B, C, T) or (B, 1, C, T)
        for _ in range(self.num_masks):
            spec = self.freq_mask(spec)
            spec = self.time_mask(spec)
        return spec


class MelPreprocessor(nn.Module):
    """
    High-throughput GPU Mel-Spectrogram extractor and normalizer.
    Converts (B, 16000) raw audio waveforms into (B, 40, 101) Log-Mel spectrograms.
    """
    def __init__(
        self,
        sample_rate: int = 16000,
        n_fft: int = 400,
        win_length: int = 400,
        hop_length: int = 160,
        n_mels: int = 40,
        f_min: float = 20.0,
        f_max: float = 7600.0,
        eps: float = 1e-9,
    ):
        super().__init__()
        self.eps = eps
        self.mel_transform = T.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            win_length=win_length,
            hop_length=hop_length,
            n_mels=n_mels,
            f_min=f_min,
            f_max=f_max,
        )

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        # wav: (B, 16000)
        # Always compute Mel-spectrogram, log, and instance norm in float32 to prevent float16 underflow
        device_type = wav.device.type
        with torch.amp.autocast(device_type, enabled=False):
            w = wav.float()
            mel = self.mel_transform(w)
            log_mel = torch.log(mel + 1e-6)
            mean = log_mel.mean(dim=[-2, -1], keepdim=True)
            std = log_mel.std(dim=[-2, -1], keepdim=True) + 1e-5
            normed = (log_mel - mean) / std
        return normed


class KWSDataset(Dataset):
    """
    PyTorch Dataset for Keyword Spotting training and validation.
    """
    def __init__(
        self,
        csv_path: str,
        data_dir: str,
        is_train: bool = True,
        augment: bool = True,
        max_shift: int = 1600,
    ):
        self.df = pd.read_csv(csv_path)
        self.data_dir = data_dir
        self.is_train = is_train
        self.augment = augment and is_train
        
        self.time_shift = TimeShiftAugmentation(max_shift=max_shift)
        self.pre_emphasis = SpectralPreEmphasis(p=0.35)
        self.reverb = SyntheticReverb(p=0.30)
        self.add_noise = AdditiveNoiseAugmentation(p=0.4)
        
        self.paths = self.df["path"].values
        self.labels = [LABEL2ID[l] for l in self.df["label"].values]

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, int]:
        rel_path = self.paths[idx]
        full_path = os.path.join(self.data_dir, rel_path)
        
        wav, sr = sf.read(full_path, dtype="float32")
        
        # Ensure exact 16000 samples
        if len(wav) < EXPECTED_LEN:
            wav = np.pad(wav, (0, EXPECTED_LEN - len(wav)))
        elif len(wav) > EXPECTED_LEN:
            wav = wav[:EXPECTED_LEN]
            
        # Peak normalization for consistent dynamic range across recording conditions
        peak = np.max(np.abs(wav))
        if peak > 1e-6:
            wav = wav / peak
            
        if self.augment:
            wav = self.time_shift(wav)
            wav = self.pre_emphasis(wav)
            wav = self.reverb(wav)
            wav = self.add_noise(wav)
            
        return torch.from_numpy(wav).float(), self.labels[idx], idx


class KWSTestDataset(Dataset):
    """
    PyTorch Dataset for Test inference.
    """
    def __init__(self, csv_path: str, data_dir: str):
        self.df = pd.read_csv(csv_path)
        self.data_dir = data_dir
        self.indices = self.df["index"].values
        self.paths = self.df["path"].values

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, str]:
        rel_path = self.paths[idx]
        full_path = os.path.join(self.data_dir, rel_path)
        
        wav, sr = sf.read(full_path, dtype="float32")
        if len(wav) < EXPECTED_LEN:
            wav = np.pad(wav, (0, EXPECTED_LEN - len(wav)))
        elif len(wav) > EXPECTED_LEN:
            wav = wav[:EXPECTED_LEN]
            
        # Peak normalization
        peak = np.max(np.abs(wav))
        if peak > 1e-6:
            wav = wav / peak
            
        return torch.from_numpy(wav).float(), int(self.indices[idx]), rel_path


def apply_mixup(x: torch.Tensor, y: torch.Tensor, alpha: float = 0.2):
    """
    Applies Mixup augmentation to inputs and one-hot labels.
    """
    if alpha <= 0:
        return x, y
    lam = np.random.beta(alpha, alpha)
    batch_size = x.size(0)
    index = torch.randperm(batch_size, device=x.device)
    
    mixed_x = lam * x + (1 - lam) * x[index]
    
    # One-hot encode targets
    y_one_hot = torch.zeros(batch_size, NUM_CLASSES, device=y.device).scatter_(1, y.unsqueeze(1), 1.0)
    mixed_y = lam * y_one_hot + (1 - lam) * y_one_hot[index]
    
    return mixed_x, mixed_y
