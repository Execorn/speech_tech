"""What makes the encoder streaming: the attention mask and the time convolution (homework, part 1).

Encoder frames are 40 ms. With chunk = C, frame t may only use frames up to the end of its chunk
(and at most `left` frames before the start of the chunk); chunk = 0 is the offline model.
Frame t covers audio [0.04 t, 0.04 t + 0.04) but, because of the subsampling convolutions and the mel window,
needs audio up to 0.04 t + 0.08 s, i.e. 40 ms after its own end.
"""

import torch
import torch.nn.functional as F
from torch import nn


def attention_mask(T: int, chunk: int, left: int, device=None) -> torch.Tensor:
    """[T, T] bool, True = query t may attend to key s. chunk >= 1 and left >= 1 (chunk = 0: offline)."""
    if chunk == 0:
        return torch.ones(T, T, dtype=torch.bool, device=device)
    t = torch.arange(T, device=device)
    chunk_start = (t // chunk) * chunk
    chunk_end = chunk_start + chunk
    s = t[None, :]
    return (s >= chunk_start[:, None] - left) & (s < chunk_end[:, None])


def depthwise_conv(x: torch.Tensor, conv: nn.Conv1d, chunk: int) -> torch.Tensor:
    """Depthwise conv over time, x [B, d, T]. Offline (chunk = 0): symmetric 'same' conv."""
    k = conv.kernel_size[0]
    if chunk == 0:
        return F.conv1d(x, conv.weight, conv.bias, padding=k // 2, groups=conv.groups)
    B, d, T = x.shape
    if T == 0:
        return x
    p = k // 2
    n_chunks = (T + chunk - 1) // chunk
    T_pad = n_chunks * chunk
    xp = F.pad(x, (p, T_pad - T))
    w = xp.unfold(2, chunk + p, chunk).transpose(1, 2).reshape(B * n_chunks, d, chunk + p)
    w = F.pad(w, (0, p))
    y = F.conv1d(w, conv.weight, conv.bias, padding=0, groups=conv.groups)
    return y.reshape(B, n_chunks, d, chunk).transpose(1, 2).reshape(B, d, T_pad)[:, :, :T]
