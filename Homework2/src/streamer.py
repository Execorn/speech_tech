"""Cache-based streaming inference (homework, part 2).

    streamer = Streamer(model, chunk=8, left=128)
    state = streamer.init_state()
    for piece in audio_pieces:                  # any lengths, e.g. 10 ms
        tokens, enc, state = streamer.step(piece, state)
    tokens, enc, state = streamer.flush(state)  # end of stream

step() returns the tokens emitted after this piece of audio and the encoder frames computed
(enc [n, 768]; check.py compares them with model.encode(..., chunk, left) and decodes them itself).
Everything the engine remembers must be in `state` (tensors, numbers, lists of them): check.py creates a
new Streamer object for every call, and `state` must not grow with the length of the stream.
"""

import torch
import torch.nn.functional as F


class Streamer:
    def __init__(self, model, chunk: int, left: int):
        assert chunk > 0 and left > 0, "streaming needs chunk >= 1 and left >= 1 frames"
        self.m, self.chunk, self.left = model, chunk, left

    def init_state(self):
        """State of a new stream. You may change it, but keep everything the engine remembers here."""
        enc, dev = self.m.encoder, next(self.m.parameters()).device
        d = enc.layers[0].norm_out.normalized_shape[0]
        return {
            "audio": torch.zeros(0, device=dev),        # samples not yet used by a whole mel frame
            "sub1": torch.zeros(64, 2, device=dev),     # inputs of subsampling conv 1 (2 = left zero padding)
            "sub2": torch.zeros(d, 2, device=dev),      # inputs of subsampling conv 2
            "frames": torch.zeros(0, d, device=dev),    # encoder-input frames waiting for a full chunk
            "pos": 0,                                   # position of the next chunk (rotary)
            "kv": [None] * len(enc.layers),             # per layer: K, V of the last `left` frames
            "conv": [None] * len(enc.layers),           # per layer: last k//2 depthwise-conv inputs
            "dec": None,                                # RNN-T decoder state (model.rnnt.greedy)
        }

    def _sub_step(self, conv, buf, new_in):
        s = buf if new_in is None else torch.cat([buf, new_in], dim=1)
        if s.size(1) < 5:
            return None, s
        m = (s.size(1) - 5) // 2 + 1
        end = 2 * (m - 1) + 5
        y = F.relu(F.conv1d(s[:, :end].unsqueeze(0), conv.weight, conv.bias, stride=2, padding=0))[0]
        return y, s[:, 2 * m:]

    def _encode_chunk(self, chunk_frames, pos, kv, conv_cache):
        enc = self.m.encoder
        dev = chunk_frames.device
        cur_len = chunk_frames.size(0)
        x = chunk_frames.unsqueeze(0)
        pos_cur = torch.arange(pos, pos + cur_len, device=dev)
        pad_false = torch.zeros(1, cur_len, dtype=torch.bool, device=dev)
        for i, layer in enumerate(enc.layers):
            x = x + 0.5 * layer.feed_forward1(layer.norm_feed_forward1(x))
            q, k, v = layer.self_attn.qkv(layer.norm_self_att(x), pos_cur)
            if kv[i] is not None:
                k_all = torch.cat([kv[i][0], k], dim=2)
                v_all = torch.cat([kv[i][1], v], dim=2)
            else:
                k_all, v_all = k, v
            attn_m = torch.ones(1, cur_len, k_all.size(2), dtype=torch.bool, device=dev)
            x = x + layer.self_attn.attend(q, k_all, v_all, attn_m)
            kv[i] = (k_all[:, :, -self.left:], v_all[:, :, -self.left:])
            c = layer.conv.pre(layer.norm_conv(x), pad_false)
            dw = layer.conv.depthwise_conv
            p = dw.kernel_size[0] // 2
            prev_c = conv_cache[i] if conv_cache[i] is not None else torch.zeros(
                1, c.size(1), p, device=dev, dtype=c.dtype
            )
            c_win = torch.cat([prev_c, c], dim=2)
            conv_cache[i] = c_win[:, :, -p:]
            c_pad = F.pad(c_win, (0, p))
            y_conv = F.conv1d(c_pad, dw.weight, dw.bias, padding=0, groups=dw.groups)
            x = x + layer.conv.post(y_conv)
            x = x + 0.5 * layer.feed_forward2(layer.norm_feed_forward2(x))
            x = layer.norm_out(x)
        return enc.out_proj(x), pos + cur_len

    def _decode(self, enc_chunks, dec, dev):
        if not enc_chunks:
            return [], torch.zeros(0, self.m.encoder.out_proj.out_features, device=dev), dec
        enc_all = torch.cat(enc_chunks, dim=1)
        out, dec = self.m.rnnt.greedy(enc_all, torch.tensor([enc_all.size(1)], device=dev), state=dec)
        return out[0][0], enc_all[0], dec

    @torch.no_grad()
    def step(self, audio, state):
        """audio: 1-d float tensor (16 kHz) of any length -> (new tokens: list[int], enc [n, 768], state).

        The pipeline; each stage keeps in `state` what the next call will still need:
        1. mel (model.features.mel + log as in LogMel): frame m = samples [160 m, 160 m + 320); windows
           overlap, so keep the samples that are not yet covered by a whole frame.
        2. subsampling (model.encoder.pre_encode.conv[0], [2], each + ReLU): conv k=5, stride 2, padding 2, output j
           needs inputs 2j-2 .. 2j+2. At the stream start the left padding is zeros; zeros on the right only in flush().
        3. encoder: wait for a full chunk of `chunk` frames, then repeat ConformerLayer.forward with caches:
           attention (self_attn.qkv / attend) over [K, V of at most `left` previous frames, the chunk], positions
           continue across chunks; depthwise conv (conv.pre / post) with the k//2 previous inputs and zeros after
           the chunk, as your depthwise_conv does; then model.encoder.out_proj.
        4. RNN-T greedy over the new frames: model.rnnt.greedy(enc, enc_len, state) continues from the decoder
           state of the previous call.
        """
        dev = next(self.m.parameters()).device
        wav = torch.as_tensor(audio, dtype=torch.float32, device=dev).reshape(-1)
        buf = torch.cat([state["audio"], wav])
        if buf.numel() >= 320:
            n_mel = (buf.numel() - 320) // 160 + 1
            used = 160 * (n_mel - 1) + 320
            mel = self.m.features.mel(buf[:used].unsqueeze(0))[0].clamp(1e-9, 1e9).log()
            audio_rem = buf[160 * n_mel:]
        else:
            mel = None
            audio_rem = buf

        pre = self.m.encoder.pre_encode.conv
        sub1_out, sub1_rem = self._sub_step(pre[0], state["sub1"], mel)
        sub2_out, sub2_rem = self._sub_step(pre[2], state["sub2"], sub1_out)

        frames = state["frames"] if sub2_out is None else torch.cat([state["frames"], sub2_out.transpose(0, 1)], dim=0)
        pos = state["pos"]
        kv = list(state["kv"])
        conv_cache = list(state["conv"])
        enc_chunks = []
        offset = 0
        while frames.size(0) - offset >= self.chunk:
            enc_chunk, pos = self._encode_chunk(frames[offset:offset + self.chunk], pos, kv, conv_cache)
            enc_chunks.append(enc_chunk)
            offset += self.chunk
        frames_rem = frames[offset:]

        tokens, enc, dec = self._decode(enc_chunks, state["dec"], dev)
        new_state = {
            "audio": audio_rem,
            "sub1": sub1_rem,
            "sub2": sub2_rem,
            "frames": frames_rem,
            "pos": pos,
            "kv": kv,
            "conv": conv_cache,
            "dec": dec,
        }
        return tokens, enc, new_state

    @torch.no_grad()
    def flush(self, state):
        """End of stream: finish the last, possibly incomplete, chunk (zeros on the right of the subsampling,
        as in the offline model) -> (tokens, enc, state of a new stream)."""
        dev = next(self.m.parameters()).device
        pre = self.m.encoder.pre_encode.conv
        if state["sub1"].size(1) > 2:
            sub1_pad = torch.zeros(state["sub1"].size(0), 2, device=dev, dtype=state["sub1"].dtype)
            sub1_out, _ = self._sub_step(pre[0], state["sub1"], sub1_pad)
        else:
            sub1_out = None

        sub2_buf = state["sub2"] if sub1_out is None else torch.cat([state["sub2"], sub1_out], dim=1)
        if sub2_buf.size(1) > 2:
            sub2_pad = torch.zeros(sub2_buf.size(0), 2, device=dev, dtype=sub2_buf.dtype)
            sub2_out, _ = self._sub_step(pre[2], sub2_buf, sub2_pad)
        else:
            sub2_out = None

        frames = state["frames"] if sub2_out is None else torch.cat([state["frames"], sub2_out.transpose(0, 1)], dim=0)
        pos = state["pos"]
        kv = list(state["kv"])
        conv_cache = list(state["conv"])
        enc_chunks = []
        offset = 0
        while offset < frames.size(0):
            end = min(offset + self.chunk, frames.size(0))
            enc_chunk, pos = self._encode_chunk(frames[offset:end], pos, kv, conv_cache)
            enc_chunks.append(enc_chunk)
            offset = end

        tokens, enc, _ = self._decode(enc_chunks, state["dec"], dev)
        return tokens, enc, self.init_state()
