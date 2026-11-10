"""Fine-tune the offline model into a streaming one.

python train.py --init base.pt --out stream.pt --chunk 8 --left 128

Budget (do not exceed in the graded run): --steps 1000 x --batch_sec 200 s of audio (~55 h).
"""

import argparse
import math
import os
import random
import time

import torch
import torch.nn.functional as F
import torchaudio

from src.data import ASRDataset, DurationBatchSampler
from src.features import SpecAugment
from src.metrics import wer
from src.model import ASR
from src.text import normalize


class ConcatDataset(torch.utils.data.Dataset):
    def __init__(self, base, prob, max_n, max_dur, gap, seed):
        self.base = base
        rng = random.Random(seed)
        n = len(base)
        self.items, self.durations = [], []
        for i in range(n):
            if rng.random() < prob and max_n >= 2:
                k = rng.randint(2, max_n)
                entries = [(0, i)]
                dur = base.rows[i]["duration"]
                for _ in range(k - 1):
                    j = rng.randrange(n)
                    gap_samples = int(rng.uniform(0.0, gap) * 16000)
                    add_dur = gap_samples / 16000.0 + base.rows[j]["duration"]
                    if dur + add_dur <= max_dur:
                        entries.append((gap_samples, j))
                        dur += add_dur
                    else:
                        break
                self.items.append(entries)
                self.durations.append(dur)
            else:
                self.items.append([(0, i)])
                self.durations.append(base.rows[i]["duration"])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        entries = self.items[i]
        if len(entries) == 1:
            return self.base[entries[0][1]]
        wavs, texts = [], []
        for pos, (gap_samples, idx) in enumerate(entries):
            item = self.base[idx]
            if pos > 0 and gap_samples > 0:
                wavs.append(torch.randn(gap_samples, dtype=torch.float32) * 1e-4)
            wavs.append(item["wav"])
            t = normalize(item["row"]["text"])
            if t:
                texts.append(t)
        wav = torch.cat(wavs, dim=0)
        text = " ".join(texts)
        row = {"text": text, "duration": wav.numel() / 16000.0}
        out = {"idx": i, "row": row, "wav": wav}
        if self.base.tokenizer is not None:
            out["tokens"] = torch.tensor(self.base.tokenizer.encode(text))
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data", help="directory with train.jsonl, dev.jsonl and the audio")
    ap.add_argument("--init", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunk", type=int, required=True, help="> 0, frames of 40 ms")
    ap.add_argument("--left", type=int, default=128, help="> 0, left context in frames")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch_sec", type=float, default=200)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--max_dur", type=float, default=20)
    # TODO bonus: knowledge distillation from the offline model
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--kd_weight", type=float, default=0.0)
    ap.add_argument("--ctc_kd_weight", type=float, default=0.0)
    ap.add_argument("--concat_prob", type=float, default=0.0)
    ap.add_argument("--concat_max_n", type=int, default=3)
    ap.add_argument("--concat_max_dur", type=float, default=32.0)
    ap.add_argument("--concat_gap", type=float, default=0.2)
    ap.add_argument("--dct_chunks", type=int, nargs="+", default=None)
    a = ap.parse_args()

    assert a.chunk > 0 and a.left > 0, "streaming model: chunk > 0 and left > 0"
    assert a.grad_accum >= 1
    if a.dct_chunks is not None:
        assert all(c > 0 for c in a.dct_chunks)
    torch.manual_seed(a.seed)
    dev = torch.device("cuda")
    amp = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16  # T4 (sm75): fp16
    model = ASR.load(a.init, dev).float().train()
    # TODO bonus: the offline model as a teacher
    teacher = None
    if a.kd_weight > 0 or a.ctc_kd_weight > 0:
        teacher_path = "base.pt" if os.path.exists("base.pt") else os.path.join(os.path.dirname(os.path.abspath(a.init)), "base.pt")
        if not os.path.exists(teacher_path):
            teacher_path = a.init
        teacher = ASR.load(teacher_path, dev).to(dtype=amp).eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
    train = ASRDataset(f"{a.data}/train.jsonl", tokenizer=model.tokenizer, max_dur=a.max_dur)
    if a.concat_prob > 0:
        dataset = ConcatDataset(train, a.concat_prob, a.concat_max_n, a.concat_max_dur, a.concat_gap, a.seed)
        durations = dataset.durations
    else:
        dataset = train
        durations = [r["duration"] for r in train.rows]
    sampler = DurationBatchSampler(durations, a.batch_sec / a.grad_accum, shuffle=True, seed=a.seed)
    loader = torch.utils.data.DataLoader(dataset, batch_sampler=sampler, collate_fn=ASRDataset.collate, num_workers=4)
    spec_augment = SpecAugment()
    params = [p for n, p in model.named_parameters() if not n.startswith("features")]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / max(1, a.warmup)) * 0.5 * (1 + math.cos(math.pi * min(1, s / a.steps))))
    scaler = torch.amp.GradScaler(init_scale=1024.0, enabled=amp == torch.float16)
    dct_rng = random.Random(a.seed)

    step, epoch, t0, audio_h = 0, 0, time.time(), 0.0
    accum, loss_sum = 0, 0.0
    opt.zero_grad(set_to_none=True)
    while step < a.steps:
        sampler.set_epoch(epoch)
        for b in loader:
            x, n = b["wav"].to(dev), b["wav_len"].to(dev)
            y, y_len = b["tokens"].to(dev), b["tokens_len"].to(dev)
            with torch.no_grad():
                mel_clean, mel_len = model.features(x, n)
                mel = spec_augment(mel_clean)
            cur_chunk = dct_rng.choice(a.dct_chunks) if a.dct_chunks else a.chunk
            with torch.autocast("cuda", dtype=amp):
                enc, enc_len = model.encoder(mel, mel_len, cur_chunk, a.left)
                logits = model.rnnt(enc, y)
            loss = torchaudio.functional.rnnt_loss(logits.float(), y.int(), enc_len.int(), y_len.int(),
                                                   blank=model.rnnt.blank, reduction="mean",
                                                   fused_log_softmax=False)  # the joint gives log-probs
            # TODO bonus: extra losses (e.g. distillation) go here
            if teacher is not None:
                with torch.no_grad(), torch.autocast("cuda", dtype=amp):
                    t_enc, _ = teacher.encoder(mel_clean, mel_len, 0, 0)
                enc_mask = torch.arange(enc.size(1), device=dev)[None] < enc_len[:, None]
                if a.kd_weight > 0:
                    loss = loss + a.kd_weight * F.mse_loss(enc.float()[enc_mask], t_enc.float()[enc_mask])
                if a.ctc_kd_weight > 0:
                    with torch.autocast("cuda", dtype=amp):
                        s_ctc = model.ctc(enc)
                        with torch.no_grad():
                            t_ctc = teacher.ctc(t_enc)
                    loss = loss + a.ctc_kd_weight * F.kl_div(
                        s_ctc.float()[enc_mask], t_ctc.float()[enc_mask], reduction="batchmean", log_target=True
                    )
            scaler.scale(loss / a.grad_accum).backward()
            loss_sum += loss.item()
            accum += 1
            audio_h += float(n.sum()) / 16000 / 3600
            if accum == a.grad_accum:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 5.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                step_loss = loss_sum / a.grad_accum
                accum, loss_sum = 0, 0.0
                if step % 100 == 0 or step == a.steps:
                    print(f"step {step} loss {step_loss:.3f} lr {sched.get_last_lr()[0]:.2e} "
                          f"audio {audio_h:.1f} h  {time.time() - t0:.0f} s", flush=True)
                if step >= a.steps:
                    break
        epoch += 1

    model.stream = {"chunk": a.chunk, "left": a.left}
    model.save(a.out)
    model.eval()
    dev_set = ASRDataset(f"{a.data}/dev.jsonl")
    hyps = model.transcribe(dev_set, a.chunk, a.left)
    print(f"dev WER {100 * wer([r['text'] for r in dev_set.rows], hyps):.2f}%  (chunk {a.chunk}, left {a.left})")


if __name__ == "__main__":
    main()
