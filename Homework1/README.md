# Sber Keyword Spotting (KWS) - MIPT 2026

Elite competitive ML pipeline for the **`keyword-spotting-mipt-2026`** Kaggle competition.

## 🎯 Task & Competition Requirements
- **Objective:** Classify 1.0s audio clips (16kHz mono) into 5 classes:
  - `salut`, `afina`, `sber`, `joy`, `filler`
- **Evaluation Metric:** Categorical Accuracy
- **Strict Constraints:**
  - **Parameters:** $\le 10,000$ (1e4)
  - **Multiply–Accumulate Operations (MACs):** $\le 1,000,000$ (1e6)

---

## 🏗️ Architecture Design: Dilated SE-TCResNet
To achieve maximum accuracy under the strict $\le 10\text{k}$ params and $\le 1\text{M}$ MACs budget:
- **Feature Extraction:** 40-band Log-Mel Spectrogram extracted on GPU in $\sim 2\text{ms}$ per batch ($16\text{kHz}, n\_fft=400, hop\_length=160$).
- **Dilated Depthwise Separable 1D Convolutions:** Dilations of 1 and 2 expand the temporal receptive field to over 250ms without adding a single extra parameter.
- **Squeeze-and-Excitation (SE-1D):** Dynamic channel-wise recalibration of acoustic features.
- **Complexity Metrics:**
  - **Parameters:** **9,747** (Limit: 10,000) $\rightarrow$ **PASS**
  - **MACs:** **457,416** (Limit: 1,000,000) $\rightarrow$ **PASS**

---

## 🚀 Competitive Training Enhancements
1. **SpecAugment:** Frequency Masking + Time Masking directly on GPU tensors.
2. **Waveform Augmentations:** $\pm 100\text{ms}$ random time shifting + additive noise.
3. **Mixup & Cooldown:** Audio Mixup ($\alpha = 0.2$) during training, automatically disabled in the final 3 epochs for boundary calibration.
4. **Optimization:** AdamW with Cosine Annealing with 2-epoch linear warmup.
5. **Model EMA:** Exponential Moving Average ($\beta = 0.999$) with step warmup.
6. **Inference with TTA:** Test-Time Augmentation (original + slight forward/backward temporal shifts).

---

## 📂 Project Structure
```
speech_tech/
├── configs/
│   └── default.yaml         # Full training and hyperparameter configuration
├── src/
│   ├── dataset.py           # Waveform loading, augmentations, GPU Mel-preprocessor, Mixup
│   ├── evaluate.py          # Validation evaluation, per-class accuracy, loss tracking
│   ├── predict.py           # Test inference with TTA, outputs competition format
│   ├── utils.py             # Reproducibility seeds, AverageMeter, ModelEMA, checkpointing
│   └── models/
│       ├── kws_models.py    # DilatedSE_TCResNet and DSTCResNet architectures
│       └── verifier.py      # Automated constraints check (ptflops + thop)
├── run_train.py             # Main CLI training & submission pipeline
├── submit_to_kaggle.py      # One-click CLI Kaggle submission & status check
├── submission.csv           # Ready-to-submit predictions
└── checkpoints/             # Saved best model weights
```

---

## ⚡ Quickstart

### 1. Activate Virtual Environment
```bash
source .venv/bin/activate
```

### 2. Verify Model Constraints
```bash
python -c "
from src.models import build_model, verify_competition_constraints
verify_competition_constraints(build_model('dilated_se_tcresnet'))
"
```

### 3. Run Full Training (e.g. 25 Epochs)
```bash
python run_train.py --epochs 25 --batch-size 128 --num-workers 4
```

### 4. Submit to Kaggle
```bash
python submit_to_kaggle.py -f submission.csv -m "Dilated SE-TCResNet with SpecAugment and TTA"
```
