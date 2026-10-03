"""
CLI Entrypoint for Keyword Spotting Training and Kaggle Submission Generation.
"""

import argparse
import os
import torch

from src.train import train_kws
from src.predict import create_submission
from src.dataset import MelPreprocessor


def main():
    parser = argparse.ArgumentParser(description="Train KWS model for Kaggle competition")
    parser.add_argument("--data-dir", type=str, default="data", help="Path to data directory")
    parser.add_argument("--model", type=str, default="subband_reparam_kws", choices=["subband_reparam_kws", "reparam_tcresnet", "dilated_se_tcresnet", "dstcresnet", "micro_bcresnet"])
    parser.add_argument("--epochs", type=int, default=30, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size for training")
    parser.add_argument("--lr", type=float, default=2.5e-3, help="Learning rate")
    parser.add_argument("--weight-decay", type=float, default=1e-2, help="Weight decay")
    parser.add_argument("--mixup-alpha", type=float, default=0.2, help="Mixup alpha parameter")
    parser.add_argument("--label-smoothing", type=float, default=0.05, help="Label smoothing")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader num workers")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--output-sub", type=str, default="submission.csv", help="Submission output path")
    parser.add_argument("--no-tta", action="store_true", help="Disable Test-Time Augmentation")
    parser.add_argument("--train-manifest", type=str, default=None, help="Path to train manifest")
    parser.add_argument("--val-manifest", type=str, default=None, help="Path to val manifest")
    parser.add_argument("--teacher-logits", type=str, default="data/teacher_train_logits_curated.pt", help="Path to precomputed teacher logits")
    parser.add_argument("--kd-temperature", type=float, default=3.0, help="Distillation temperature")
    parser.add_argument("--kd-alpha", type=float, default=0.7, help="Distillation loss weight")
    parser.add_argument("--hop-length", type=int, default=128, help="STFT hop length (128 = 8ms, 160 = 10ms)")
    
    args = parser.parse_args()
    
    # 1. Train model
    best_model = train_kws(
        data_dir=args.data_dir,
        train_manifest=args.train_manifest,
        val_manifest=args.val_manifest,
        model_name=args.model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        mixup_alpha=args.mixup_alpha,
        label_smoothing=args.label_smoothing,
        num_workers=args.num_workers,
        seed=args.seed,
        teacher_logits_path=args.teacher_logits,
        kd_temperature=args.kd_temperature,
        kd_alpha=args.kd_alpha,
        hop_length=args.hop_length,
    )
    
    # 2. Switch to deploy mode if model supports structural re-parameterization
    best_model.eval()
    if hasattr(best_model, "switch_to_deploy"):
        print("\nSwitching best model to deploy mode (algebraic branch fusion)...")
        best_model.switch_to_deploy()
        
    # Verify final deployed constraints
    from src.models import verify_competition_constraints
    input_frames = 126 if args.hop_length <= 130 else 101
    print("\nVerifying final model competition constraints on CPU...")
    verify_competition_constraints(best_model.cpu(), input_shape=(40, input_frames), device="cpu")
    best_model = best_model.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
        
    # 3. Generate Kaggle submission
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    preprocessor = MelPreprocessor(hop_length=args.hop_length).to(device)
    test_manifest = os.path.join(args.data_dir, "test/manifest.csv")
    test_data_dir = os.path.join(args.data_dir, "test")
    
    print("\nGenerating final submission on test set...")
    df_sub = create_submission(
        model=best_model,
        test_manifest_path=test_manifest,
        test_data_dir=test_data_dir,
        output_path=args.output_sub,
        preprocessor=preprocessor,
        device=device,
        batch_size=args.batch_size,
        use_tta=not args.no_tta
    )
    
    # Verification of submission file
    assert os.path.exists(args.output_sub), f"File {args.output_sub} was not created!"
    assert len(df_sub) == 2289, f"Expected 2289 rows, got {len(df_sub)}"
    assert list(df_sub.columns) == ["index", "label"], f"Expected ['index', 'label'], got {list(df_sub.columns)}"
    assert df_sub["label"].isnull().sum() == 0, "Found null values in predictions!"
    print(f"\n[SUCCESS] Submission verified and ready: {args.output_sub}")


if __name__ == "__main__":
    main()
