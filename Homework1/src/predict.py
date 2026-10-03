"""
Inference script to generate competition submission CSV.
Strictly matches required format:
index,label
0,salut
1,sber
...
"""

import os
import torch
import torch.nn as nn
import pandas as pd
from torch.utils.data import DataLoader
from tqdm import tqdm
from src.dataset import KWSTestDataset, MelPreprocessor, ID2LABEL


@torch.no_grad()
def generate_predictions(
    model: nn.Module,
    test_loader: DataLoader,
    preprocessor: nn.Module,
    device: torch.device,
    use_tta: bool = True
) -> pd.DataFrame:
    model.eval()
    preprocessor.eval()
    
    results = []
    
    for wavs, indices, paths in tqdm(test_loader, desc="Generating Predictions"):
        wavs = wavs.to(device, non_blocking=True)
        
        if use_tta:
            # 5-Point Test-Time Augmentation: Original, +/-320 samples (+/-20ms), +/-640 samples (+/-40ms)
            w_p320 = torch.zeros_like(wavs); w_p320[:, 320:] = wavs[:, :-320]
            w_m320 = torch.zeros_like(wavs); w_m320[:, :-320] = wavs[:, 320:]
            w_p640 = torch.zeros_like(wavs); w_p640[:, 640:] = wavs[:, :-640]
            w_m640 = torch.zeros_like(wavs); w_m640[:, :-640] = wavs[:, 640:]
            
            s0 = preprocessor(wavs)
            s_p320 = preprocessor(w_p320)
            s_m320 = preprocessor(w_m320)
            s_p640 = preprocessor(w_p640)
            s_m640 = preprocessor(w_m640)
            
            p0 = torch.softmax(model(s0), dim=-1)
            p_p320 = torch.softmax(model(s_p320), dim=-1)
            p_m320 = torch.softmax(model(s_m320), dim=-1)
            p_p640 = torch.softmax(model(s_p640), dim=-1)
            p_m640 = torch.softmax(model(s_m640), dim=-1)
            
            probs = (p0 * 0.40) + (p_p320 * 0.20) + (p_m320 * 0.20) + (p_p640 * 0.10) + (p_m640 * 0.10)
        else:
            specs = preprocessor(wavs)
            logits = model(specs)
            probs = torch.softmax(logits, dim=-1)
            
        preds = probs.argmax(dim=-1).cpu().numpy()
        
        for idx, pred_id in zip(indices.numpy(), preds):
            results.append({
                "index": int(idx),
                "label": ID2LABEL[int(pred_id)]
            })
            
    df_sub = pd.DataFrame(results).sort_values("index").reset_index(drop=True)
    return df_sub


def create_submission(
    model: nn.Module,
    test_manifest_path: str,
    test_data_dir: str,
    output_path: str,
    preprocessor: nn.Module,
    device: torch.device,
    batch_size: int = 64,
    use_tta: bool = True
) -> pd.DataFrame:
    test_ds = KWSTestDataset(test_manifest_path, test_data_dir)
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    df_sub = generate_predictions(
        model=model,
        test_loader=test_loader,
        preprocessor=preprocessor,
        device=device,
        use_tta=use_tta
    )
    
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    df_sub.to_csv(output_path, index=False)
    print(f"\nGenerated submission saved to: {output_path}")
    print(f"Shape: {df_sub.shape}")
    print("Class distribution in predictions:")
    print(df_sub["label"].value_counts())
    print("\nFirst 10 rows:")
    print(df_sub.head(10))
    
    return df_sub
