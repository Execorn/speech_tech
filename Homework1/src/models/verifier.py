"""
Verification module to ensure models strictly satisfy the competition limits:
- Parameters: <= 10,000 (1e4)
- Multiply-Accumulate Operations (MACs): <= 1,000,000 (1e6)
"""

import torch
import torch.nn as nn
from ptflops import get_model_complexity_info
from thop import profile


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_macs_and_params(model: nn.Module, input_shape=(40, 101), device="cpu"):
    model_eval = model.to(device)
    model_eval.eval()
    
    # 1. PTFLOPS
    macs_pt, params_pt = get_model_complexity_info(
        model_eval,
        input_shape,
        as_strings=False,
        print_per_layer_stat=False,
        verbose=False
    )
    
    # 2. THOP
    dummy_input = torch.randn(1, *input_shape, device=device)
    macs_thop, params_thop = profile(model_eval, inputs=(dummy_input,), verbose=False)
    
    trainable_params = count_parameters(model)
    
    return {
        "trainable_params": trainable_params,
        "ptflops_params": int(params_pt),
        "ptflops_macs": int(macs_pt),
        "thop_params": int(params_thop),
        "thop_macs": int(macs_thop),
    }


def verify_competition_constraints(
    model: nn.Module,
    input_shape=(40, 101),
    max_params: int = 10_000,
    max_macs: int = 1_000_000,
    raise_on_violation: bool = True,
    device: str = "cpu"
) -> dict:
    stats = count_macs_and_params(model, input_shape=input_shape, device=device)
    
    params = max(stats["trainable_params"], stats["ptflops_params"], stats["thop_params"])
    macs = max(stats["ptflops_macs"], stats["thop_macs"])
    
    valid_params = params <= max_params
    valid_macs = macs <= max_macs
    passed = valid_params and valid_macs
    
    summary = {
        "passed": passed,
        "params": params,
        "max_params": max_params,
        "macs": macs,
        "max_macs": max_macs,
        "stats": stats
    }
    
    msg = (
        f"Model Constraints Check:\n"
        f"  - Parameters: {params:,} / {max_params:,} ({'PASSED' if valid_params else 'FAILED'})\n"
        f"  - MACs:       {macs:,} / {max_macs:,} ({'PASSED' if valid_macs else 'FAILED'})"
    )
    print(msg)
    
    if raise_on_violation and not passed:
        raise ValueError(f"Competition constraints violated! {msg}")
        
    return summary
