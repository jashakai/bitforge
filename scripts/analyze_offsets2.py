"""Per-BLOCK offset analysis (the structure GPTQ actually produced).

blocksize=128 with in_features=2048 => 16 independent ternary grids per row,
each with its own (alpha, mu). Measures |mu|/alpha per block to decide whether
a symmetric format (TQ1_0/TQ2_0) is viable or an asymmetric one is required.
"""
import json, os
import torch
from safetensors import safe_open

DST = r"E:\bitforge\models\qwen3-next-80b-ternary"
BLK = 128
idx = json.load(open(os.path.join(DST, "model.safetensors.index.json")))
wmap = idx["weight_map"]

for key in ["model.layers.0.mlp.experts.gate_up_proj",
            "model.layers.24.mlp.experts.gate_up_proj",
            "model.layers.47.mlp.experts.down_proj"]:
    with safe_open(os.path.join(DST, wmap[key]), framework="pt") as f:
        W = f.get_tensor(key)
    print(f"\n=== {key} shape {tuple(W.shape)} ===")

    ratios, nvals, zero_frac = [], [], []
    for e in range(0, W.shape[0], 128):
        We = W[e].float()
        for r in range(0, We.shape[0], 211):
            row = We[r]
            for b in range(0, row.numel(), BLK):
                blk = row[b:b + BLK]
                vals = torch.unique(blk)
                nvals.append(vals.numel())
                if vals.numel() == 3:
                    lo, mid, hi = [v.item() for v in vals]
                    alpha = (hi - lo) / 2
                    mu = mid
                elif vals.numel() == 2:
                    lo, hi = [v.item() for v in vals]
                    alpha = (hi - lo) / 2
                    mu = (hi + lo) / 2
                else:
                    continue
                if alpha > 1e-9:
                    ratios.append(abs(mu) / alpha)
                    # how much of the block sits at the middle level
                    zero_frac.append((blk == mid if vals.numel() == 3
                                      else blk == lo).float().mean().item())

    nv = torch.tensor(nvals, dtype=torch.float)
    print(f"blocks sampled: {len(nvals)}")
    print(f"distinct values per 128-block: min {int(nv.min())} "
          f"median {int(nv.median())} max {int(nv.max())} "
          f"| <=3 values: {(nv <= 3).float().mean()*100:.1f}%")
    if ratios:
        rt = torch.tensor(ratios)
        print(f"|mu|/alpha : mean {rt.mean():.4f} median {rt.median():.4f} "
              f"p90 {rt.quantile(0.9):.4f} max {rt.max():.4f}")
        print(f"  blocks with |mu|/alpha > 0.05: {(rt > 0.05).float().mean()*100:.1f}%")
        print(f"  blocks with |mu|/alpha > 0.15: {(rt > 0.15).float().mean()*100:.1f}%")
        zf = torch.tensor(zero_frac)
        print(f"middle-level occupancy: mean {zf.mean()*100:.1f}%")
    del W
