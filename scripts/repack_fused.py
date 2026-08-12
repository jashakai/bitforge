"""One-time streaming repack: per-expert checkpoint -> fused-expert checkpoint.

Reads Qwen3-Next-80B shards lazily (safetensors), fuses each layer's 512x3
expert tensors into the transformers-5.x fused layout:
    model.layers.N.mlp.experts.gate_up_proj  [512, 1024, 2048]  (cat(gate, up))
    model.layers.N.mlp.experts.down_proj     [512, 2048, 512]
Everything else passes through unchanged. Peak RAM ~8GB (vs ~320GB commit the
on-the-fly converter needed). Output loads directly with no conversion step.
"""
import json
import os
import re
import shutil

import torch
from safetensors import safe_open
from safetensors.torch import save_file

SRC = r"F:\bitforge-models\qwen3-next-80b-bf16"
DST = r"F:\bitforge-models\qwen3-next-80b-fused"
SHARD_BYTES = 4 * 1024**3

os.makedirs(DST, exist_ok=True)
idx = json.load(open(os.path.join(SRC, "model.safetensors.index.json")))
wmap = idx["weight_map"]

handles = {}
def get(key):
    shard = wmap[key]
    if shard not in handles:
        handles[shard] = safe_open(os.path.join(SRC, shard), framework="pt")
    return handles[shard].get_tensor(key)

expert_re = re.compile(r"model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate|up|down)_proj\.weight")
layers = sorted({int(m.group(1)) for k in wmap if (m := expert_re.match(k))})
n_experts = 1 + max(int(m.group(2)) for k in wmap if (m := expert_re.match(k)))
passthrough = [k for k in wmap if not expert_re.match(k)]
print(f"{len(layers)} MoE layers, {n_experts} experts, {len(passthrough)} passthrough tensors")

out_shard, out_bytes, out_idx, shard_no = {}, 0, {}, 0
def flush(force=False):
    global out_shard, out_bytes, shard_no
    if not out_shard or (out_bytes < SHARD_BYTES and not force):
        return
    name = f"model-fused-{shard_no:05d}.safetensors"
    save_file(out_shard, os.path.join(DST, name))
    for k in out_shard:
        out_idx[k] = name
    print(f"[shard {shard_no}] {len(out_shard)} tensors, {out_bytes/1e9:.1f}GB")
    out_shard, out_bytes = {}, 0
    shard_no += 1

def put(key, tensor):
    global out_bytes
    out_shard[key] = tensor
    out_bytes += tensor.numel() * tensor.element_size()
    flush()

for li in layers:
    gate_up = torch.stack([
        torch.cat([get(f"model.layers.{li}.mlp.experts.{e}.gate_proj.weight"),
                   get(f"model.layers.{li}.mlp.experts.{e}.up_proj.weight")], dim=0)
        for e in range(n_experts)])
    put(f"model.layers.{li}.mlp.experts.gate_up_proj", gate_up.contiguous())
    down = torch.stack([
        get(f"model.layers.{li}.mlp.experts.{e}.down_proj.weight")
        for e in range(n_experts)])
    put(f"model.layers.{li}.mlp.experts.down_proj", down.contiguous())
    print(f"layer {li} fused")

for k in passthrough:
    put(k, get(k))
flush(force=True)

total = sum(os.path.getsize(os.path.join(DST, f)) for f in os.listdir(DST)
            if f.endswith(".safetensors"))
json.dump({"metadata": {"total_size": total}, "weight_map": out_idx},
          open(os.path.join(DST, "model.safetensors.index.json"), "w"), indent=1)

for f in os.listdir(SRC):
    if not f.endswith((".safetensors", ".py", ".log", ".err")) and f != "model.safetensors.index.json" and os.path.isfile(os.path.join(SRC, f)):
        shutil.copy2(os.path.join(SRC, f), os.path.join(DST, f))
print("REPACK DONE:", total, "bytes")
