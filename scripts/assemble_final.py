"""Direct assembly of the final ternarized checkpoint, bypassing
transformers' save_pretrained (which OOM'd on this model's fused 3D expert
tensors -- same class of bug as the load-time converter, see repack_fused.py).

Source of truth:
  - E:\\bitforge\\train\\ckpt-qwen80b\\layer_N.pt  (48 files, verified complete)
    -- state_dict of the fully quantized Qwen3NextDecoderLayer for layer N.
  - F:\\bitforge-models\\qwen3-next-80b-fused          (never modified)
    -- source for the 7 non-layer tensors (embed_tokens, lm_head, norm, mtp.*)
       which quant_moe.py never touched.

Streams tensors straight to new safetensors shards, matching repack_fused.py's
low-peak-memory pattern.
"""
import json
import os

import torch
from safetensors import safe_open
from safetensors.torch import save_file

CKPT_DIR = r"E:\bitforge\train\ckpt-qwen80b"
SRC = r"F:\bitforge-models\qwen3-next-80b-fused"
DST = r"E:\bitforge\models\qwen3-next-80b-ternary"
N_LAYERS = 48
SHARD_BYTES = 4 * 1024**3

os.makedirs(DST, exist_ok=True)

src_idx = json.load(open(os.path.join(SRC, "model.safetensors.index.json")))
src_wmap = src_idx["weight_map"]
non_layer_keys = [k for k in src_wmap if ".layers." not in k]

src_handles = {}
def get_src(key):
    shard = src_wmap[key]
    if shard not in src_handles:
        src_handles[shard] = safe_open(os.path.join(SRC, shard), framework="pt")
    return src_handles[shard].get_tensor(key)

out_shard, out_bytes, out_idx, shard_no = {}, 0, {}, 0
def flush(force=False):
    global out_shard, out_bytes, shard_no
    if not out_shard or (out_bytes < SHARD_BYTES and not force):
        return
    name = f"model-ternary-{shard_no:05d}.safetensors"
    save_file(out_shard, os.path.join(DST, name))
    for k in out_shard:
        out_idx[k] = name
    print(f"[shard {shard_no}] {len(out_shard)} tensors, {out_bytes/1e9:.1f}GB", flush=True)
    out_shard, out_bytes = {}, 0
    shard_no += 1

def put(key, tensor):
    global out_bytes
    out_shard[key] = tensor.contiguous()
    out_bytes += tensor.numel() * tensor.element_size()
    flush()

for li in range(N_LAYERS):
    sd = torch.load(os.path.join(CKPT_DIR, f"layer_{li}.pt"), map_location="cpu")
    for name, tensor in sd.items():
        put(f"model.layers.{li}.{name}", tensor)
    del sd
    print(f"layer {li} assembled", flush=True)

for k in non_layer_keys:
    put(k, get_src(k))
flush(force=True)

total = sum(os.path.getsize(os.path.join(DST, f)) for f in os.listdir(DST)
            if f.endswith(".safetensors"))
json.dump({"metadata": {"total_size": total}, "weight_map": out_idx},
          open(os.path.join(DST, "model.safetensors.index.json"), "w"), indent=1)

for f in os.listdir(SRC):
    fp = os.path.join(SRC, f)
    if os.path.isfile(fp) and not f.endswith(".safetensors") and f != "model.safetensors.index.json":
        import shutil
        shutil.copy2(fp, os.path.join(DST, f))

print("ASSEMBLE DONE:", total, "bytes")
