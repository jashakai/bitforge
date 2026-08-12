"""Fast coherence check via layer-streaming forward passes.

Generation with device_map='auto' offload is unusably slow on this box (weights
shuttle over PCIe per token). Instead: stream layers GPU->CPU once per token,
the same pattern eval_ppl_qwen3next.py uses, and greedily decode a short
continuation. ~1-2 min per token but fully GPU-resident per layer.

Usage: python quick_coherence.py <model_dir> [n_tokens]
"""
import sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = sys.argv[1]
NTOK = int(sys.argv[2]) if len(sys.argv) > 2 else 12
dev = "cuda:0"

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(
    MODEL, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)
model.eval()
model.config.use_cache = False
layers = model.model.layers


@torch.no_grad()
def forward_stream(ids):
    """Full forward pass, streaming one layer at a time to the GPU."""
    model.model.embed_tokens = model.model.embed_tokens.to(dev)
    if hasattr(model.model, "rotary_emb"):
        model.model.rotary_emb = model.model.rotary_emb.to(dev)
    layers[0] = layers[0].to(dev)

    cache = {"h": None, "kwargs": None}

    class Catcher(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, inp, **kw):
            cache["h"] = inp
            kw.pop("past_key_value", None)
            kw.pop("past_key_values", None)
            cache["kwargs"] = kw
            raise ValueError

    layers[0] = Catcher(layers[0])
    try:
        model(ids.to(dev))
    except ValueError:
        pass
    layers[0] = layers[0].m
    layers[0] = layers[0].cpu()
    model.model.embed_tokens = model.model.embed_tokens.cpu()
    if hasattr(model.model, "rotary_emb"):
        model.model.rotary_emb = model.model.rotary_emb.cpu()
    torch.cuda.empty_cache()

    h, kwargs = cache["h"], cache["kwargs"]
    for li in range(len(layers)):
        layer = layers[li].to(dev)
        out = layer(h, **kwargs)
        # transformers 5.x decoder layers return a bare tensor; older ones a
        # tuple. Indexing [0] blindly would strip the batch dim.
        h = out[0] if isinstance(out, tuple) else out
        layers[li] = layer.cpu()
        del layer
        torch.cuda.empty_cache()

    model.model.norm = model.model.norm.to(dev)
    model.lm_head = model.lm_head.to(dev)
    logits = model.lm_head(model.model.norm(h))
    model.model.norm = model.model.norm.cpu()
    model.lm_head = model.lm_head.cpu()
    torch.cuda.empty_cache()
    return logits


PROMPTS = [
    "Question: What are the three primary colors?\nAnswer:",
    "The capital of France is",
    "def reverse_string(s):",
]

for p in PROMPTS:
    ids = tok(p, return_tensors="pt").input_ids
    print(f"\nPROMPT: {p!r}", flush=True)
    logits = forward_stream(ids)
    top = torch.topk(logits[0, -1].float(), 5)
    cands = [(tok.decode([i]), round(v.item(), 2))
             for v, i in zip(top.values, top.indices)]
    print(f"TOP5 NEXT: {cands}", flush=True)

    for step in range(NTOK):
        logits = forward_stream(ids)
        nxt = int(torch.argmax(logits[0, -1]))
        ids = torch.cat([ids, torch.tensor([[nxt]])], dim=1)
        print(f"  [{step+1}/{NTOK}] {tok.decode(ids[0][-1:])!r}", flush=True)
    print(f"CONTINUATION: {tok.decode(ids[0], skip_special_tokens=True)!r}",
          flush=True)
