"""Wikitext2 perplexity for Qwen3-Next-80B-A3B (bf16 original or ternary),
streaming one decoder layer to GPU at a time -- the same pattern validated in
quant_moe.py, generalized for eval instead of quantization.

Usage: python eval_ppl_qwen3next.py <model_dir> <out_file.txt>
"""
import sys
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM
from pt2_llm.data import get_loaders

MODEL = sys.argv[1]
OUT = sys.argv[2]
SEQLEN = 2048
dev = "cuda:0"

print(f"loading {MODEL} ...", flush=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)
model.eval()
model.config.use_cache = False

_, testenc = get_loaders("wikitext2", seed=0, seqlen=SEQLEN, model=MODEL)
testenc = testenc.input_ids
nsamples = testenc.numel() // SEQLEN
print(f"{nsamples} eval samples of {SEQLEN} tokens", flush=True)

layers = model.model.layers
model.model.embed_tokens = model.model.embed_tokens.to(dev)
if hasattr(model.model, "rotary_emb"):
    model.model.rotary_emb = model.model.rotary_emb.to(dev)
layers[0] = layers[0].to(dev)

inps = torch.zeros((nsamples, SEQLEN, model.config.hidden_size),
                   dtype=torch.bfloat16, device="cpu")
cache = {"i": 0, "kwargs": None}

class Catcher(torch.nn.Module):
    def __init__(self, m): super().__init__(); self.m = m
    def forward(self, inp, **kw):
        inps[cache["i"]] = inp.cpu(); cache["i"] += 1
        kw.pop("past_key_value", None); kw.pop("past_key_values", None)
        cache["kwargs"] = kw
        raise ValueError

layers[0] = Catcher(layers[0])
with torch.no_grad():
    for i in range(nsamples):
        batch = testenc[:, i * SEQLEN:(i + 1) * SEQLEN].to(dev)
        try:
            model(batch)
        except ValueError:
            pass
layers[0] = layers[0].m
layers[0] = layers[0].cpu()
model.model.embed_tokens = model.model.embed_tokens.cpu()
if hasattr(model.model, "rotary_emb"):
    model.model.rotary_emb = model.model.rotary_emb.cpu()
torch.cuda.empty_cache()

lkw = cache["kwargs"]
outs = torch.zeros_like(inps)
with torch.no_grad():
    for li in range(len(layers)):
        layer = layers[li].to(dev)
        for j in range(nsamples):
            outs[j] = layer(inps[j].unsqueeze(0).to(dev), **lkw)[0].cpu()
        layers[li] = layer.cpu()
        del layer
        torch.cuda.empty_cache()
        inps, outs = outs, inps
        if li % 8 == 0:
            print(f"layer {li} propagated", flush=True)

model.model.norm = model.model.norm.to(dev)
model.lm_head = model.lm_head.to(dev)
testenc = testenc.to(dev)
nlls = []
with torch.no_grad():
    for i in range(nsamples):
        hs = model.model.norm(inps[i].unsqueeze(0).to(dev))
        logits = model.lm_head(hs)
        shift_logits = logits[:, :-1, :].contiguous().float()
        shift_labels = testenc[:, i * SEQLEN:(i + 1) * SEQLEN][:, 1:]
        loss = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)),
                               shift_labels.view(-1))
        nlls.append(loss.float() * SEQLEN)
        print(f"sample {i+1}/{nsamples} nll {loss.item():.4f}", flush=True)

ppl = torch.exp(torch.stack(nlls).sum() / (nsamples * SEQLEN))
print(f"\n{MODEL} wikitext2 perplexity: {ppl.item():.4f}")
open(OUT, "w").write(str(ppl.item()))
