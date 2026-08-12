"""MoE expert-wise ternarization for Qwen3-Next-80B-A3B (first-of-its-kind attempt).

Strategy (see E:\\bitforge\\docs\\model-codec-design.md §8.5):
  - Ternarize ONLY the MoE expert linears (mlp.experts.N.{gate,up,down}_proj)
    plus the shared expert — together >90% of all parameters.
  - Trunk (DeltaNet linear attention, full attention, routers, norms, embeddings)
    stays bf16: small, riskiest to quantize, not worth it.
  - Experts are processed in chunks of CHUNK experts per forward pass so the
    per-chunk Hessians (~2.2GB) fit the 8GB GPU beside the 3.2GB layer.
  - Per-expert routed-token counts are logged: calibration coverage of rarely
    routed experts is the open research question of MoE ternarization.
  - Per-layer checkpoints allow resume (PT2_LAYER_CKPT_DIR).

Usage:
  set PT2_DATA_ROOT=E:\\bitforge\\pt2-llm\\data
  set PT2_LAYER_CKPT_DIR=E:\\bitforge\\train\\ckpt-qwen80b
  python quant_moe.py F:/bitforge-models/qwen3-next-80b-bf16 wikitext2 atq ^
      --nsamples 128 --calib_seqlen 2048 [--maxlayer 2]
"""
import argparse
import logging
import os
import sys
import time

import torch
import torch.nn as nn
from tqdm import tqdm

from pt2_llm.quantizer import TernaryQuantizer
from pt2_llm.gptq import GPTQ
from pt2_llm.data import get_loaders
from quantize import setup_logger

CHUNK = 64  # experts quantized per forward pass


@torch.no_grad()
def quant_moe_sequential(model, dataloader, dev, args):
    use_cache = model.config.use_cache
    model.config.use_cache = False
    layers = model.model.layers

    model.model.embed_tokens = model.model.embed_tokens.to(dev)
    if hasattr(model.model, "rotary_emb"):
        model.model.rotary_emb = model.model.rotary_emb.to(dev)
    layers[0] = layers[0].to(dev)

    dtype = next(iter(model.parameters())).dtype
    # hidden=2048 keeps these buffers small (~128MB each); CPU-hosted anyway
    inps = torch.zeros((args.nsamples, args.calib_seqlen, model.config.hidden_size),
                       dtype=dtype, device="cpu")
    cache = {"i": 0, "kwargs": None}

    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module

        def forward(self, inp, **kwargs):
            inps[cache["i"]] = inp.cpu()
            cache["i"] += 1
            kwargs.pop("past_key_value", None)
            kwargs.pop("past_key_values", None)
            cache["kwargs"] = kwargs
            raise ValueError

    layers[0] = Catcher(layers[0])
    for batch in dataloader:
        try:
            model(batch[0].to(dev))
        except ValueError:
            pass
    layers[0] = layers[0].module

    layers[0] = layers[0].cpu()
    model.model.embed_tokens = model.model.embed_tokens.cpu()
    if hasattr(model.model, "rotary_emb"):
        model.model.rotary_emb = model.model.rotary_emb.cpu()
    torch.cuda.empty_cache()

    outs = torch.zeros_like(inps)
    lkw = cache["kwargs"]

    ckpt_dir = os.environ.get("PT2_LAYER_CKPT_DIR", "")
    if ckpt_dir:
        os.makedirs(ckpt_dir, exist_ok=True)

    logging.info(f"Ternarizing experts in {len(layers)} layers ...")

    for i in tqdm(range(len(layers)), desc="Layers", unit="layer"):
        if i >= args.maxlayer and os.environ.get("PT2_STOP_AFTER_MAXLAYER"):
            logging.info(f"[dev] stopping after layer {args.maxlayer - 1}")
            break

        layer = layers[i].to(dev)
        t0 = time.time()

        ckpt_path = os.path.join(ckpt_dir, f"layer_{i}.pt") if ckpt_dir else ""
        already = ckpt_path and os.path.exists(ckpt_path)
        skip_quant = already or (i < args.minlayer) or (i >= args.maxlayer)

        if already:
            layer.load_state_dict(torch.load(ckpt_path, map_location=dev))
            logging.info(f"[resume] layer {i} from checkpoint")

        moe = getattr(layer, "mlp", None)
        experts_mod = getattr(moe, "experts", None) if moe is not None else None
        fused = experts_mod is not None and hasattr(experts_mod, "gate_up_proj")

        if skip_quant or not fused:
            for j in range(args.nsamples):
                outs[j] = layer(inps[j].unsqueeze(0).to(dev), **lkw)[0].cpu()
            layers[i] = layer.cpu()
            del layer
            torch.cuda.empty_cache()
            inps, outs = outs, inps
            continue

        # --- 1. capture the MoE block's input tokens (raw, unscaled) ---------
        captured = []

        def pre_hook(_, hs):
            captured.append(hs[0].reshape(-1, hs[0].shape[-1]).detach().cpu())

        h = moe.register_forward_pre_hook(pre_hook)
        for j in range(args.nsamples):
            layer(inps[j].unsqueeze(0).to(dev), **lkw)
        h.remove()
        X = torch.cat(captured).to(dev)          # [tokens, hidden] bf16 ~1.1GB
        del captured

        # --- 2. replicate router top-k selection -----------------------------
        n_exp = experts_mod.gate_up_proj.shape[0]
        inter = experts_mod.down_proj.shape[2]
        sel = torch.empty((X.shape[0], moe.gate.top_k), dtype=torch.long, device=dev)
        for c0 in range(0, X.shape[0], 32768):
            logits = torch.nn.functional.linear(X[c0:c0 + 32768].float(),
                                                moe.gate.weight.float())
            sel[c0:c0 + 32768] = torch.topk(logits, moe.gate.top_k, dim=-1).indices
        # invert: expert -> token indices
        flat_tok = torch.arange(X.shape[0], device=dev).repeat_interleave(moe.gate.top_k)
        flat_exp = sel.reshape(-1)
        order = torch.argsort(flat_exp)
        flat_tok, flat_exp = flat_tok[order], flat_exp[order]
        bounds = torch.searchsorted(flat_exp, torch.arange(n_exp + 1, device=dev))

        # --- 3. per-expert GPTQ on the fused tensor slices -------------------
        def quantize_slice(weight_3d, e, tokens, in_dim, out_dim):
            """Returns True if quantized, False if left bf16 (degenerate H)."""
            stub = nn.Linear(in_dim, out_dim, bias=False, device=dev,
                             dtype=torch.float16)
            stub.weight.data = weight_3d.data[e].to(torch.float16)
            q = TernaryQuantizer(stub.weight, method=args.low_quant_method,
                                 groupsize=args.blocksize)
            g = GPTQ(stub, q, salient_metric=args.salient_metric,
                     disable_gptq=args.disable_gptq,
                     method=args.low_quant_method, gptaq=False, reorder=False)
            dummy = torch.empty(0)
            # NOTE: feed activations as fp32 — casting to fp16 overflows on
            # outlier features (|x| > 65504) and poisons H with inf/NaN
            for c0 in range(0, tokens.shape[0], 16384):
                g.add_batch(tokens[c0:c0 + 16384].float(), dummy)
            # starved experts give rank-deficient Hessians; escalate damping,
            # give up (leave bf16) only if even heavy damping fails
            H_backup = g.H.clone()
            ok = False
            for damp in (args.percdamp, 0.1, 1.0):
                try:
                    g.fasterquant(percdamp=damp, blocksize=args.blocksize,
                                  num_p=args.num_p, disable_mask=True)
                    ok = True
                    break
                except torch._C._LinAlgError:
                    g.H = H_backup.clone()
            del H_backup
            g.free()
            if ok:
                weight_3d.data[e].copy_(stub.weight.data.to(weight_3d.dtype))
            del stub, g
            return ok

        coverage = []
        fallback = 0
        for e in range(n_exp):
            tok_e = flat_tok[bounds[e]:bounds[e + 1]]
            coverage.append(int(tok_e.numel()))
            if tok_e.numel() < 32:
                continue                      # unroutable/starved: stays bf16
            Xe = X[tok_e]
            if not quantize_slice(experts_mod.gate_up_proj, e, Xe,
                                  X.shape[1], 2 * inter):
                fallback += 1
                del Xe
                continue
            # down-proj inputs from the QUANTIZED gate_up (error absorption);
            # fp32 to avoid fp16 overflow on activation outliers
            gu = torch.nn.functional.linear(
                Xe.float(), experts_mod.gate_up_proj.data[e].float())
            gate, up = gu.chunk(2, dim=-1)
            He = torch.nn.functional.silu(gate) * up
            if not quantize_slice(experts_mod.down_proj, e, He, inter, X.shape[1]):
                fallback += 1
            del Xe, gu, gate, up, He
            if e % 128 == 0:
                torch.cuda.empty_cache()

        # --- 4. shared expert (dense: sees every token) ----------------------
        shared = getattr(moe, "shared_expert", None)
        if shared is not None and hasattr(shared, "gate_proj"):
            for lin in (shared.gate_proj, shared.up_proj):
                qq = TernaryQuantizer(lin.weight, method=args.low_quant_method,
                                      groupsize=args.blocksize)
                g = GPTQ(lin, qq, salient_metric=args.salient_metric,
                         disable_gptq=args.disable_gptq,
                         method=args.low_quant_method, gptaq=False, reorder=False)
                dummy = torch.empty(0)
                for c0 in range(0, X.shape[0], 16384):
                    g.add_batch(X[c0:c0 + 16384].float(), dummy)
                try:
                    g.fasterquant(percdamp=args.percdamp, blocksize=args.blocksize,
                                  num_p=args.num_p, disable_mask=True)
                except torch._C._LinAlgError:
                    logging.warning(f"layer {i}: shared expert proj left bf16")
                g.free()
                del g
            qq = TernaryQuantizer(shared.down_proj.weight,
                                  method=args.low_quant_method,
                                  groupsize=args.blocksize)
            g = GPTQ(shared.down_proj, qq, salient_metric=args.salient_metric,
                     disable_gptq=args.disable_gptq,
                     method=args.low_quant_method, gptaq=False, reorder=False)
            dummy = torch.empty(0)
            wdt = shared.gate_proj.weight.dtype
            for c0 in range(0, X.shape[0], 16384):
                xc = X[c0:c0 + 16384].to(wdt)
                hc = torch.nn.functional.silu(shared.gate_proj(xc)) * shared.up_proj(xc)
                g.add_batch(hc, dummy)
            try:
                g.fasterquant(percdamp=args.percdamp, blocksize=args.blocksize,
                              num_p=args.num_p, disable_mask=True)
            except torch._C._LinAlgError:
                logging.warning(f"layer {i}: shared down_proj left bf16")
            g.free()
            del g

        del X, sel, flat_tok, flat_exp
        torch.cuda.empty_cache()

        # --- 5. final propagation through the quantized layer ----------------
        for j in range(args.nsamples):
            outs[j] = layer(inps[j].unsqueeze(0).to(dev), **lkw)[0].cpu()

        starved = sum(1 for v in coverage if v < 32)
        logging.info(
            f"layer {i}: {n_exp} experts, {starved} starved/unrouted + "
            f"{fallback} degenerate-H (left bf16), token coverage min/median/max "
            f"{min(coverage)}/{sorted(coverage)[n_exp//2]}/{max(coverage)}, "
            f"{time.time()-t0:.0f}s")

        if ckpt_path and not already:
            torch.save(layer.state_dict(), ckpt_path)

        layers[i] = layer.cpu()
        del layer
        torch.cuda.empty_cache()
        inps, outs = outs, inps

    model.config.use_cache = use_cache


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("dataset", choices=["wikitext2", "ptb", "c4"])
    parser.add_argument("low_quant_method",
                        choices=["atq", "atq-itf", "atq-aga", "ternary-init"])
    parser.add_argument("--nsamples", type=int, default=128)
    parser.add_argument("--calib_seqlen", type=int, default=2048)
    parser.add_argument("--percdamp", type=float, default=0.01)
    parser.add_argument("--blocksize", type=int, default=128)
    parser.add_argument("--num_p", type=int, default=1)
    parser.add_argument("--salient_metric", default="hessian",
                        choices=["magnitude", "hessian"])
    parser.add_argument("--disable_gptq", action="store_true")
    parser.add_argument("--minlayer", type=int, default=-1)
    parser.add_argument("--maxlayer", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--save_dir", default="")
    args = parser.parse_args()

    os.makedirs("log", exist_ok=True)
    setup_logger(f"log/moe_{os.path.basename(args.model)}_{args.low_quant_method}.log")

    from transformers import AutoModelForCausalLM
    logging.info("loading model (163GB, several minutes)...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype="auto", low_cpu_mem_usage=True)
    model.eval()
    model.seqlen = args.calib_seqlen

    dataloader, _ = get_loaders(args.dataset, nsamples=args.nsamples,
                                seed=args.seed, model=args.model,
                                seqlen=args.calib_seqlen)
    tick = time.time()
    quant_moe_sequential(model, dataloader, args.device, args)
    logging.info(f"total quantization time: {time.time()-tick:.0f}s")

    if args.save_dir:
        logging.info(f"saving ternarized model to {args.save_dir}")
        model.save_pretrained(args.save_dir)
        from transformers import AutoTokenizer
        AutoTokenizer.from_pretrained(args.model).save_pretrained(args.save_dir)


if __name__ == "__main__":
    main()
