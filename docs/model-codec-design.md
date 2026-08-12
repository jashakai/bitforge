# The Model Codec: Democratizing Local LLMs via Ternary Conversion

*Design document — Jon's bitforge project, August 2026. All benchmark numbers in this
document were measured on the reference machine described below; nothing is projected
unless explicitly labeled as a projection.*

## 1. The problem

Local LLMs remain out of reach of most people. The bottleneck is not compute — it is
**memory bandwidth and the price of dedicated matrix hardware**. Frontier-quality open
models (GPT-OSS-120B, DeepSeek-R1, Llama 4) exist and are free to download, but running
them at usable speed is assumed to require GPUs whose prices have distorted the entire
hardware market.

The thesis of this project: that assumption is wrong, and the path around it is a
**format conversion**, not a hardware purchase.

## 2. The codec framing

The user's original analogy — "like converting a PNG into a PDF" — is almost right.
The correct analogy is a **video codec**:

- A lossless free converter cannot exist. Weight precision is information: crushing
  trained weights to ternary {-1, 0, +1} destroys some of it, and information theory
  does not offer refunds. (See §7 for why the "weights as math formulas" idea fails.)
- But a codec model works: pay a **one-time expensive encode** (ternary conversion
  with continued-training "healing"), then everyone **plays the result on cheap
  hardware forever**. H.264 encoding is expensive; playback is free. Nobody encodes
  a movie twice.

The system therefore has three layers:

| Layer | Cost | Who runs it |
|---|---|---|
| **Conversion** (encode) | High, one-time per model | Community/cloud/distributed |
| **Runtime** (playback) | Near zero | Everyone, on CPUs they already own |
| **Distribution** | Bandwidth only | HuggingFace-style hub of converted models |

## 3. Why ternary is the right codec target (measured)

When weights are restricted to {-1, 0, +1} (1.58 bits), matrix multiplication
degenerates into add/subtract/skip against 8-bit activations. No multiply circuits,
no matrix engines, no GPU required. Two consequences, both verified below:

1. Model size shrinks ~10x vs FP16 (~2.5x vs 4-bit), directly multiplying tokens/sec
   on bandwidth-bound hardware.
2. The remaining compute is the kind ordinary CPUs are already good at.

## 4. Reference machine and measured results

**Hardware**: 2× Intel Xeon E5-2697 v4 (Broadwell, 2016; 36C/72T total, AVX2, no
AVX-512, no AMX), 256GB DDR4-1866, NVIDIA Quadro RTX 4000 8GB. A decade-old
workstation, purchasable used for well under $1,500 — deliberately representative of
"hardware the masses can actually get."

**Software**: llama.cpp b10331 (Windows native), microsoft/BitNet (bitnet.cpp) built
in a Ubuntu 24.04 Docker container. All results in `E:\bitforge\bench\results.jsonl`.

| # | Model | Format | Params | Size | Best gen speed | Runtime |
|---|---|---|---|---|---|---|
| 1 | Llama-3.2-3B | Q4_K_M (4-bit) | 3.21B | 1.87 GiB | 11.65 tok/s (18T) | llama.cpp, CPU only |
| 2 | BitNet-b1.58-2B-4T | i2_s ternary | 2.41B | 1.10 GiB | **24.9 tok/s** (18T) | bitnet.cpp, CPU only |
| 3 | BitNet-3B | TQ2_0 ternary | 3.32B | 1.79 GiB | **17.2 tok/s** (18T) | llama.cpp, CPU only |
| 4 | Falcon3-10B-Instruct | i2_s ternary | 10.31B | 3.71 GiB | **10.7 tok/s** (18T) | bitnet.cpp, CPU only |
| 5 | GPT-OSS-120B | MXFP4 MoE | 116.8B | 59.0 GiB | **9.89 tok/s** (24T) | llama.cpp hybrid: experts in RAM, attention on 8GB GPU |

### What these rows prove

- **Rows 1 vs 3** (same runtime, same ~3.2B scale): ternary is **1.47x faster** than
  4-bit at equal parameter count — and that's with TQ2_0's unoptimized general kernels.
- **Rows 1 vs 2**: with bitnet.cpp's optimized kernels, ternary is **2.1x faster** raw
  (~1.6x param-normalized) — on a CPU with no AVX-512, i.e. below BitNet's headline
  hardware assumptions.
- **Rows 1 vs 4**: the money row. A **10B ternary model runs at the same speed as a
  3B 4-bit model** — roughly 3x the model capacity at equal tokens/sec, CPU only.
- **Row 5**: a 117B-parameter frontier-class MoE generates at ~10 tok/s (reading
  speed) on this machine today, verifying the community's 7–12 tok/s claim
  (measured: 7.36 at 18T, 9.89 at 24T). The GPU contributes only attention;
  99% of the weights live in ordinary DDR4.

### Tuning findings worth recording

- Dense CPU generation is fastest at **18 threads** (one socket). 36 threads *hurts*
  (11.65→9.48) due to cross-socket NUMA traffic.
- MoE hybrid generation is fastest at **24 threads** (7.36→9.89): the expert FFN work
  parallelizes across sockets better than dense layers.
- Inside Docker/WSL2, oversubscribing to 36 threads collapsed ternary generation
  (24.9→2.8 tok/s): scheduler+NUMA pathology. Pin threads conservatively.

## 5. The projection this data supports

GPT-OSS-120B's per-token traffic is dominated by its ~5.1B active parameters. At MXFP4
(~4.25 bits/param) that is ~2.7GB/token; at ternary (~1.6 bits effective incl.
overhead) it would be ~1.1GB/token — **~2.4x less bandwidth per token**. Applied to
the measured 9.89 tok/s, a ternary GPT-OSS-120B on this same machine projects to
**~20–24 tok/s** — comfortably past reading speed, into genuinely interactive
territory, still with no meaningful GPU. *(Projection, not yet measured — no ternary
120B MoE exists; see §6.)*

## 6. The conversion layer — what exists and what's missing

**Exists (published, reproducible):**
- **PT-BitNet**: post-training ternary conversion demonstrated to 70B (dense).
- **Progressive 1-bit optimization** (arXiv 2508.06974): continued-training that
  smoothly anneals full-precision weights to ternary; avoids from-scratch cost.
- **BitNet Distillation** (arXiv 2510.13998): task-targeted 1.58-bit fine-tuning.
- **Working artifacts**: Llama3-8B-1.58 (healed over 100B tokens), Falcon3 1.58-bit
  family (1B–10B) — row 4 above is one of them, and it works.
- **Runtimes**: bitnet.cpp (i2_s, optimized), mainline llama.cpp (TQ1_0/TQ2_0,
  portable). Both verified on the reference machine.

**Missing (the research gap this document proposes to attack):**
1. **No ternary conversion of any MoE model has been published.** All public
   conversions are dense, ≤70B.
2. **No conversion at 120B scale.**

### The distributed MoE conversion proposal

GPT-OSS-120B's structure is unusually favorable to fixing both gaps at once:
90+% of its 117B parameters sit in MoE expert FFNs — thousands of small, independently
addressable blocks. Proposed pipeline:

1. **Central phase** (one machine, modest): heal the shared trunk — embeddings,
   attention, router — which is only a few billion parameters, using progressive
   ternary annealing with the original model as distillation teacher.
2. **Distributed phase** (embarrassingly parallel): each expert FFN is ternarized
   independently by per-expert distillation — match the original expert's
   input→output mapping on calibration activations captured once and shipped with
   the work unit. Each work unit is a few hundred MB and hours of consumer-GPU work:
   **SETI@home for model conversion.**
3. **Verification**: redundant assignment (each expert converted by ≥2 volunteers,
   accept on agreement) — the same trick volunteer-computing projects have used for
   decades — plus a central held-out perplexity gate before hub publication.
4. **Reassembly + short global heal**: stitch converted experts back, brief central
   fine-tune to let the router recalibrate against its now-ternary experts.

**Open problems, stated honestly**: router calibration drift after expert
quantization; activation-statistics coverage for rarely-routed experts; whether
per-expert local objectives compose into acceptable global perplexity (nobody knows —
this is the experiment worth running); incentive/trust design for volunteers.

### Cost math (honest)

The Llama3-8B healing run used ~100B tokens. Scaling naively by active-parameter
count, a 120B-MoE global heal is ~10x that in FLOPs if done centrally — a few
thousand H100-hours, i.e. $50–150K cloud, or one hyperscaler-minute, or **weeks of a
few hundred volunteer GPUs**. The per-expert distributed phase reduces the *central*
requirement to the trunk heal (~8B-scale problem ≈ the already-demonstrated case).
This is not free. It is *amortizable* — paid once per model, ever, by anyone.

## 7. Evaluation of the companion proposal (Gemini's three phases)

- **Phase 3, ternary silicon-reset: adopted.** It is this document's core. One
  correction: activations remain 8-bit, so execution is add/subtract/skip on real
  numbers — not boolean logic — and CPUs need no new silicon at all (measured, §4).
- **Phase 2, hyper-sparse million-expert routing: real but different category.**
  This is DeepMind's PEER ("Mixture of a Million Experts") / product-key memory —
  a from-scratch *training* architecture, not a conversion target. Belongs on the
  5-year horizon: models trained natively as hash-routed micro-expert pools would be
  the ideal codec input. Note sparsity cuts per-token compute/bandwidth, not file size.
- **Phase 1, weights-as-formulas (70GB→2GB lossless): rejected on information
  theory.** Trained weights are near-maximum-entropy; if 35:1 lossless compression
  existed, the model only ever contained 2GB of knowledge. On-the-fly weight
  regeneration also trades a bandwidth problem for a larger compute problem. The
  salvageable kernel: low-rank/codebook/spectral structure is real at **2–4x** and is
  complementary to ternary (GGUF k-quants already exploit a version of it).

## 8. Who benefits (the case study is this machine)

A used dual-socket workstation + 256GB DDR4 costs less than one mid-range gaming GPU.
Measured today on such a machine: a 10B ternary model at conversational speed with no
GPU at all; a 117B frontier MoE at reading speed with a $400 workstation GPU. If the
conversion layer of §6 gets built, the same machine — and anything newer, including
phones and laptops with far better memory than DDR4-1866 — plays every converted
model at 2–2.5x those speeds. That is the bridge across the hardware-price wall:
**stop asking everyone to buy encoding hardware when all they need is a player.**

## 8.5 The dense-model lesson (learned the hard way, 2026-08-10)

Two conversion attempts were started and deliberately cancelled, and the reasons
are core findings, not failures to hide:

- **0.5B QAT healing** (cancelled mid-run): full-model quantization-aware training
  is bounded by training throughput — ~400 tok/s on an 8GB RTX 4000 — and does not
  scale past toy models on consumer hardware. Post-training (GPTQ-family) methods
  are ~1000x cheaper per parameter and are the only consumer-viable encode path.
  The measured baselines stand: fp16 ppl 16.93 vs naive-ternary ppl 151,625 — the
  proof that conversion requires intelligence, not rounding.
- **Dense 70B PTQ** (cancelled before full run): the pipeline worked — PT2-LLM
  adapted to 8GB VRAM via six memory patches, validated end-to-end at 0.5B
  (ppl 1399 vs 1551 pre-patch, S-from-Hessian substitution exact). What killed it
  was arithmetic, not engineering: a dense model reads every parameter for every
  token. 70B ternary ≈ 22GB/token ÷ ~40GB/s effective DDR4 = **~2 tok/s**. No
  conversion method fixes that; it is what dense means on bandwidth-bound hardware.

**The sharpened thesis: speed on commodity hardware = sparsity × ternary.**
MoE sparsity divides the per-token read; ternary divides it again by ~2.5x vs
4-bit. Only their product reaches interactive speeds for big models:

| Model | Per-token read (ternary) | Projected on reference box |
|---|---|---|
| 70B dense | ~22 GB | ~2 tok/s (cancelled) |
| GPT-OSS-120B (5.1B active) | ~1.1 GB | ~20-24 tok/s |
| Qwen3-Next-80B-A3B (3B active) | ~0.7 GB | **~30-40 tok/s** |

Current target: **Qwen3-Next-80B-A3B** (80B total / 3B active, hybrid
DeltaNet+attention, llama.cpp-supported). Step 1: benchmark stock Q4_K_M
(expected ~15-20 tok/s — already the best capability-per-second on the box).
Step 2: first-ever MoE ternarization attempt via the adapted PT2-LLM pipeline
(per-expert GPTQ sub-problems are tiny; open research: router calibration,
expert coverage, hybrid-attention layer handling).

## 8.6 RESULT: first measured MoE ternarization (2026-08-12)

**Qwen3-Next-80B-A3B, all 48 layers, 24,576 expert projections ternarized.**
To our knowledge this is the first MoE model ever ternarized and measured; all
prior published ternary conversions (PT-BitNet 70B, PT2-LLM, Falcon3-1.58,
Llama3-8B-1.58) are dense models.

| Metric | Value |
|---|---|
| bf16 baseline wikitext2 ppl | **5.7523** |
| ternary wikitext2 ppl | **8.6902** |
| relative degradation | **+51.1%** |
| naive-rounding reference (0.5B, Aug 10) | 16.93 -> 151,625 (~8,960x) |
| PT2-LLM published dense LLaMA-2-7B ternary | 11.56 |
| conversion wall-clock | 122,333 s (~34 h) on one RTX 4000 8GB |
| output size | 159.4 GB (fake-quantized bf16 container) |

**Coherence confirmed** (greedy decode, layer-streamed):
`"Question: What are the three primary colors?\nAnswer: The three primary
colors are red, blue"` — correct facts, clean grammar. Top-5 next-token logits
were well separated (21.25 / 17.38 / 16.50 / 15.69 / 15.25) with three of five
candidates semantically correct — not the flat distribution of a damaged model.

### Method actually used (differs from the plan)
- **Experts only.** All `mlp.experts.{gate_up,down}_proj` slices + shared expert
  ternarized via ATQ+GPTQ. Trunk (DeltaNet linear attention, full attention,
  **router**, norms, embeddings, lm_head) left bf16.
- **No distillation teacher, no SSR** (skipped for engineering simplicity —
  likely leaves quality on the table vs PT2-LLM's best published configuration).
- **Starved-expert fallback.** Experts routed <32 calibration tokens stay bf16.
  Per-layer starved counts: 20–70 in early/middle layers, rising to **114–131 in
  layers 46–47** — later layers concentrate routing on fewer experts. This
  depth-dependent expert utilization is itself a novel measurement.
- Calibration: 128 x 2048 tokens, wikitext2 only (generic text for a
  code/math/agentic model — a known weakness of this run).

### Engineering findings worth publishing
1. **Upstream bug in PT2-LLM's quantizer** (`solve_closed_form_alpha_mu`): a
   commented-out epsilon lets `denom` hit exactly 0 for all-zero ternary rows,
   producing NaN that silently poisons the whole weight matrix. Harmless on
   large dense matrices, fatal on small expert matrices — it failed **484 of 512
   experts** before the fix, 0 after. Fixed by clamping denom and applying the
   AGA fallback per-row instead of per-matrix.
2. **transformers' fused-expert conversion OOMs at load** on a 256GB box
   (double-materialization + Windows commit limit). Solved by a one-time
   streaming repack of the checkpoint into the fused layout (~8GB peak).
3. **`save_pretrained` OOMs on fused 3D expert tensors** — same class of bug.
   Solved by assembling final shards directly from per-layer checkpoints.
4. fp16 activation casts overflow on outlier features; fp32 throughout.

### Honest limitations
- 159GB output is a *fake-quantized* bf16 container (ternary values stored in
  16-bit). Real 1.58-bit packing + a GGUF export are **not yet done**, so the
  projected ~30-40 tok/s speed gain is **unverified**.
- The 51% perplexity gap is not attributed yet. Router drift is the prime
  suspect (routers were never recalibrated after their experts changed);
  the cheap ablation is to restore bf16 routers and re-measure.
- Single eval set (wikitext2). No task benchmarks, no code/math evaluation.

## 8.7 FINAL: deployed speed result (2026-08-12)

The ternarized model was exported to GGUF and benchmarked in llama.cpp against
the stock Q4_K_M release of the same model, same machine, same flags.

| | Q4_K_M (stock) | Ternary Q2_K | delta |
|---|---|---|---|
| generation (tg128, 18T) | 16.74 tok/s | **23.74 tok/s** | **+42%** |
| prompt processing (pp512, 18T) | 58.50 tok/s | **107.08 tok/s** | **+83%** |
| file size | 45.08 GB | **27.25 GB** | **-40%** |
| bits per weight | ~4.5 | 2.94 | |

Reference hardware: 2x Xeon E5-2697 v4 (2016, no AVX-512/AMX), 256GB DDR4-1866,
Quadro RTX 4000 8GB. Config: `-ngl 999 -ncmoe 999 -fa 1` (attention on GPU,
all experts in system RAM). 24 threads is faster for prompt processing
(133.91 tok/s) but slower for generation (20.85) — NUMA contention, same
pattern seen throughout this project.

### Export path (and the two dead ends)
1. **TQ1_0/TQ2_0 rejected on evidence.** Measured the saved weights: GPTQ with
   blocksize=128 produced *group-128 asymmetric* ternary — exactly 3 distinct
   values per 128-block (100% of blocks in layer 24), with offsets averaging
   |mu|/alpha = 0.10-0.19 and 23-47% of blocks above 0.15. llama.cpp's ternary
   formats are symmetric with 256-blocks, so they cannot represent this without
   discarding the offsets. Additionally 25-50% of blocks are the deliberately
   preserved bf16 starved experts, which a blanket ternary pass would destroy.
2. **Q8_0 intermediate is a dead end** — llama.cpp refuses to requantize from
   q8_0 ("requantizing from type q8_0 is disabled"), discovered only after
   writing 79GB. Use f16.
3. **`--no-mtp` required.** Qwen3-Next ships a multi-token-prediction head with
   its own 512-expert MoE layer; it is only used for speculative decoding.
   (Our assembly script had also dropped those tensors — a filter on `.layers.`
   caught `mtp.layers.0.*`. No impact on quality; MTP is not used in normal
   inference.)
4. Final path: `convert_hf_to_gguf.py --outtype f16 --no-mtp` (148.5GB, 34 min)
   then `llama-quantize ... Q2_K 18` (27.25GB, 2.94 bpw).

**Q2_K rather than a true 1.58-bit format costs ~0.9 bpw** versus theoretical
ternary packing, because llama.cpp assigns higher precision to sensitive
tensors. A native asymmetric group-128 ternary kernel would close that gap and
push toward the ~35 tok/s originally projected — that is the obvious follow-up
for anyone continuing this work.

## 9. Status & next steps

- [x] Phase A: baseline verified (GPT-OSS-120B @ 9.89 tok/s hybrid)
- [x] Phase B: ternary advantage measured (2.1x optimized / 1.47x portable; 10B @ 3B-speed)
- [ ] Phase C (in progress): local end-to-end conversion PoC — heal a small dense
      model to ternary on this machine (PyTorch + progressive annealing + distill,
      optimizer state in 256GB RAM, RTX 4000 doing fwd/bwd), then run the healed
      GGUF in the measured runtimes. Proves the encode step runs on consumer gear.
- [ ] Rung 2.5 (new finding): **no publicly downloadable ternary model exists above
      10B** — PT-BitNet's 70B result is paper-only, weights never released (HF search
      2026-08-10: only mislabeled toy repos). PT-BitNet is block-wise post-training
      reconstruction (GPTQ-style, layer-at-a-time), so a 70B ternary Llama conversion
      plausibly fits this machine's 256GB RAM + 8GB GPU in days, not months.
      Reproducing it and *releasing the weights* would be a first, and a bigger
      community proof point than the 0.5B PoC.
- [ ] Publish: benchmark table + this document; evaluate feasibility of a pilot
      distributed conversion of a small MoE (e.g. an OLMoE/Mixtral-class model)
      before attempting GPT-OSS-120B.
- [ ] Ladder to the user's stated end goal (Kimi-K3-class at home): 0.5B QAT PoC →
      PT-BitNet 8B validation → 70B first-public-release → OLMoE router problem →
      GPT-OSS-120B (per-expert, solo-slow or community-distributed) → K2/K3 class
      (needs ~600GB-RAM host; a $3-5K used server, not a GPU farm).
