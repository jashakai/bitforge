# bitforge — ternarizing a Mixture-of-Experts LLM on consumer hardware

Tooling used to produce, to our knowledge, **the first publicly released
ternarized Mixture-of-Experts model**: every one of Qwen3-Next-80B-A3B's
**24,576 expert weight matrices** quantized to `{-1, 0, +1}`, on a single
**NVIDIA Quadro RTX 4000 (8GB)** in a 2016-era dual-Xeon workstation.

**Model:** https://huggingface.co/Schackay3/Qwen3-Next-80B-A3B-Instruct-ternary-GGUF

All published ternary conversions before this (PT-BitNet, PT2-LLM,
Falcon3-1.58bit, Llama3-8B-1.58) target *dense* models. MoE introduces problems
that don't exist in the dense case — chiefly that experts are only trained on
the tokens routed to them, so calibration coverage is wildly uneven.

## Results

| | value |
|---|---|
| wikitext2 PPL, bf16 original | 5.75 |
| wikitext2 PPL, ternary | 8.69 (+51%) |
| generation speed vs stock Q4_K_M | 16.74 → **23.74 tok/s** (+42%) |
| prompt processing vs stock Q4_K_M | 58.50 → **107.08 tok/s** (+83%) |
| size vs stock Q4_K_M | 45.08 GB → **27.25 GB** (−40%) |
| conversion time | 34 h (122,333 s) on one 8GB GPU |

Coherence (greedy): `"The three primary colors are red, blue"` /
`"The capital of France is Paris."` / valid Python from `def reverse_string(s):`.

## Findings

### 1. A NaN bug in PT2-LLM that only MoE exposes

`solve_closed_form_alpha_mu()` in [PT2-LLM](https://github.com/XIANGLONGYAN/PT2-LLM)
has its epsilon commented out:

```python
# denom = sum_B2 - (sum_B ** 2) / d + 1e-8
denom = sum_B2 - (sum_B ** 2) / d          # == 0 for all-zero ternary rows
```

For an all-zero ternary row this is exactly `0`, giving `0/0 = NaN`, which the
AGA step then propagates across the **entire weight matrix**. Large dense
matrices essentially never produce an all-zero row, so the bug is invisible
there. Small expert matrices produce them constantly: **484 of 512 experts
failed before the fix, 0 after.** See `patches/`.

### 2. Expert utilization is depth-dependent

Experts routed fewer than 32 calibration tokens were left in bf16 rather than
quantized on noise. The count is not uniform:

| layers | starved experts (of 512) |
|---|---|
| 0–31 | 20–70 |
| 46–47 | **114–131** |

Deeper layers concentrate routing on fewer experts. Independently reproduced by
llama.cpp's own `llama-imatrix`, which reported 92% expert coverage at layer 0
but only 61–65% at layers 44–47. **Implication: a uniform calibration budget
under-serves deep layers.**

### 3. GPTQ produces *asymmetric group-128* ternary — incompatible with TQ1_0/TQ2_0

With `blocksize=128`, each row is split into 16 independently-scaled blocks
(measured: exactly 3 distinct values per 128-block, 100% of blocks in layer 24),
each with its own scale **and offset** (`|mu|/alpha` averaging 0.10–0.19, with
23–47% of blocks above 0.15).

llama.cpp's ternary formats are **symmetric** with 256-element blocks and cannot
represent this without discarding the offsets. `Q2_K` (scale + min per
sub-block) represents it far more faithfully — hence the released GGUF is Q2_K
at 2.94 bpw rather than a true 1.58-bit format. A native asymmetric group-128
ternary kernel is the obvious follow-up and should recover the remaining bits.

Run `scripts/analyze_offsets2.py` to reproduce this measurement on any
ternarized checkpoint.

## Method

Only the MoE experts are ternarized (>90% of parameters). The trunk —
router, DeltaNet linear attention, full attention, norms, embeddings, lm_head —
stays bf16: it's a small fraction of the weights and by far the riskiest part
to quantize aggressively.

Per layer, `quant_moe.py`:
1. captures the MoE block's input activations via a forward pre-hook,
2. replays the router's top-k selection to recover each expert's token subset,
3. runs GPTQ + ATQ per expert on its own slice of the fused 3D weight tensor,
4. feeds the **quantized** gate/up output into the down-projection's Hessian so
   its reconstruction absorbs upstream error,
5. leaves starved experts (<32 tokens) in bf16, and falls back to bf16 for any
   expert whose Hessian stays non-positive-definite under escalating damping.

Checkpoints are written per layer, so a multi-day run survives interruption.

## Consumer-hardware adaptations

The upstream code assumes a datacenter GPU. Getting it onto 8GB required:

- **CPU-hosted activation buffers**, per-sample slices moved to GPU on demand.
- **Not storing calibration inputs at all** — the per-block Gram matrix `S` is
  recovered from the undamped Hessian (`S = G_block / 2`), since keeping them
  costs ~15GB for the 70B-class down-projections.
- **Disabling the `gptaq` correction term for very wide linears** (its `dXXT` is
  a second `[cols, cols]` fp32 matrix — 3.3GB on top of the Hessian's 3.3GB).
- **Evicting the rest of the layer to CPU** while the widest projection runs.
- **fp32 activations throughout** — casting to fp16 overflows on outlier
  features (|x| > 65504) and silently poisons the Hessians.

## Gotchas worth knowing

- **transformers' fused-expert conversion OOMs at load** on a 256GB machine
  (double-materialization + Windows commit limit). `repack_fused.py` streams the
  checkpoint into the fused layout at ~8GB peak, after which it loads in 45s.
- **`save_pretrained` OOMs on fused 3D expert tensors** — same class of bug.
  `assemble_final.py` writes the final shards directly from layer checkpoints.
- **llama.cpp refuses to requantize from `q8_0`** ("requantizing from type q8_0
  is disabled"), discovered after writing 79GB. Use an f16 intermediate.
- **`--no-mtp` is required** when converting Qwen3-Next; the multi-token
  prediction head carries its own 512-expert MoE layer and is only used for
  speculative decoding.

## Usage

```bash
# 1. one-time: repack the HF checkpoint into fused-expert layout
python scripts/repack_fused.py

# 2. apply the adaptations to a PT2-LLM checkout
git clone https://github.com/XIANGLONGYAN/PT2-LLM && cd PT2-LLM
git apply ../patches/pt2-llm-moe-8gb.patch

# 3. ternarize (per-layer checkpoints; --maxlayer N for a quick dev cycle)
PT2_DATA_ROOT=./data PT2_LAYER_CKPT_DIR=./ckpt \
python scripts/quant_moe.py <fused_model_dir> wikitext2 atq

# 4. assemble, then export
python scripts/assemble_final.py
python convert_hf_to_gguf.py <out_dir> --outfile model-f16.gguf --outtype f16 --no-mtp
llama-quantize model-f16.gguf model-Q2_K.gguf Q2_K
```

## Known limitations

- Calibration was **wikitext2 only** (128 × 2048 tokens) — generic English prose
  for a code/math/multilingual/agentic model. Domain-matched calibration would
  very likely help.
- **SSR was not enabled** and **no distillation teacher** was used. Both are
  known to improve quality.
- The +51% perplexity increase is real; this is a speed/size trade, not a free
  lunch. For maximum quality use the stock Q4_K_M release.
- Single eval set. No MMLU / HumanEval / GSM8K numbers yet.
- Router drift is unquantified — the routers were never recalibrated after their
  experts changed. A router-only fine-tune is the obvious cheap experiment.

## Credits

- [Qwen3-Next-80B-A3B-Instruct](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct) — Apache 2.0
- [PT2-LLM](https://github.com/XIANGLONGYAN/PT2-LLM) (ICLR 2026) — Apache 2.0, the quantization method
- [llama.cpp](https://github.com/ggml-org/llama.cpp) — runtime and GGUF tooling

Apache 2.0.
