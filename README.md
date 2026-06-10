# MoE-XSum: Sparse Mixture-of-Experts for Extreme Summarization

A from-scratch **Sparse Mixture-of-Experts (MoE) Transformer** for extreme abstractive
summarization on the [XSum](https://huggingface.co/datasets/EdinburghNLP/xsum) dataset,
together with strong fine-tuned baselines and three bonus extensions
(load-balancing analysis, Grouped-Query Attention, and LoRA-based experts).

This was originally Assignment 3 of the Advanced NLP course and has been
restructured into an installable, modular Python package.

---

## Overview

The core contribution is a sparse MoE layer implemented from scratch that can replace the
feed-forward block of a Transformer. It supports two routing strategies and an optional
load-balancing objective:

- **Top-k token-choice routing** &mdash; a learned, noisy gating network sends each token to its
  top-`k` experts. This router is differentiable and benefits from a load-balancing loss.
- **Hash routing** &mdash; each token is deterministically assigned to an expert by a fixed hash of
  its representation. This router is non-learned, so load balancing does not apply to it.
- **Load-balancing loss** &mdash; the Switch-Transformer auxiliary loss that encourages an even token
  distribution across experts (used only with top-k routing).

Two model families are provided: a fully **from-scratch** encoder-decoder MoE Transformer, and a
**hybrid** model that keeps a pretrained BART encoder/decoder but swaps in custom MoE
feed-forward layers (and, for the bonuses, custom attention and LoRA experts).

---

## Key features

- Sparse MoE layer written from scratch (experts, routing, capacity, load balancing).
- Two routing algorithms (top-k and hash) plus a Switch-style load-balancing loss.
- Baselines: BART-large-XSum inference, T5 fine-tuning, and Llama instruction-tuning with PEFT/LoRA.
- **Bonus 1** &mdash; load-balancing ablation (top-k and hash, with and without the auxiliary loss).
- **Bonus 2** &mdash; from-scratch **Grouped-Query Attention** as a drop-in replacement for BART attention.
- **Bonus 3** &mdash; **LoRA-based experts** with a single shared base FFN plus per-expert low-rank
  adapters, which makes the expert block parameter-efficient.
- A full evaluation suite: ROUGE-1/2/L, BLEU, BERTScore, compression ratio, extractiveness,
  novel-n-gram ratio, and SummaC factual consistency.

---

## Repository structure

```
moe-xsum/
├── pyproject.toml              # Installable package metadata
├── requirements.txt            # Pinned dependencies (exact reproduction)
├── README.md
├── src/
│   └── moe_xsum/               # The library
│       ├── config.py           # MoEConfig dataclass + preset builders
│       ├── paths.py            # Portable output/cache directory layout
│       ├── inference.py        # Summary generation
│       ├── baselines.py        # BART / T5 / Llama baselines
│       ├── distributed.py      # Expert-parallel (multi-GPU) MoE
│       ├── hf_upload.py        # Hugging Face Hub upload helpers
│       ├── visualization.py    # Comparison / expert-usage plots
│       ├── plotting.py         # Training-curve & routing-balance plots
│       ├── data/
│       │   ├── dataset.py      # XSum loading, tokenization, dataloaders
│       │   └── setup.py        # Dataset download/cache
│       ├── moe/                # The Mixture-of-Experts layer (split into modules)
│       │   ├── experts.py      # Expert feed-forward networks
│       │   ├── routing.py      # TopKGating + HashRouting
│       │   ├── load_balancing.py  # Load-balancing loss + tracker
│       │   ├── lora.py         # LoRA experts (independent + shared-base)
│       │   └── layer.py        # SparseMoELayer
│       ├── models/
│       │   ├── transformer.py  # From-scratch encoder-decoder MoE Transformer
│       │   ├── hybrid.py       # BART + MoE feed-forward layers
│       │   ├── hybrid_gqa.py   # BART + MoE with from-scratch GQA attention
│       │   └── gqa_scratch.py  # Standalone from-scratch GQA module
│       ├── training/
│       │   └── trainer.py      # Training / validation / checkpointing
│       ├── evaluation/
│       │   ├── metrics.py      # ROUGE, BLEU, BERTScore, compression, etc.
│       │   └── summac.py       # SummaC factual-consistency scoring
│       └── experiments/
│           ├── compare.py      # Bonus-1 with/without load-balancing pipeline
│           ├── run_all.py      # Full train+evaluate pipeline
│           └── combine.py      # Merge per-model results
├── scripts/                    # Runnable entry points (import the library)
│   ├── main.py                 # CLI for the whole project
│   ├── setup_dataset.py
│   ├── combine_results.py
│   ├── baselines/              # bart_inference / finetune_t5 / finetune_llama
│   ├── train/                  # one script per model (see table below)
│   └── hf/                     # per-model Hugging Face upload scripts
└── reports/                    # Report PDFs and training plots
    ├── results.pdf
    ├── bonus.pdf
    ├── human_eval.pdf
    ├── llm_judge.pdf
    └── plots/                  # router balance, loss curves, tokens-per-expert
```

---

## Installation

Requires Python 3.9+ and a recent PyTorch.

```bash
git clone https://github.com/Ishaank1805/moe-xsum.git
cd moe-xsum

# Option A: install the package (pulls portable dependency ranges)
pip install -e .

# Option B: reproduce the exact pinned environment used for the experiments
pip install -r requirements.txt
pip install -e . --no-deps
```

`requirements.txt` pins a CUDA 12.6 PyTorch build. On CPU or a different CUDA version,
install the matching `torch` wheel first (see https://pytorch.org), then run `pip install -e .`.

By default all checkpoints, caches, and results are written under `./runs`. Override this with:

```bash
export MOE_XSUM_HOME=/path/to/your/workdir
```

---

## Dataset

```bash
python scripts/setup_dataset.py
```

This downloads and caches `EdinburghNLP/xsum` into the cache directory under `MOE_XSUM_HOME`.

---

## Usage

The simplest way in is the CLI:

```bash
python scripts/main.py --help
python scripts/main.py --quick        # a fast end-to-end smoke run
```

You can also run any stage directly.

**Baselines**

```bash
python scripts/baselines/bart_inference.py     # BART-large-XSum, inference only
python scripts/baselines/finetune_t5.py        # fine-tune T5
python scripts/baselines/finetune_llama.py     # instruction-tune Llama (needs HF auth)
```

**Main MoE models**

```bash
python scripts/train/moe_topk.py     # top-k routing
python scripts/train/moe_hash.py     # hash routing
```

**Bonus 1 &mdash; load-balancing ablation**

```bash
python scripts/train/topk_with_lb.py
python scripts/train/topk_without_lb.py
python scripts/train/hash_with_lb.py     # load balancing is a no-op for hash routing
python scripts/train/hash_without_lb.py
```

**Bonus 2 &mdash; Grouped-Query Attention**

```bash
python scripts/train/standard_mha.py     # hybrid BART+MoE with standard attention (baseline)
python scripts/train/gqa.py              # hybrid BART+MoE with from-scratch GQA
```

**Bonus 3 &mdash; LoRA experts**

```bash
python scripts/train/lora_experts.py
```

**Evaluation and aggregation**

Each training script evaluates its model and writes a results JSON. To combine everything:

```bash
python scripts/combine_results.py
```

Outputs land in `$MOE_XSUM_HOME/outputs/` (`all_results.json` and comparison plots under
`final_results/`).

---

## Models

Pretrained checkpoints are on the Hugging Face Hub under
[`Ishaank18`](https://huggingface.co/Ishaank18).

| Model | Script | Hugging Face |
|-------|--------|--------------|
| BART-large-XSum (inference baseline) | `scripts/baselines/bart_inference.py` | `facebook/bart-large-xsum` |
| T5-base fine-tuned | `scripts/baselines/finetune_t5.py` | [`Ishaank18/t5-base-xsum`](https://huggingface.co/Ishaank18/t5-base-xsum) |
| Llama-1B + LoRA | `scripts/baselines/finetune_llama.py` | [`Ishaank18/llama-1b-xsum-lora`](https://huggingface.co/Ishaank18/llama-1b-xsum-lora) |
| MoE, top-k routing (with load balancing) | `scripts/train/moe_topk.py`, `topk_with_lb.py` | [`Ishaank18/moe-topk-loadbalancing`](https://huggingface.co/Ishaank18/moe-topk-loadbalancing) |
| MoE, top-k routing (no load balancing) | `scripts/train/topk_without_lb.py` | [`Ishaank18/moe-topk-no-loadbalancing`](https://huggingface.co/Ishaank18/moe-topk-no-loadbalancing) |
| MoE, hash routing | `scripts/train/moe_hash.py`, `hash_with_lb.py` | [`Ishaank18/moe-load-hash-xsum`](https://huggingface.co/Ishaank18/moe-load-hash-xsum) |
| MoE, hash routing (no load balancing) | `scripts/train/hash_without_lb.py` | [`Ishaank18/moe-hash-no-loadbalancing`](https://huggingface.co/Ishaank18/moe-hash-no-loadbalancing) |
| Hybrid BART+MoE, standard attention | `scripts/train/standard_mha.py` | [`Ishaank18/moe-standard-mha-xsum`](https://huggingface.co/Ishaank18/moe-standard-mha-xsum) |
| Hybrid BART+MoE, Grouped-Query Attention | `scripts/train/gqa.py` | [`Ishaank18/moe-gqa-xsum`](https://huggingface.co/Ishaank18/moe-gqa-xsum) |
| Hybrid BART+MoE, LoRA experts | `scripts/train/lora_experts.py` | [`Ishaank18/moe-lora-experts-xsum`](https://huggingface.co/Ishaank18/moe-lora-experts-xsum) |

---

## Implementation notes

A few design points worth highlighting:

**Load balancing applies only to top-k routing.** The load-balancing auxiliary loss assumes a
*learned* router whose assignment probabilities can be shaped by gradients. Hash routing is fixed
and non-differentiable, so its auxiliary loss is identically zero and contributes no gradient.
The MoE layer enforces this: requesting load balancing with hash routing emits a warning and the
auxiliary loss stays at `0`. Consequently the "hash with load balancing" and "hash without load
balancing" configurations are, by construction, the same model &mdash; the comparison is reported
for completeness, not because it changes the result.

**LoRA experts share a base.** Parameter-efficient LoRA experts use a single base feed-forward
network shared across all experts, with a small per-expert low-rank adapter on top
(controlled by `lora_share_base`, default `True`). At BART dimensions (`d_model=768`, `d_ff=3072`,
`lora_r=8`) this reduces the expert-block parameters by roughly 70% compared with independent
full experts. Run `python -m moe_xsum.moe.lora` style usage via `compare_expert_parameters()` to
print the exact counts.

**Grouped-Query Attention** is implemented from scratch (`models/gqa_scratch.py`) and integrated
into BART as a drop-in attention module (`models/hybrid_gqa.py`), with the standard-attention
hybrid model (`standard_mha.py`) as the comparison baseline.

**Metrics.** `evaluation.metrics.evaluate_all_metrics` computes ROUGE-1/2/L, BLEU, BERTScore,
compression ratio, extractiveness, and novel-n-gram ratios for every model; SummaC factual
consistency is available via the `compute_factuality=True` flag (it is slower as it runs an NLI model).

---

## Reports

Written analysis and human/LLM evaluation are in `reports/`:
`results.pdf` (main results), `bonus.pdf` (bonus tasks), `human_eval.pdf`, and `llm_judge.pdf`.
Per-run training plots (router balance, loss curves, tokens-per-expert, imbalance vs. overflow)
are under `reports/plots/`.

---

## License

Released under the MIT License.
