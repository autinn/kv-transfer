# Cross-Model KV Cache Transfer in the Qwen3 Family

A replication and extension of Heo et al., **"Cross-Model KV Cache Transfer in LLM Families:
A Closed-Form Linear Mapping for Prefill Reuse"** ([arXiv 2608.03893](https://arxiv.org/html/2608.03893v1)).

A small model reads the prompt. A linear map turns its KV cache into the format a larger model
from the same family expects, and the larger model answers without reading the prompt itself.
The map is a ridge regression for each layer and KV head, solved in closed form, with no
gradient descent.

This repo tests the method on five Qwen3 pairs, from 0.6B → 1.7B (smaller than anything in the
paper) up to the paper's own 14B → 32B.

**Headline result.** With a k = 8 mapper, the large model keeps 92–98% of its own HellaSwag
accuracy on all five pairs (table below, Fig 1). On the paper's 14B → 32B pair it scores
80.93 acc_norm, against 80.70 in the paper.

**Quickstart** (any laptop, no GPU):

```bash
git clone https://github.com/autinn/kv-transfer && cd kv-transfer
uv venv --python 3.12 && source .venv/bin/activate && uv pip install -e ".[dev,plot]"
pytest tests/ -q -m "not slow"   # unit tests, a few seconds, no downloads
bash scripts/run_laptop.sh       # about 25 min: reproduces the 0.6B → 1.7B, k = 1 row at small scale
```

The full runs need a data-centre GPU. Their time and cost are in [Full runs](#full-runs-gpu).

---

## Results

HellaSwag validation set (all 10,042 questions), zero-shot, acc_norm. **Retention** is the
large model's accuracy with the mapped cache divided by its accuracy on its own. Every mapper
uses the same recipe: 500 FineWeb-Edu sequences of 1,024 tokens, all-heads features,
λ = 0.01.

| Pair | Layers | Hidden size | Direct copy | k = 1 | **k = 8** | Held-out key R² (k = 8) |
|---|---|---|---:|---:|---:|---:|
| 0.6B → 1.7B | 28 → 28 | 1,024 → 2,048 | 56.1% | 89.3% | **92.2%** | 0.710 |
| 1.7B → 4B | 28 → 36 | 2,048 → 2,560 | 38.4% | 80.0% | **92.3%** | 0.707 |
| 4B → 8B | 36 → 36 | 2,560 → 4,096 | 91.8% | 92.9% | **95.5%** | 0.752 |
| 14B → 32B | 40 → 64 | 5,120 → 5,120 | 68.4% | 95.0% | **97.8%** | 0.730 |
| 8B → 32B | 36 → 64 | 4,096 → 5,120 | 63.9% | 81.4% | **94.5%** | 0.685 |

- **k** is how many small-model layers feed each large-model layer.
- **Direct copy** gives the large model the small model's cache without mapping it (`zero_copy` in the code). This is the
  baseline the mapper has to beat.
- For the first four pairs, every k = 8 vs direct copy and k = 8 vs k = 1 gap is significant on
  a paired test (`scripts/08_paired_test.py`). The smallest is +1.8 points, p = 3e−14.

![HellaSwag retention for the five pairs](results/plots/writeup/fig1_retention.png)

What the pairs show:

1. **The method replicates.** On 14B → 32B, k = 8 scores 80.93 acc_norm; the paper reports
   80.70.
2. **It works below 3B.** Both small pairs keep about 92%.
3. **When each large-model layer has a partner, one source layer does nearly all the work.**
   Same depth (0.6B → 1.7B, 4B → 8B) or shared layers (14B → 32B) give each layer a partner,
   and going from k = 1 to k = 8 adds only 2.6–2.9 retention points. Without a partner
   (1.7B → 4B, 8B → 32B) it adds 12–13. Our 14B → 32B k = 1 (all heads) keeps 95.0%; the
   paper's k = 1 figure for this pair is 44.81 acc_norm (about 54%).
4. **14B → 32B gets a head start from shared weights.** The 32B's `k_proj` weights show
   that it reuses the 14B's layers: layers 0–31 match 14B layers 0–31, and 32–63 match
   14B layers 8–39 (Fig 7).
5. **The method still works without shared layers.** 8B → 32B has the same target as
   14B → 32B, but the widths differ, so no layer can be shared. Its probe goes flat (Fig 8), yet
   the k = 8 mapper still keeps 94.5%. Shared layers (together with the smaller size gap) are
   worth up to about 3 points, not the whole result (Fig 10).

![Same 32B target with and without shared layers](results/plots/writeup/fig10_scale_vs_copies.png)

### Speedup

How long the large model takes to get a usable cache: mapping the small model's cache vs
reading the prompt itself. The protocol follows the paper: 64 to 32K tokens, 50 warmup runs,
30 timed runs, median (`scripts/10_speedup.py`).

| Pair | GPU | 64 tokens | 1K | 8K | 32K | Paper |
|---|---|---:|---:|---:|---:|---|
| 14B → 32B, k = 8 | H100 PCIe | 5.6× | 13.1× | 15.7× | **21.8×** | 4.4× / 17× / 25.1× |
| 0.6B → 1.7B, k = 8 | L4 | 2.6× | 2.3× | 2.7× | out of memory | not reported |

These numbers assume the small model has already read the prompt. Counting its prefill too,
14B → 32B is only 1.6–2.1× faster end to end. Timing uses a mapper of the fitted shape with
random weights, which does the same arithmetic as a fitted one.

---

## Data

| Dataset | Used for | Source |
|---|---|---|
| FineWeb-Edu, `sample-10BT`, train split | Calibration text for the mapper (streamed, 500 × 1,024 tokens, seed 0) | [HuggingFaceFW/fineweb-edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) |
| HellaSwag, validation split | The benchmark behind every retention number | [Rowan/hellaswag](https://huggingface.co/datasets/Rowan/hellaswag) |
| WikiText-2 (raw), test split | Perplexity check on text from outside the calibration domain | [Salesforce/wikitext](https://huggingface.co/datasets/Salesforce/wikitext) |
| Qwen3 0.6B – 32B (base weights) | The source and target models | [Qwen on Hugging Face](https://huggingface.co/Qwen) |

Everything downloads automatically through `datasets` and `transformers` the first time a
script needs it.

---

## Run it yourself

### Setup

```bash
git clone https://github.com/autinn/kv-transfer && cd kv-transfer
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e ".[dev,plot]"
source .env.sh                      # HF_HUB_DISABLE_XET=1: avoids a second copy of every download
pytest tests/ -q -m "not slow"      # 78 passed, no downloads, a few seconds
```

### Laptop trial: 0.6B → 1.7B on a Mac or CPU

This runs the whole method at small scale. It calibrates on 64 sequences of 512 tokens
(the full run uses 500 of 1,024), captures both models' KV, runs the probe, fits one mapper
(k = 1) and scores it on 200 HellaSwag questions.

```bash
bash scripts/run_laptop.sh              # Apple silicon
DEVICE=cpu bash scripts/run_laptop.sh   # any machine
```

It needs about 5 GB of downloads and 8 GB of RAM. From a fresh clone on an 8-core cloud CPU, it took 25 minutes, downloads included.

Expected result on CPU (MPS runs in float16, so its numbers can differ by a question or two):

| Config | HellaSwag acc_norm (200 questions) | Retention |
|---|---:|---:|
| standalone | 0.495 | 100% |
| oracle | 0.495 | 100% |
| zero_copy | 0.295 | 59.6% |
| mapper_k1_lam0.01_allheads | 0.440 | 88.9% |

What to check:

- **Oracle = standalone.** The oracle passes the large model's own cache through the transfer
  path. Any gap means the transfer code is broken.
- **Mapper > direct copy (`zero_copy`).** The fitted map carries real information.

Retention lands near the full run's k = 1 figure (89.3%). With only 200 questions, each
accuracy is ±3–4 points, so this is a check that the code works, not a result.

### Full runs (GPU)

Each pair needs a data-centre GPU and 100 GB or more of disk. All runs used rented GPUs
(Modal and a cloud pod). The laptop trial above is the cheap way to check the code.

| Pair | GPU | GPU time: probe → fit (k = 1, 8) → HellaSwag | Cost (estimate) |
|---|---|---:|---:|
| 0.6B → 1.7B | A10, 24 GB | about 1.5 h | $1–2 |
| 1.7B → 4B | A100, 80 GB | 1 h 18 min | $2–3 |
| 4B → 8B | A100, 80 GB | 1 h 55 min | $3–4 |
| 14B → 32B | H100, 80 GB | about 2 h | $5–8 |
| 8B → 32B | H100, 80 GB (Modal) | under 3 h | $7–12 |

The times are measured stage times, except 8B → 32B, which is bounded by the stage time limits in
`modal_pair.py`. The costs are those times multiplied by on-demand list prices (about $1/h for an
A10, $2/h for an A100 and $3–4/h for an H100), not billed amounts. Model downloads and setup add
about 15 minutes per pair. Reproducing every row costs roughly $20–30. The speedup benchmark
(`scripts/10_speedup.py`) is a separate run of about 2 hours on an H100 for both 32B pairs.

```bash
bash scripts/run_pair.sh configs/qwen3_0.6b_to_1.7b.a10.yaml   # 24 GB GPU
bash scripts/run_pair.sh configs/qwen3_1.7b_to_4b.yaml         # 80 GB GPU
bash scripts/run_pair.sh configs/qwen3_4b_to_8b.yaml           # 80 GB GPU
```

Each run goes probe → fit (k = 1 and 8) → held-out R² → HellaSwag → paired test, and resumes
from whatever is already on disk. For 14B → 32B, use
`configs/qwen3_14b_to_32b_replication.yaml` (see [GPU.md](GPU.md) for setup notes). The
Modal versions are `modal_run.py` (0.6B → 1.7B) and `modal_pair.py` (8B → 32B).

Expected for 0.6B → 1.7B (committed as `results/qwen3_0.6b_to_1.7b/eval_tasks.json`):

| Config | HellaSwag acc_norm | Retention |
|---|---:|---:|
| standalone | 0.6031 | 100% |
| oracle | 0.6031 | 100% |
| zero_copy | 0.3381 | 56.1% |
| mapper_k1_lam0.01_allheads | 0.5384 | 89.3% |
| mapper_k8_lam0.01_allheads | 0.5563 | 92.2% |

### Fitted mappers

The mappers are 0.24–4.3 GB each, too large for git. They are on Hugging Face at
[autinnn/qwen3-kv-transfer-mappers](https://huggingface.co/autinnn/qwen3-kv-transfer-mappers):

| Pair | On Hugging Face |
|---|---|
| 0.6B → 1.7B | k = 1, k = 8 |
| 1.7B → 4B | k = 8 |
| 4B → 8B | k = 8 |
| 8B → 32B | k = 1, k = 8 |
| 14B → 32B | not uploaded: the k = 8 mapper was fitted on a rented pod that has since been deleted. `run_pair.sh` with `configs/qwen3_14b_to_32b_replication.yaml` refits it in about 35 s on an H100, after the probe. |

To score one without refitting:

```bash
python scripts/07_eval_tasks.py --config configs/qwen3_4b_to_8b.yaml --tasks hellaswag \
  --mappers <downloaded .pt>
```

### Figures

`python scripts/09_writeup_figures.py` rebuilds the figures in `results/plots/writeup/` from
the committed results. It takes about a minute and needs no GPU.

| Figure | What it shows |
|---|---|
| `fig1_retention.png` | Retention per pair: direct copy, k = 1, k = 8 |
| `fig2_alignment.png` | Best small-model layer for each large-model layer |
| `fig3_probe_heatmaps.png` | Single-layer key R² for every layer pair |
| `fig4_heads.png` | Same-head vs all-heads features |
| `fig5_heldout_r2.png` | Fit on calibration text vs held-out text |
| `fig6_speedup.png` | Latency and speedup vs prompt length |
| `fig7_lineage.png` | 14B → 32B: cosine of the raw `k_proj` weights (no data) next to the probe R² (activations on text) |
| `fig8_same_target_probe.png` | Same 32B target: probe from the 14B vs from the 8B |
| `fig9_examples.png` | Two HellaSwag questions the mapper gets right and wrong (from `scripts/12_failure_examples.py`) |
| `fig10_scale_vs_copies.png` | Retention with and without shared layers; what the full mapper adds over one layer |
| `fig11a_partner_example.png` | One target layer scored against every source layer: 4B → 8B (one clear partner) vs 8B → 32B (none) |
| `fig11b_partner_summary.png` | All pairs: best single-layer R² by depth, and its lead over the runner-up |
| `fig12_mapper_gain.png` | Key R² on calibration text: best single source layer vs the k = 8 all-heads mapper, per pair |
| `fig13_heads.png` | HellaSwag retention, same-head vs all-heads features (0.6B → 1.7B and 14B → 32B) |

---

## Method

For each large-model layer and KV head, with RoPE removed from the keys:

```
K̂ = (K_s · R_s⁻¹ · W_K + b_K) · R_t      keys: un-rotate, map, re-rotate
V̂ =  V_s · W_V + b_V                     values carry no position
W = (XᵀX + λI)⁻¹ XᵀY,  λ = 0.01           X = all 8 KV heads of the top-k small-model layers
```

1. **Probe.** Fit a one-layer map for every (small layer, large layer, head) and keep only
   its R². This ranks which small-model layers to read from.
2. **Fit.** For each large-model layer, take the top-k layers from the probe and solve the
   ridge regression from `XᵀX` and `XᵀY`, accumulated shard by shard so the full design
   matrix is never built.

Two details that are easy to get wrong, both covered by tests:

- **RoPE convention.** Qwen3 pairs dimension *i* with *i + D/2* (NeoX style). The other
  convention still runs and gives plausible numbers. `tests/test_rope.py` checks against
  Hugging Face's implementation.
- **Where to capture keys.** Qwen3 normalises keys before RoPE, so the hook sits on `k_norm`.
  `tests/test_identity.py` maps a model onto itself and must reproduce its logits (measured
  error 2.9e−05).

Any two dense Qwen3 models can be paired: they all have 8 KV heads of dimension 128, the same
RoPE base and the same tokenizer.

---

## Layout

```
src/kvtransfer/   rope, capture, kvstore (KV to disk once), batched_gram + stream (Gram
                  accumulators), ridge, select (top-k), mapper, graft, eval/, bench
scripts/          numbered in pipeline order; there is no 01 (KV capture happens inside 02)
  02_probe_r2.py           probe: R² for every layer pair
  03_fit.py                fit mappers at each k (--all-heads, --holdout-shards)
  04_report_probe.py       probe → text report
  05_eval.py               WikiText-2 perplexity
  07_eval_tasks.py         benchmark retention
  08_paired_test.py        paired significance test
  09_writeup_figures.py    all figures
  10_speedup.py            transfer vs re-prefill latency
  11_weight_similarity.py  k_proj weight cosine between two models (Fig 7)
  12_failure_examples.py   which questions the mapper loses
  run_laptop.sh            the laptop trial
  run_pair.sh              one pair on a GPU, start to finish
configs/          one YAML per pair: models, calibration, device, λ, k, tasks
results/          committed scores, probe grids and figures for every pair
tests/            fast unit tests, plus slow end-to-end checks (-m slow)
```

---

## Citation

The method is from:

```bibtex
@article{heo2026crossmodel,
  title   = {Cross-Model KV Cache Transfer in LLM Families: A Closed-Form Linear Mapping for Prefill Reuse},
  author  = {Heo, Taekyung and Shafipour, Rasoul and Zhao, Ritchie and Golub, Maximilian and
             Kamani, Mohammad Mahdi and Borkar, Ritika and Chandran, Makesh Tarun and
             Zardoshti, Pantea and Rouhani, Bita Darvish},
  journal = {arXiv preprint arXiv:2608.03893},
  year    = {2026}
}
```

Code in this repo is MIT-licensed ([LICENSE](LICENSE)).
