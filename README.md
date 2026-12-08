# Cross-Model KV Cache Transfer in the Qwen3 Family

A replication of Heo et al., **"Cross-Model KV Cache Transfer in LLM Families: A Closed-Form
Linear Mapping for Prefill Reuse"** ([arXiv 2608.03893](https://arxiv.org/abs/2608.03893)).
A small model reads the prompt, a ridge-regression map turns its KV cache into the format a
larger model from the same family expects, and the larger model answers without reading the
prompt itself.

## Result

The paper's main result replicates. On Qwen3-14B → 32B, the k = 8 mapper scores 80.93 HellaSwag
acc_norm, against 80.70 in the paper. The method also works on four pairs the paper did not
test, down to 0.6B → 1.7B, keeping 92–96% of the large model's accuracy at k = 8.

HellaSwag validation (10,042 questions), zero-shot. **Retention** is the large model's accuracy
with the mapped cache divided by its accuracy on its own. **k** is the number of small-model
layers that feed each large-model layer. **Direct copy** hands over the small model's cache
unmapped.

| Pair | Direct copy | k = 1 | **k = 8** | Paper (acc_norm) |
|---|---:|---:|---:|---|
| 0.6B → 1.7B | 56.1% | 89.3% | **92.2%** | not tested |
| 1.7B → 4B | 38.4% | 80.0% | **92.3%** | not tested |
| 4B → 8B | 91.8% | 92.9% | **95.5%** | not tested |
| 8B → 32B | 63.9% | 81.4% | **94.5%** | not tested |
| 14B → 32B | 68.4% | 95.0% | **97.8%** (80.93 acc_norm) | k = 8: 80.70 · k = 1: 44.81 |

On the first four pairs, every k = 8 gain over direct copy and over k = 1 is significant on a
paired test (`scripts/08_paired_test.py`). Further findings, the speedup benchmark and method details are in
[RESULTS.md](RESULTS.md).

## Quickstart (laptop, no GPU)

```bash
git clone https://github.com/autinn/kv-transfer && cd kv-transfer
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e ".[dev,plot]"      # or: pip install -e ".[dev,plot]"
source .env.sh                       # stops Hugging Face keeping a second copy of each download
pytest tests/ -q -m "not slow"       # 78 tests, a few seconds, no downloads
bash scripts/run_laptop.sh           # ~25 min; add DEVICE=cpu on a machine without Apple silicon
```

`run_laptop.sh` runs the whole method on 0.6B → 1.7B at small scale: 64 calibration sequences of
512 tokens, one k = 1 mapper, 200 HellaSwag questions. It needs about 5 GB of downloads and 8 GB
of RAM. Expected output:

| Large model's cache | acc_norm (200 questions) | Retention |
|---|---:|---:|
| Its own (`standalone`) | 0.495 | 100% |
| Its own, passed through the transfer code (`oracle`) | 0.495 | 100% |
| Direct copy (`zero_copy`) | 0.295 | 59.6% |
| Mapped, k = 1 (`mapper_k1_lam0.01_allheads`) | 0.440 | 88.9% |

Retention lands near the full run's 89.3% for this pair. Oracle must equal standalone; any gap
means the transfer code is broken.

## Full runs (GPU)

```bash
bash scripts/run_pair.sh configs/qwen3_0.6b_to_1.7b.a10.yaml
bash scripts/run_pair.sh configs/qwen3_1.7b_to_4b.yaml
bash scripts/run_pair.sh configs/qwen3_4b_to_8b.yaml
bash scripts/run_pair.sh configs/qwen3_8b_to_32b.yaml
bash scripts/run_pair.sh configs/qwen3_14b_to_32b_replication.yaml
```

Each run goes probe → fit (k = 1 and 8) → HellaSwag → paired test, and resumes from what is
already on disk. It needs 100 GB or more of disk.

| Pair | GPU | GPU time | Cost (estimate) |
|---|---|---:|---:|
| 0.6B → 1.7B | A10, 24 GB | ~1.5 h | $1–2 |
| 1.7B → 4B | A100, 80 GB | 1 h 18 min | $2–3 |
| 4B → 8B | A100, 80 GB | 1 h 55 min | $3–4 |
| 8B → 32B | H100, 80 GB | under 3 h | $7–12 |
| 14B → 32B | H100, 80 GB | ~2 h | $5–8 |

Costs are GPU time multiplied by on-demand list prices (about $1/h for an A10, $2/h for an A100,
$3–4/h for an H100). Reproducing every row costs roughly $20–30.

## Data

| Dataset | Used for | Source |
|---|---|---|
| FineWeb-Edu, `sample-10BT` | Calibration text: 500 × 1,024 tokens, seed 0 | [HuggingFaceFW/fineweb-edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) |
| HellaSwag, validation | Every retention number | [Rowan/hellaswag](https://huggingface.co/datasets/Rowan/hellaswag) |
| WikiText-2, test | Perplexity check outside the calibration domain | [Salesforce/wikitext](https://huggingface.co/datasets/Salesforce/wikitext) |
| Qwen3 0.6B–32B, base | Source and target models | [Qwen on Hugging Face](https://huggingface.co/Qwen) |

All of it downloads automatically on first use.

## Fitted mappers

[autinnn/qwen3-kv-transfer-mappers](https://huggingface.co/autinnn/qwen3-kv-transfer-mappers)

## Layout

```
src/kvtransfer/   the method: RoPE, KV capture, Gram accumulation, ridge fit, mapper, graft, eval
scripts/          the pipeline in order (02 probe → 03 fit → 07 HellaSwag → 08 paired test),
                  run_laptop.sh, run_pair.sh, and 09_writeup_figures.py for all figures
configs/          one YAML per pair
results/          committed scores and probe grids for every pair
tests/            fast unit tests; slow end-to-end checks with -m slow
```

## Citation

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

MIT license ([LICENSE](LICENSE)).
