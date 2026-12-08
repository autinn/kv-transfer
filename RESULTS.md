# Results and method details

The [README](README.md) has the headline result and how to run everything. This page has the rest.

## Full table

Every mapper uses the same recipe: 500 FineWeb-Edu sequences of 1,024 tokens, all-heads features, λ = 0.01.

| Pair | Layers | Hidden size | Direct copy | k = 1 | **k = 8** | Held-out key R² (k = 8) |
|---|---|---|---:|---:|---:|---:|
| 0.6B → 1.7B | 28 → 28 | 1,024 → 2,048 | 56.1% | 89.3% | **92.2%** | 0.710 |
| 1.7B → 4B | 28 → 36 | 2,048 → 2,560 | 38.4% | 80.0% | **92.3%** | 0.707 |
| 4B → 8B | 36 → 36 | 2,560 → 4,096 | 91.8% | 92.9% | **95.5%** | 0.752 |
| 14B → 32B | 40 → 64 | 5,120 → 5,120 | 68.4% | 95.0% | **97.8%** | 0.730 |
| 8B → 32B | 36 → 64 | 4,096 → 5,120 | 63.9% | 81.4% | **94.5%** | 0.685 |

## Findings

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

## Speedup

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

## Full-run scores for 0.6B → 1.7B

Expected for 0.6B → 1.7B (committed as `results/qwen3_0.6b_to_1.7b/eval_tasks.json`):

| Config | HellaSwag acc_norm | Retention |
|---|---:|---:|
| standalone | 0.6031 | 100% |
| oracle | 0.6031 | 100% |
| zero_copy | 0.3381 | 56.1% |
| mapper_k1_lam0.01_allheads | 0.5384 | 89.3% |
| mapper_k8_lam0.01_allheads | 0.5563 | 92.2% |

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

## Figures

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
