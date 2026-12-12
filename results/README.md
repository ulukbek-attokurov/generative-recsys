# SFT of Qwen2.5-0.5B: reference vs this repository

Run on 2026-12-09. The same base model was trained twice with the same settings, once by MiniOneRec's unmodified
`sft.py` and once by `genrec.sft`. MiniOneRec's unmodified `evaluate.py` and `calc.py` then scored both. All numbers
below are measured unless marked as estimates.

## Setup

| | |
|---|---|
| Base model | `Qwen/Qwen2.5-0.5B`, revision `060db649` |
| Data | Amazon Industrial and Scientific: 79,834 training examples (three tasks), 4,532 validation rows (next item), 4,533 test rows |
| Batch | 16 examples × 64 accumulation steps |
| Schedule | at most 10 epochs, learning rate 3e-4, 20 warmup steps, linear decay |
| Validation | every 39 steps (half an epoch), early-stopping patience 3, best weights restored |
| Precision, seed | bf16, 42 |
| Evaluation | batch 4, 50 beams, `max_new_tokens` 256, `length_penalty` 0 |
| Software | torch 2.6.0+cu124, transformers 4.57.1, Python 3.11 |
| Hardware | one RTX 4090 (24 GB) |

The known difference between the runs is the order of the training data: each implementation shuffles in its own way.

The training script ran from a private development repository (commit `a1e929f` there, recorded in
`sft/ours/report.json`). Since then, docstrings were rewritten, the script was renamed, and an unused early version
of the training loop was removed. The training computation is the same.

## Test metrics

| | HR@1 | HR@3 | HR@5 | HR@10 | HR@20 | HR@50 | NDCG@5 | NDCG@10 |
|---|---|---|---|---|---|---|---|---|
| Reference | 0.0587 | 0.0841 | 0.1015 | 0.1335 | 0.1696 | 0.2290 | 0.0807 | 0.0911 |
| This repository | 0.0554 | 0.0854 | 0.1008 | 0.1332 | 0.1747 | 0.2281 | 0.0789 | 0.0894 |
| Difference | −0.0033 | +0.0013 | −0.0007 | −0.0002 | +0.0051 | −0.0009 | −0.0018 | −0.0017 |

Each model produced 226,650 predictions: none invalid, empty or duplicated within a row.

One binomial standard error of HR@10 is √(0.133 × 0.867 / 4,533) ≈ 0.005 (estimate). The observed differences are
within that range. With one run each, this comparison cannot rank the implementations or rule out a small difference.

## Training

| | Reference | This repository |
|---|---|---|
| Best validation loss | 1.5459 at step 390 (epoch 5) | 1.5347 at step 312 (epoch 4) |
| Stopped early at | step 507 (epoch 6.5) | step 429 (epoch 5.5) |
| Wall time | 61 min, including loading and checkpoints | 52 min, training and validation only |
| Peak GPU memory allocated | 13.98 GiB | 14.93 GiB |

Validation loss on the next-item task:

| Step | 39 | 78 | 117 | 156 | 195 | 234 | 273 | 312 | 351 | 390 | 429 | 468 | 507 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Reference | 3.201 | 2.692 | 2.355 | 1.920 | 1.700 | 1.614 | 1.582 | 1.550 | 1.572 | **1.546** | 1.614 | 1.598 | 1.704 |
| This repository | 2.918 | 2.452 | 1.984 | 1.738 | 1.635 | 1.580 | 1.567 | **1.535** | 1.559 | 1.535 | 1.626 | | |

- **Overfitting starts around epoch 5.** Validation loss then rises while training loss keeps falling, from about
  0.33 at step 390 to 0.21 at step 507 in the reference run.
- **Training loss says little about recommendation quality.** 78% of the trained tokens belong to item titles, while
  validation covers only the next-item task.
- **The stopping step is sensitive to noise.** At step 390 this repository's run missed its best validation loss by
  0.0004. An improvement there would have kept it training for at least two more evaluations.
- **This repository's validation loss was lower during the first epochs.** The learning rates were identical at every
  step and the training losses were close. The different data order is a possible cause, but it was not tested
  separately.

## Files

- `scoreboard.csv`: all models on the same test set.
- `sft/reference/`: `run_meta.json` (command, versions, peak memory), `trainer_state.json` (per-step log up to the best
  checkpoint, step 390).
- `sft/ours/`: `report.json` (command, configuration, peak memory), `rows.jsonl` (per-step log).

Model weights and prediction files are not included.

## Baselines

`genrec.baselines` ranks items by how often they are a target in the train and validation rows; every test row gets the
same list. The recent-window variant counts only the last 4,000 rows. That window was chosen on validation data.
