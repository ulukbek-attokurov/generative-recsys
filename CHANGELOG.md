# Changelog

## 0.1.0 - 2026-12-12

First release: supervised fine-tuning.

- SFT over semantic IDs in plain PyTorch: three training tasks, vocabulary extension, loss, training loop with
  validation and early stopping.
- Parity tests against MiniOneRec and transformers 4.57.1.
- Comparison of Qwen2.5-0.5B trained by the reference code and by this repository.
- Popularity baselines, dataset statistics and prediction checks.
