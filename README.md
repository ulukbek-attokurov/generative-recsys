# Generative recommendation with LLMs

Recommendation as language modelling: every item gets a short code of discrete tokens (a *semantic ID*, SID),
and a language model learns to generate the SID of the next item a user will interact with.

This repository implements the supervised fine-tuning (SFT) stage in plain PyTorch, without
`transformers.Trainer`, and checks it against a published reference,
[MiniOneRec](https://github.com/AkaliKong/MiniOneRec) ([paper](https://arxiv.org/abs/2510.24431)). Both
implementations were trained with the same settings and scored by the same unmodified evaluation script.

## Result

Qwen2.5-0.5B on Amazon *Industrial and Scientific*, 4,533 test rows, 50-beam constrained decoding.

| Model | HR@5 | HR@10 | NDCG@5 | NDCG@10 | Invalid items |
|---|---|---|---|---|---|
| Most popular | 0.0472 | 0.0642 | 0.0457 | 0.0511 | 0 |
| Most popular, recent window | 0.0585 | 0.0743 | 0.0508 | 0.0560 | 0 |
| SFT 0.5B, reference `sft.py` | 0.1015 | 0.1335 | 0.0807 | 0.0911 | 0 |
| **SFT 0.5B, this repository** | **0.1008** | **0.1332** | **0.0789** | **0.0894** | **0** |
| *MiniOneRec released checkpoint, 1.5B after RL* | *0.1319* | *0.1577* | *0.1091* | *0.1174* | *0* |

All rows were measured here. The last row is the authors' checkpoint evaluated with their code, not a model
trained in this project; the paper reports HR@10 0.1586 and NDCG@10 0.1167 for it.

- The two SFT implementations differ by 0.0002 in HR@10. One binomial standard error is about 0.005, so this run
  shows no difference in quality between them.
- Both reach about twice the HR@10 of the popularity baselines.

Training curves, run details and limits: [results/README.md](results/README.md).

## Method

**Items as tokens.** The data ships three-token SIDs such as `<a_107><b_93><c_0>`. Their 560 distinct tokens are
added to the Qwen tokenizer, and the embedding matrix grows with them. The output head is tied to it.

**Three training tasks**, 79,834 examples in total:

| Task | Input → target | Examples | Share of trained tokens |
|---|---|---|---|
| Next item | history of SIDs → next SID | 36,259 | 13.1% |
| Alignment | title ↔ SID | 7,316 | 9.1% |
| Next title | history of SIDs → next title | 36,259 | 77.8% |

Only target tokens are trained; prompt tokens are masked out of the loss.

**Training.** AdamW with learning rate 3e-4, 20 warmup steps, then linear decay. The batch is 1,024 examples
(16 × 64 accumulation steps), and the loss is normalised by the number of trained tokens in the whole batch.
Validation on the next-item task runs every half epoch; training stops after three evaluations without
improvement, and the best weights are restored.

## How the implementation is verified

The tests compare this code with the reference instead of checking it only against itself:

| Part | Checked against |
|---|---|
| All 79,834 training examples | MiniOneRec's dataset classes, token for token |
| Loss | `ForCausalLMLoss` in transformers 4.57.1 |
| Vocabulary extension | `resize_token_embeddings` |
| Training loop: losses, gradient norms, learning rates, validation losses, final weights | `transformers.Trainer`, on a two-layer Qwen2 with a fixed data order |
| Early stopping | `EarlyStoppingCallback` |

CI downloads the reference code and data at a fixed commit and runs all of these tests.

## Layout

```
src/genrec/sft/             SFT: examples, tasks, dataset, vocabulary, loss, training loop
src/genrec/baselines.py     popularity baselines
src/genrec/data_card.py     dataset statistics
src/genrec/pred_checks.py   invalid, empty and duplicate predictions
src/genrec/run_measured.py  run an unmodified script and record time and GPU memory
scripts/train_sft.py        the training command
tests/                      unit and parity tests
results/                    scoreboard, run report, per-step logs
```

## Reproduce

### Tests (CPU)

Requires [uv](https://docs.astral.sh/uv/).

```bash
make setup       # environment from uv.lock
make upstream    # MiniOneRec code and data at the pinned commit, into third_party/
make tokenizer   # Qwen2.5-0.5B tokenizer and config, no weights
make check       # lint, types, tests
```

A short end-to-end training run on a two-layer model, also on CPU:

```bash
uv run python scripts/train_sft.py --tiny --limit 64 --max-steps 3 \
    --micro-batch-size 4 --grad-accum 2 --output-dir checkpoints/dry_run
```

### Training and evaluation (GPU)

These are the settings of the reported runs, with paths adapted to this repository. On an RTX 4090 each training
run took about an hour and 14–15 GiB of GPU memory; each evaluation took six minutes.

```bash
make upstream
uv venv --python 3.11 .venv-gpu && source .venv-gpu/bin/activate
uv pip install -r requirements-gpu.txt \
    --extra-index-url https://download.pytorch.org/whl/cu124 --index-strategy unsafe-best-match
export PYTHONPATH=$PWD/src ROOT=$PWD
export CAT=Industrial_and_Scientific DATA=Industrial_and_Scientific_5_2016-10-2018-11
hf download Qwen/Qwen2.5-0.5B --revision 060db6499f32faf8b98477b0a26969ef7d8b9987 \
    --local-dir checkpoints/base

# 1. This repository
python scripts/train_sft.py --base-model checkpoints/base \
    --output-dir checkpoints/ours --report-dir results/new/ours

# 2. The reference
cd third_party/MiniOneRec
python sft.py --base_model $ROOT/checkpoints/base --batch_size 1024 --micro_batch_size 16 \
    --train_file data/Amazon/train/$DATA.csv --eval_file data/Amazon/valid/$DATA.csv \
    --output_dir $ROOT/checkpoints/reference --category $CAT --train_from_scratch False --seed 42 \
    --sid_index_path data/Amazon/index/$CAT.index.json \
    --item_meta_path data/Amazon/index/$CAT.item.json --freeze_LLM False

# 3. Evaluate and score; the reference checkpoint is checkpoints/reference/final_checkpoint
python evaluate.py --base_model $ROOT/checkpoints/ours --info_file data/Amazon/info/$DATA.txt \
    --category $CAT --test_data_path data/Amazon/test/$DATA.csv \
    --result_json_data $ROOT/results/new/ours/pred.json \
    --batch_size 4 --num_beams 50 --max_new_tokens 256 --length_penalty 0.0
python calc.py --path $ROOT/results/new/ours/pred.json --item_path data/Amazon/info/$DATA.txt
cd $ROOT && python -m genrec.pred_checks --pred results/new/ours/pred.json
```

## Limits

- One dataset, one model size and one training run per implementation, so there is no estimate of seed variance.
- The two runs saw the training data in a different order.
- The semantic IDs, the prompts, the evaluation script and the training recipe are MiniOneRec's.
- Reinforcement-learning post-training is not part of this release. GRPO is next.

## Credits and license

Built on [MiniOneRec](https://github.com/AkaliKong/MiniOneRec) at commit `5f4f733` (Kong et al., 2025,
[arXiv:2510.24431](https://arxiv.org/abs/2510.24431)). Its code and data are downloaded, not included here.

Developed with AI assistance (Claude Code). I wrote the core of the SFT code (example encoding, task construction,
loss, vocabulary extension, learning-rate schedule and optimizer step) with AI guidance and review. Most of the
surrounding code, including the epoch loop, data loading, scripts, tests and documentation, was AI-generated.

Apache License 2.0; see [LICENSE](LICENSE) and [NOTICE](NOTICE).
