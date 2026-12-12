.PHONY: setup upstream tokenizer check lint test format

UPSTREAM_URL := https://github.com/AkaliKong/MiniOneRec.git
UPSTREAM_COMMIT := 5f4f733cfda387f7f6f8f158db0d300eed9471c6
UPSTREAM_DIR := third_party/MiniOneRec

setup:
	uv sync

# Reference code and data at the pinned commit (about 50 MB).
upstream:
	git init -q $(UPSTREAM_DIR)
	git -C $(UPSTREAM_DIR) fetch -q --depth 1 $(UPSTREAM_URL) $(UPSTREAM_COMMIT)
	git -C $(UPSTREAM_DIR) checkout -q FETCH_HEAD

# Tokenizer and config only; the tests never download weights.
tokenizer:
	uv run python -c "from transformers import AutoConfig, AutoTokenizer as T; \
	n = 'Qwen/Qwen2.5-0.5B'; AutoConfig.from_pretrained(n); T.from_pretrained(n)"

check: lint test

lint:
	uv run ruff check src tests scripts
	uv run ruff format --check src tests scripts
	uv run mypy src scripts

test:
	uv run pytest -ra

format:
	uv run ruff format src tests scripts
	uv run ruff check --fix src tests scripts
