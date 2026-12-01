# Common steps. Run `make help` to list them.
PY ?= python
MODEL ?= word_syllable_mini
RUN ?= runs/$(MODEL)_stage1
SYSTEM ?= Saddavidhi $(MODEL)
VERSION ?=

.PHONY: help setup test lint resources corpus coverage debug-data debug-train data-stage1 data-stage2 data-stage3 train bench table export gate serve

help:
	@grep -E '^[a-z0-9-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-14s %s\n", $$1, $$2}'

setup: ## Install the package with every extra
	$(PY) -m pip install -e ".[datagen,train,serve,export,dev]"

test: ## Run the unit tests
	$(PY) -m pytest -q

lint: ## Lint the code
	ruff check src tests

resources: ## Download the word lists and the benchmark (all permissively licensed, see DATA_LICENSE.md)
	mkdir -p data/raw data/resources data/external/samdei-type-bench
	curl -L -o data/raw/google_km_lexicon.tsv https://raw.githubusercontent.com/google/language-resources/master/km/data/lexicon.tsv
	for f in chat_lexicon english_chat_words places; do \
	  curl -L -o data/resources/samdei_$$f.jsonl https://huggingface.co/datasets/samdei/samdei-type-resources/resolve/main/lexicons/$$f.jsonl; done
	curl -L -o data/external/samdei-type-bench/test.jsonl https://huggingface.co/datasets/samdei/samdei-type-bench/resolve/main/data/test.jsonl

corpus: ## Stream Khmer FineWeb-2 text into data/raw/fineweb2_km.txt (DOCS=50000)
	saddavidhi download --docs $(or $(DOCS),50000)

coverage: ## Feasibility check: how much Khmer text the syllable slots cover
	saddavidhi coverage --input data/raw/fineweb2_km_sample.parquet

debug-data: ## A small dataset for a CPU test run
	saddavidhi generate --config configs/data/debug.yaml

debug-train: ## 300 steps on CPU to check the code end to end (MODEL=baseline_mini for the baseline)
	saddavidhi train --config configs/model/$(MODEL).yaml configs/train/local_cpu_debug.yaml --set train.out_dir=runs/debug_$(MODEL)

data-stage1: ## Stage-1 shards (rule-generated typing)
	saddavidhi generate --config configs/data/stage1_pretrain.yaml

data-stage2: ## Stage-2 shards (chat-like typing)
	saddavidhi generate --config configs/data/stage2_chat.yaml

data-stage3: ## Stage-3 shards (casual register)
	saddavidhi generate --config configs/data/stage3_casual.yaml

train: ## Train or resume (MODEL=word_syllable_mini|baseline_mini, on Colab use notebooks/train_colab.ipynb)
	saddavidhi train --config configs/model/$(MODEL).yaml configs/train/colab_t4.yaml

bench: ## Score a checkpoint on Samdei Type Bench (RUN=runs/..., SYSTEM="name in the table")
	saddavidhi bench run --checkpoint $(RUN)/best.pt --system "$(SYSTEM)" --out reports/bench/$(notdir $(RUN))

table: ## Print the results table from every saved benchmark run
	saddavidhi bench table reports/bench/*/summary.json

export: ## Export the checkpoint to int8 ONNX next to it
	saddavidhi export --checkpoint $(RUN)/best.pt --out $(RUN)

gate: ## Release a model only if it is not worse than the last one (VERSION=v1.0 RUN=runs/...)
	@if [ -z "$(VERSION)" ]; then echo "Name the release: make gate VERSION=v1.0 RUN=runs/..."; exit 1; fi
	saddavidhi gate --checkpoint $(RUN)/best.pt --summary reports/bench/$(notdir $(RUN))/summary.json --version $(VERSION)

serve: ## Run the web API on http://127.0.0.1:8000 with the released model
	SADDAVIDHI_MODEL_DIR=models/release saddavidhi serve
