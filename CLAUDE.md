# Saddavidhi (saddavidhi-neural)

Converts romanized Khmer chat text ("Sing Khmer") into Khmer script with small neural models
(about 7M parameters) that train on Colab's free T4 GPU and serve on CPU.

`nh jg tv phsar ABA bank 😅` → `ខ្ញុំចង់ទៅផ្សារ ABA bank 😅`

Owner: Chan Ekmongkol (GitHub `M0nGKol`). Solo project, MIT license, meant to be portfolio and
research quality.

## Current state

- All code is written and tested on CPU with small data. **No full-size model is trained yet.**
- **Never run on a GPU so far.** The fp16 (`torch.autocast`) path in `train/trainer.py` is untested.
  Suspect it first when a Colab run fails.
- The sound-to-letter tables in `datagen/romanizer.py` were hand-written and still need review by
  a native speaker.
- `datagen/llm_romanize.py` was tested with fake answers only, never against a real Ollama server.
- The web UI, feedback store and the v0.3 n-gram converter live in the old repository
  (`~/Downloads/singkhmer`). They are not ported here; v0.3 is only a row in the results table.

## Commands

```bash
make setup         # pip install -e ".[datagen,train,serve,export,dev]"
make test          # pytest, 28 tests, about 10 s; run from the repository root
make lint          # ruff check src tests (line length 120)
make resources     # download Google lexicon, Samdei CC0 lists and the benchmark
make coverage      # syllable-slot coverage on the bundled FineWeb-2 sample
make debug-data    # 20k records into data/shards/debug
make debug-train   # 300 CPU steps, about 10 min; MODEL=baseline_mini for the baseline
make bench RUN=runs/x SYSTEM="name"     # Samdei Type Bench for runs/x/best.pt
make export RUN=runs/x                  # int8 ONNX next to the checkpoint
make gate VERSION=v1.0 RUN=runs/x       # release only if not worse than the last release
```

CLI: `saddavidhi <download|coverage|generate|llm-romanize|train|evaluate|convert|bench|export|gate|serve>`.
Config overrides go after `--set`, for example:
`saddavidhi train --config configs/model/word_syllable_mini.yaml configs/train/local_cpu_debug.yaml --set train.lr=3e-4 model.factored=false`

Always run tests and commands from the repository root: configs and data paths are relative.

## Architecture in one page

Two models are trained on the same records, so their difference measures the architecture.

**Word-syllable model** (`neural/word_syllable.py`, the project's own design, 7.10M parameters):

1. Character encoder reads each typed word separately (shared weights, plus a case embedding).
2. Word encoder reads the word vectors of the whole message.
3. Keep head classifies each word: CONVERT or KEEP (English, brands).
4. Syllable decoder writes each convert word on its own, one Khmer cluster per step. A step has four
   slots `(base, sub, vowel, mark)`; the last three are predicted conditioned on the chosen base.
   All words decode in parallel.

**Baseline** (`neural/baseline.py`, 7.11M parameters): flat character encoder-decoder in the shape of
Samdei Type Mini (6 encoder / 2 decoder layers, d=256). Decodes pieces of at most 8 words. It has no
KV cache, so compare accuracy with it, not speed.

Ablation switches in `ModelConfig`: `word_context`, `factored`, `keep_head`.

## Data flow

```
real Khmer sentence → khmer-nltk segment → Typist spells each word → noise, glue/split, keep insertion
  → record {"w": [[typed, khmer, tag], ...]} → gzip shards → ShardBatches → model.loss
```

Inference: `tokens.tokenize` → model sees only alphabetic words → keep or convert → `tokens.assemble`.

## Invariants (do not break these)

- **Record format.** Each word is `[typed, khmer, tag]` with tag `0 CONVERT`, `1 KEEP`, `2 PASS`
  (constants in `tokens.py`). KEEP and PASS words have `khmer == ""`. A glued word carries several
  Khmer words; the second half of a split word is CONVERT with `khmer == ""`.
- **Special ids** (`neural/vocab.py`): `PAD=0, BOS=1, EOS=2, UNK=3, KEEP_SYMBOL=4`, real symbols start
  at 5. Index 0 of the `sub`, `vowel` and `mark` vocabularies is the empty string.
- **Syllable round trip.** `"".join(s.text() for s in factor_word(w)) == w` for any string.
  `factor_cluster` returns `None` when the slots cannot rebuild the cluster exactly, and the caller
  falls back to one raw step per character. `SyllableVocab.decode(encode(w)) == w` always.
- **Scoring equals the benchmark card.** `khmer/normalize.py` (`normalize_khmer`, `canon`,
  `drop_commas`) and `metrics.score` must stay identical to Samdei Type's rules, or published
  numbers stop being comparable. Do not "improve" them.
- **The benchmark is locked.** `data/external/samdei-type-bench/test.jsonl` is never used for
  training, tuning or choosing a checkpoint, and its words are never added to word lists. Use
  `dev.jsonl` for decisions. The generator drops records equal to a benchmark item (`load_banned`).
- **Data licensing.** No CC BY-SA sources in training (Khmer Wikipedia, Samdei training pairs, the
  Akkhara dataset) and no private chats. See `DATA_LICENSE.md`.
- **Checkpoints are self-contained**: weights, `model_config` and the syllable vocabulary. Saves are
  atomic (`.tmp` then `os.replace`). `out_dir/last.pt` always wins over `train.init_from`.
- **The server only serves gated models**: files must match `MANIFEST.json` from `saddavidhi gate`.
  Set `SADDAVIDHI_REQUIRE_MANIFEST=0` only for local development.
- `khmer/khnormal.py` is vendored from SIL (MIT). Do not edit or reformat it.

## Where things are

| Path                                                  | Role                                                                                                                                                                                                |
| ----------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `src/saddavidhi/khmer/`                                | `normalize.py`, `syllables.py` (clusters and slots), `segment.py` (khmer-nltk)                                                                                                                      |
| `src/saddavidhi/tokens.py`                             | Message tokenizer, tags, output assembly                                                                                                                                                            |
| `src/saddavidhi/datagen/`                              | `resources.py`, `romanizer.py` (Typist, personas, sound tables), `noise.py`, `generate.py` (one record), `build.py` (shards, dev split, leak check), `llm_romanize.py`, `coverage.py`, `sources.py` |
| `src/saddavidhi/neural/`                               | `vocab.py`, `layers.py`, `word_syllable.py`, `baseline.py`, `data.py` (featurize, collate, `ShardBatches`), `checkpoint.py`, `export_onnx.py`, `infer_onnx.py`                                      |
| `src/saddavidhi/train/trainer.py`                      | Training loop, LR schedule, resume, dev evaluation                                                                                                                                                  |
| `src/saddavidhi/convert.py`                            | `Converter`: checkpoint → text with per-word confidence and alternatives                                                                                                                            |
| `src/saddavidhi/results.py`                            | `Word`, `Conversion`, `build_conversion` (torch-free, shared with ONNX)                                                                                                                             |
| `src/saddavidhi/bench.py`, `metrics.py`, `evaluate.py` | Benchmark, scoring, dev evaluation                                                                                                                                                                  |
| `src/saddavidhi/gate.py`, `server.py`                  | Release gate and FastAPI app                                                                                                                                                                        |
| `src/saddavidhi/config.py`                             | `ModelConfig`, `TrainConfig`, YAML loading, `--set` overrides                                                                                                                                       |
| `configs/`                                            | `model/`, `data/` (generation stages), `train/`                                                                                                                                                     |
| `docs/`                                               | ARCHITECTURE, DATA, TRAINING, BENCHMARK, MODEL_CARD                                                                                                                                                 |

## Tensor shapes (word-syllable model)

A batch from `collate_words`, with `N` = all words in the batch and `M` = convert words:

- `chars [N, L]`, `case [N]`, `keep [N]`, `msg [N]` (message index), `pos [N]` (position in message)
- `convert [M]` indices into `N`; `steps [M, T, 4]` laid out as `BOS, s1..sn, EOS, PAD...`
- `encode(...)` → `memory [N, 1+L, D]` (word context first, then letters), `memory_pad [N, 1+L]`
  (True = padding), `keep_logits [N, 2]`
- `generate(...)` → `steps [M, K, T, 4]` best beam first, and normalized log-probabilities `[M, K]`

Padding masks are always `True = padding`. Attention masks passed to
`F.scaled_dot_product_attention` are `True = attend`.

## Debugging guide

| Symptom                                                 | Look at                                                                                                                                                            |
| ------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `FileNotFoundError: no shards match`                    | `train.shards` globs in the training config; run `make debug-data` or check the Drive path                                                                         |
| `KeyError: unknown config key`                          | A typo in YAML or in `--set`; keys must exist in `config.py` dataclasses                                                                                           |
| Lexicon or resource file missing; datagen tests skipped | `make resources`                                                                                                                                                   |
| `ImportError` for khmer-nltk, pyarrow, datasets         | `pip install -e ".[datagen]"`                                                                                                                                      |
| Loss is NaN or `inf` on GPU only                        | fp16 path: try `--set train.amp=false`; losses must be computed on `.float()` logits (`layers.smoothed_ce`)                                                        |
| CUDA out of memory                                      | Lower `train.max_tokens` (12,000 by default)                                                                                                                       |
| Training restarts from step 0 after a disconnect        | `train.out_dir` changed or is not on Drive; `last.pt` must be in it                                                                                                |
| Size mismatch when loading a checkpoint                 | The model config or syllable vocabulary differs; stage 2 and 3 must reuse the vocabulary stored in the stage-1 checkpoint (done automatically through `init_from`) |
| Dev CER stuck near 1.0 for the baseline early on        | Normal before a few thousand steps                                                                                                                                 |
| Words come out in Latin letters (`latin_left` high)     | Keep head too eager: check `keep_accuracy`, the English and brand lists, `keep_threshold`                                                                          |
| Output has broken Khmer clusters                        | `khmer/syllables.py` slot order in `Syllable.text()`; run `tests/test_khmer.py`                                                                                    |
| Benchmark score differs from the card                   | Something changed in `canon`, `drop_commas` or `metrics.score`                                                                                                     |
| ONNX output differs from PyTorch                        | Compare fp32 first (`OnnxConverter(dir, int8=False)`), with `Converter(beam=1)`: ONNX is greedy only. int8 changes some outputs; re-score after quantizing         |
| ONNX export fails                                       | `export_onnx.py` uses the legacy exporter (`dynamo=False`, opset 17) and supports only `word_syllable`                                                             |
| Server refuses to start                                 | `MANIFEST.json` missing or a file hash mismatch: rerun `saddavidhi gate`                                                                                            |
| Generator is slow                                       | Segmentation dominates; raise `workers` in the data config (about 1,100 records/s on 2 cores)                                                                      |

## Conventions

- Python 3.10+, type hints, `from __future__ import annotations`, small modules with a docstring
  that says why the module exists.
- ruff with line length 120; `make lint` must pass. Do not lint or edit `khnormal.py`.
- Keep heavy imports (torch, khmer-nltk, onnxruntime, fastapi) out of modules that do not need
  them: `tokens.py`, `results.py`, `neural/vocab.py` and `neural/infer_onnx.py` must stay torch-free.
- Every behaviour change needs a test. Model tests overfit one tiny batch, then decode it.
- New data sources must be added to `DATA_LICENSE.md` and `NOTICE` before use.
- Report only measured numbers in `README.md` and `docs/BENCHMARK.md`, with the item set
  (2,155 or 2,094) stated. Smoke-run numbers are not results.

## Working rules for Claude

- Run `make test` and `make lint` after any change, and say plainly if something was not run.
- Do not train full models locally; training happens on Colab through `notebooks/train_colab.ipynb`.
  Use `configs/train/local_cpu_debug.yaml` for quick checks.
- Never read, print or tune on benchmark items to fix a specific error. Fix the general mechanism.
- Do not commit files under `data/raw`, `data/shards`, `runs/`, or any `.pt` / `.onnx` file.
- Ask before changing the record format, special ids, scoring rules or the checkpoint layout:
  existing shards, checkpoints and published numbers depend on them.
- Commit or push only when asked.

## Targets

On Samdei Type Bench: below 0.061 CER (Akkhara-mini) first, then towards 0.045 (Samdei Type Mini
v4.0), with at least 90% of English and brand words kept. Reference rows measured with this
harness: Samdei Type Base v1 0.040, Mini v1 0.048, SingKhmer v0.3 0.159 (all on 2,155 items).
