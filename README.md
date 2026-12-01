# Saddavidhi

Convert romanized Khmer as people type it in chat ("Sing Khmer") into Khmer script, with small
neural models that train on a free Colab GPU and run on a CPU.

```
nh jg tv phsar cheamuoy bong ABA bank 😅   →   ខ្ញុំចង់ទៅផ្សារជាមួយបង ABA bank 😅
```

**Status: code complete and tested end to end on small data; no full-size model has been trained
yet.** The results table below only holds measured numbers. Rows for the models in this repository
are added when they are trained (`docs/TRAINING.md`).

## What is in here

| Part | What it does |
|---|---|
| **Data generator** (`saddavidhi.datagen`) | Real Khmer sentences on the target side; typing generated word by word on the source side (four typist personas, abbreviations, typos, glued and split words, mixed-in English, brands and places). Every record is word-aligned. |
| **Word-syllable model** (`neural/word_syllable.py`) | This project's architecture: a two-level encoder (letters of each word, then words of the whole message), a keep head that decides which words stay as typed, and a decoder that writes one Khmer cluster per step. About 7.1M parameters. |
| **Baseline model** (`neural/baseline.py`) | A flat character encoder-decoder in the shape of Samdei Type Mini, trained on the same records, so the comparison measures the architecture alone. About 7.1M parameters. |
| **Trainer** (`train/trainer.py`) | fp16, batches sized by characters, a checkpoint every 15 minutes, automatic resume after a Colab disconnect. |
| **Benchmark** (`bench.py`) | Samdei Type Bench scoring that matches the dataset card, with every output saved for re-scoring. |
| **Release path** (`gate.py`, `server.py`, `neural/export_onnx.py`) | int8 ONNX export, a release gate with a SHA-256 manifest, and a FastAPI server that refuses models that did not pass the gate. |

## Results on Samdei Type Bench

Outputs scored after `drop_commas`, as the dataset card does. CER: lower is better.

| System | CER (2,155) | Exact | CER (2,094) | Exact | English kept |
|---|---|---|---|---|---|
| Samdei Type Base v4.0 (published) | – | – | 0.036 | 42% | – |
| Samdei Type Mini v4.0 (published) | – | – | 0.045 | 34% | – |
| Akkhara-mini, 6-word pieces (published) | – | – | 0.061 | 26% | – |
| Samdei Type Base v1 (rerun here) | 0.040 | 41% | 0.040 | 39% | 92% |
| Samdei Type Mini v1 (rerun here) | 0.048 | 31% | 0.048 | 30% | 86% |
| SingKhmer v0.3, lexicon + trigram (old repository) | 0.159 | 9% | 0.159 | 8% | 70% |
| Saddavidhi baseline (this repository) | not trained yet | | | | |
| Saddavidhi word-syllable (this repository) | not trained yet | | | | |

"Published" rows are from the benchmark card (2026-11-29). "Rerun here" rows were produced with
`scripts/bench_samdei.py`; their outputs are in `reports/bench/`. Targets: below 0.061 first, then
towards 0.045. See `docs/BENCHMARK.md` for the protocol.

## Quick start

```bash
make setup            # install with all extras
make resources        # word lists and the benchmark (already included in the delivered folder)
make test             # 28 tests
make coverage         # feasibility check for the syllable decoder
make debug-data       # 20k records from the bundled sample of FineWeb-2
make debug-train      # 300 steps on CPU (about 10 minutes); MODEL=baseline_mini for the baseline
saddavidhi convert --checkpoint runs/debug_word_syllable_mini/best.pt "khnhom jong tov phsar ABA bank"
```

Real training runs on Colab: open `notebooks/train_colab.ipynb`.

## Repository layout

```
configs/            model, data-stage and training settings (YAML)
src/saddavidhi/
  khmer/            normalization, word segmentation, syllable clusters
  datagen/          resources, romanizer, noise, record generator, shard builder, LLM romanizer, coverage
  neural/           vocabularies, layers, both models, data pipeline, checkpoints, ONNX export and runtime
  train/            the training loop
  tokens.py         message tokenizer and output assembly (what passes through by rule)
  convert.py        Converter: checkpoint -> Khmer text with per-word confidence and alternatives
  bench.py          Samdei Type Bench; metrics.py, evaluate.py: scoring
  gate.py, server.py   release gate and web API
data/resources/     small word lists (CC0 and your own); data/external/: the locked benchmark
reports/bench/      one folder per scored system: summary.json + every output
notebooks/          Colab training notebook
docs/               ARCHITECTURE, DATA, TRAINING, BENCHMARK, MODEL_CARD
```

## Credits

Samdei Type (Mengsay Loem) for the benchmark, the CC0 word lists and the baseline design;
Google for the Khmer pronunciation lexicon; SIL Global for khnormal; FineWeb-2 for Khmer text.
See `NOTICE` and `DATA_LICENSE.md`. Code: MIT.
