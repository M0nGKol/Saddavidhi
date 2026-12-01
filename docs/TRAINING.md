# Training on Colab's free GPU

Open `notebooks/train_colab.ipynb` and run it top to bottom. This page explains what it does.

## Order

1. **Check the code on your laptop** (10 minutes, no GPU): `make debug-data && make debug-train`.
2. **Build stage-1 shards** on Google Drive (CPU only, about two hours for 6M records).
3. **Train the baseline** on stage 1. If its dev CER is poor, fix the data before anything else.
4. **Train the word-syllable model** on the same shards with the same number of steps.
5. **Stages 2 and 3** for the model you keep, each starting from the previous stage's `best.pt`.
6. **Benchmark once per finished model**, then export and release.

## Settings (`configs/train/colab_t4.yaml`)

| Setting | Value | Why |
|---|---|---|
| `amp` | fp16 | A T4 has no bf16 |
| `max_tokens` | 12,000 source characters per batch | Fits 16 GB with room to spare; raise it if memory allows |
| `lr`, `warmup` | 7e-4, 4,000 steps, cosine decay | Standard for a small Transformer |
| `save_minutes` | 15 | A disconnect loses at most 15 minutes |
| `eval_every` | 5,000 steps on 1,000 dev records | `best.pt` is chosen by dev CER, never by the benchmark |

## Resuming

`last.pt` holds the weights, optimizer, scaler and step. Running the same command again continues
from it. `init_from` is only used when `last.pt` does not exist yet.

## What to watch

- **Dev CER** in `metrics.jsonl` should fall quickly in the first few thousand steps.
- **`keep_accuracy`** should be above 0.98 early; if not, check the English and brand lists.
- **`latin_left`** counts typed words that came out unconverted. It should approach zero.

## What is verified so far

On CPU, 300 steps on 19k records (`make debug-train`, about 10 minutes): the word-syllable model
reaches 19% dev CER and already converts simple sentences and keeps `ABA bank`. This only shows
that the pipeline learns. It is not a result.

The baseline needs far more than 300 steps before it produces anything useful, which is normal for
a character encoder-decoder; judge it only after a real run.
