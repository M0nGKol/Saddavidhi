# Model card (template: fill in when a model is released)

## Model
- **Name and version:**
- **Architecture:** word-syllable model, 7.1M parameters (`docs/ARCHITECTURE.md`)
- **Files:** `encoder.int8.onnx`, `decoder.int8.onnx`, `vocab.json`, `model_config.json`, `MANIFEST.json`

## Intended use
Converting romanized Khmer chat text to Khmer script, in a keyboard, a chat tool or as a
preprocessing step for search. English words, brands, numbers, emoji, URLs and @mentions are kept.

## Not intended for
Khmer to Latin conversion, official romanization of names, translation.

## Training data
Stages, sizes and sources from each `stats.json`; licenses in `DATA_LICENSE.md`.

## Results
Table from `saddavidhi bench table`, plus the real-chat test set.

## Limits
- Homophones that need wide context can be wrong; each word comes with alternatives.
- Rare words and names outside the pronunciation lexicon are weaker.
- Typing in the training data is mostly generated.

## Credits and license
See `NOTICE`. Benchmark: Samdei Type Bench (Mengsay Loem, 2026).
