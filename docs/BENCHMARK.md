# Benchmark protocol

## Test sets

| Set | Items | Role |
|---|---|---|
| Samdei Type Bench (CC BY 4.0) | 2,155 | Shared, locked test set |
| The 2,094-item subset | 2,094 | Same set without 61 items that leaked into Samdei's own training data; the card reports the Samdei models on it |
| `data/real_chat/test.jsonl` | yours | Real public comments, checked by hand |

Saddavidhi is not trained on Samdei data, so both benchmark columns are valid for it. Report both.

## Rules

1. The benchmark is never used for training, for tuning or for choosing a checkpoint. Use the dev
   set for all of those.
2. Do not add benchmark words to the word lists. Fix errors with general mechanisms, then score.
3. Score a model once when it is finished. Keep every output: `reports/bench/<run>/hyps.jsonl`.
4. Scoring matches the dataset card: main `latin` against main `khmer`, after `drop_commas`, on
   the canonical form (khnormal, no spaces, lower case, coeng-DA = coeng-TA, ឲ = ឱ).

## Commands

```bash
saddavidhi bench run --checkpoint runs/x/best.pt --system "Saddavidhi word-syllable, stage 3" --out reports/bench/ws-stage3
python scripts/bench_samdei.py samdei-type-mini "Samdei Type Mini v4.0"      # needs: pip install "samdei-type[deploy]"
saddavidhi bench score --hyps other/hyps.jsonl --system "Another system"       # any JSONL of {"id", "hyp"}
saddavidhi bench table reports/bench/*/summary.json
```

## Columns

- **CER / Exact**: character error rate and share of messages exactly right.
- **English kept**: of the Latin words the target keeps (English, brands), the share the output keeps.
- **Latin left**: Latin words in the output that the target does not keep. For a lexicon system
  this counts typed words left unconverted; for a neural system it also counts loanwords it kept
  in English where the target spells them in Khmer.

## Measured so far

| System | CER (2,155) | Exact | CER (2,094) | Exact | English kept | Latin left |
|---|---|---|---|---|---|---|
| Samdei Type Base v1 (rerun) | 0.040 | 41% | 0.040 | 39% | 92% | 225 |
| Samdei Type Mini v1 (rerun) | 0.048 | 31% | 0.048 | 30% | 86% | 198 |
| SingKhmer v0.3 (lexicon + trigram, old repository) | 0.159 | 9% | 0.159 | 8% | 70% | 1253 |

Still to run with this harness: Samdei Type v4.0 (the reruns above used the v1 models), Akkhara-mini
and khmer-engine.

## Ablation table (fill in after training)

| Run | Model | Dev CER | Bench CER (2,155) | Exact | English kept | Steps per word | ms per message (CPU) |
|---|---|---|---|---|---|---|---|
| A | Baseline | | | | | – | |
| B | Word-syllable | | | | | | |
| C | B without word context | | | | | | |
| D | B with character steps | | | | | | |
| E | B without keep head | | | | | | |
