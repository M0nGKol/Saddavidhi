# Architecture

Two models are trained on exactly the same records. The baseline is the design every published
neural system for this task uses. The word-syllable model is built around three facts about typed
Khmer that the baseline ignores.

| Fact | Baseline | Word-syllable model |
|---|---|---|
| Typed text already has word boundaries | Reads raw characters of an 8-word piece | Encodes each word, then the words of the whole message |
| Each word is either converted or kept (English, brands) | Learns to copy letters | A classifier decides; a kept word is copied, never respelled |
| Khmer is written in regular clusters | Writes one character per step | Writes one cluster per step: base, subscripts, vowel, signs |

## Word-syllable model (`neural/word_syllable.py`)

```
typed words            nh        jg        tv        ABA
                        │         │         │         │
character encoder   ┌───┴─────────┴─────────┴─────────┴───┐   3 layers, shared by all words
(letters of a word) └───┬─────────┬─────────┬─────────┬───┘   + capitalization embedding
word encoder        ┌───┴─────────┴─────────┴─────────┴───┐   3 layers over the whole message
(words of message)  └───┬─────────┬─────────┬─────────┬───┘
keep head             convert   convert   convert    KEEP      linear, 2 classes
syllable decoder       ខ្ញុំ      ច · ង់     ទៅ        –        2 layers, each word decoded on its own,
                                                               all words in parallel
```

- **Input per word:** lower-cased letters (`a-z` and `'`), at most 28, plus one of three case classes
  (lower, Title, UPPER). Case is a strong hint for brands.
- **Decoder memory of a word:** its word-context vector followed by its letter states, each with the
  context added. The decoder of one word never looks at other words' letters, only at their summary.
- **A decoder step** predicts the base character from the hidden state, then the other three slots
  from the hidden state plus the embedding of the chosen base, so the slots agree with the base.
- **Raw fallback.** A cluster whose slots are not in the vocabulary, or anything that is not a
  regular cluster, is written as plain characters through the base slot. Nothing is unrepresentable.
- **Glued and split words** need no special case: a glued word's target is several Khmer words; the
  second half of a split word has an empty target.
- **Size:** 7.10M parameters with d=256, 4 heads, FFN 1024.

Measured on 30,000 sentences of FineWeb-2 (`make coverage`): 99.998% of clusters factor into the
four slots, and a word takes 2.5 decoder steps on average instead of 4.9 characters (48% fewer).

### What it gives up

Words are decoded independently, so the model has no target-side language model: choosing between
homophones (ដើរ / ដែរ for `der`) relies on the typed context from the word encoder alone. If the
ablations show this hurts, the fix is a reranking pass over the per-word alternatives, which
`Converter` already returns.

## Baseline (`neural/baseline.py`)

A pre-LN Transformer with 6 encoder and 2 decoder layers, d=256, 4 heads, FFN 1024 (7.11M
parameters): the shape of Samdei Type Mini. It reads the piece character by character and writes
Khmer plus copied text character by character. Messages are decoded in pieces of at most 8 words.

Its decoder here has no key-value cache, so it is slow on CPU. Compare **accuracy** with it, not
speed, until both models have caches.

## Ablations

Each switch in `ModelConfig` removes one idea. Train each variant on the same shards for the same
number of steps and fill in `docs/BENCHMARK.md`.

| Run | Setting | Question |
|---|---|---|
| A | `model.kind=baseline` | The reference |
| B | word-syllable, all on | The full design |
| C | `model.word_context=false` | Does message-level context help? |
| D | `model.factored=false` | Do syllable steps beat character steps (accuracy, speed)? |
| E | `model.keep_head=false` | Is a keep classifier better than a keep symbol in the decoder? |

```bash
saddavidhi train --config configs/model/word_syllable_mini.yaml configs/train/colab_t4.yaml \
  --set model.factored=false train.out_dir=/content/drive/MyDrive/saddavidhi/runs/ablation_D
```

## Inference pipeline (`convert.py`, `tokens.py`)

1. **Tokenize.** Only alphabetic words go to the model. Numbers, emoji, URLs, @mentions,
   punctuation and text already in Khmer pass through by rule.
2. **Encode** the words of the message (chunks of 64 words for very long messages).
3. **Keep or convert** each word (threshold 0.5 on the keep probability).
4. **Decode** the convert words in parallel with beam search (default 4); the other beams become
   the alternatives shown to the user.
5. **Assemble.** Khmer words are joined without spaces, kept text gets a space on each side, a
   comma becomes a space, and no ។ is added.
