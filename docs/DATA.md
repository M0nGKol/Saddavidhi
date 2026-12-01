# Training data

## Principle

The Khmer side is always real text. Only the typing is generated, and it comes from several
sources so the model does not learn one generator's habits.

## Record format

One JSON object per line, in gzip shards:

```json
{"w": [["nh", "ខ្ញុំ", 0], ["jg", "ចង់", 0], ["tov", "ទៅ", 0], ["ABA", "", 1], ["5,000$", "", 2]], "src": "rule", "p": "lazy"}
```

Each word is `[typed, khmer, tag]`:

| Tag | Meaning | Example |
|---|---|---|
| 0 convert | The model writes `khmer` | `["jg", "ចង់", 0]` |
| 1 keep | The model must keep the word as typed | `["ABA", "", 1]` |
| 2 pass | Handled by rule, never shown to the word-syllable model | `["5,000$", "", 2]` |

Glued words carry several Khmer words (`["nhjg", "ខ្ញុំចង់", 0]`). A split word carries its Khmer on the
first part (`["or", "អរគុណ", 0], ["kun", "", 0]`).

## How typing is generated (`datagen/`)

1. **Segment** a real sentence into words (khmer-nltk).
2. **Sample a typist**: formal 8%, careful 32%, mixed 40%, lazy 20% in stage 1. A typist keeps its
   habits within a message (if it writes ជ as `j` once, it mostly keeps doing so).
3. **Spell each word** (`romanizer.py`):
   - a human chat spelling when the word has one (`knhom`, `nh`, `tv`), else
   - its pronunciation from Google's lexicon, spelled sound by sound from weighted tables, with
     three spelling-aware rules: final ស typed `s`, silent final រ often typed, aspirated first
     letter often typed with `h`.
4. **Chat habits** (`noise.py`): abbreviations (consonant skeleton, dropped vowels, first + last
   letter…), typos, stretched last letters. A reserved shortcut such as `nh` is never generated for
   another word.
5. **Mix in** English chat words, brand names (keep) and place names (convert to Khmer).
6. **Glue and split** words.
7. **Drop** any record whose Khmer equals a benchmark item.

Words without a known pronunciation are not guessed: spans are cut around them. On the FineWeb-2
sample, 96.5% of tokens are covered. To raise this, plug a rule-based romanizer into
`Typist.pronunciation` (the one in the old repository is a good start).

## Stages

| Stage | Config | Content | Target size |
|---|---|---|---|
| 1 pretrain | `configs/data/stage1_pretrain.yaml` | Rule typing over web text, all personas | 5–10M records |
| 2 chat | `configs/data/stage2_chat.yaml` + `saddavidhi llm-romanize` | Lazier typists, more shortcuts and English, plus LLM spellings | ~0.8M + LLM records |
| 3 casual | `configs/data/stage3_casual.yaml` + `data/real_chat/train.jsonl.gz` | Stretched letters, heavy shortcuts, your checked real comments | ~0.3M + real |

Generation speed: about 1,100 records per second on two CPU cores.

## LLM spellings (`datagen/llm_romanize.py`)

A local model (Ollama) types real sentences word by word and answers in JSON, so the alignment
comes back with the answer. An answer is kept only if the word count matches, spellings are plain
letters, and each spelling is plausibly close to a rule or chat spelling of its word. The command
prints how many answers were rejected and why.

```bash
saddavidhi llm-romanize --input data/raw/chat_sentences.txt --out data/shards/stage2/shard-llm.jsonl.gz --model gemma3:12b
```

## Known limits of the generator

- The sound-to-letter tables were written by hand from common chat spellings. They are a starting
  point: compare generated spellings with real comments and adjust the weights in `romanizer.py`.
- Rare words and names outside the lexicon are under-represented (see coverage above).
- Synthetic typing is not real typing. The checked real comments in stage 3 matter more than
  another million generated records.
