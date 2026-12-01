# Data sources and licenses

Only sources that allow reuse without share-alike terms go into training, so the trained model can
be released under any license you choose.

| Source | Used for | License | In training? |
|---|---|---|---|
| FineWeb-2, Khmer subset | Real Khmer sentences (the target side) | ODC-By 1.0 | Yes |
| Google Khmer pronunciation lexicon | Pronunciations the typing generator spells from | CC BY 4.0 | Yes (derived spellings) |
| Samdei Type chat lexicon, places, English chat words | Human chat spellings, place names, English words | CC0 | Yes |
| `data/resources/brands.txt`, `chat_lexicon.jsonl` | Brand names, your own chat spellings | Yours | Yes |
| Your checked public comments (`data/real_chat/`) | Stage 3 and real-chat evaluation | Yours; de-identify first | Train split only |
| Samdei Type Bench | Locked test set | CC BY 4.0 | **Never** |

Deliberately not used:

- **Khmer Wikipedia**, **Samdei Type training pairs** and the **Akkhara dataset**: all CC BY-SA.
  Training on them would put share-alike terms on the model.
- **Samdei Type chat sentences** (CC BY 4.0) may be used as extra Khmer text for stages 2 and 3 if
  you credit them; they are optional and not downloaded by default.
- **Private chats** of any kind.

Benchmark hygiene: the generator drops every record whose Khmer equals a benchmark item
(`datagen/build.py`, `load_banned`), and the benchmark is never used to tune or to pick a checkpoint.
