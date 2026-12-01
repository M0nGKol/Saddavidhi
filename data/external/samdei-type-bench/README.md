---
pretty_name: Samdei Type Bench
license: cc-by-4.0
language:
- km
task_categories:
- translation
tags:
- transliteration
- romanization
- romanized-khmer
- khmer
- benchmark
- evaluation
size_categories:
- 1K<n<10K
multilinguality: monolingual
source_datasets:
- original
annotations_creators:
- expert-generated
- machine-generated
language_creators:
- expert-generated
- machine-generated
configs:
- config_name: default
  data_files:
  - split: test
    path: data/test.jsonl
---

# Samdei Type Bench

Samdei Type Bench is a test set for converting **romanized Khmer**, as people type it in chat, into **Khmer script**. It has **2,155 items**: everyday messages and words, each with a romanized input and its full Khmer target, checked by native speakers.

Part of the romanizations (192 items) were **typed blind**: reviewers typed the message the way they would in a chat, without seeing any romanization draft. This keeps the set from favoring systems trained on generated romanizations.

It is the test set of the [Samdei Type technical report](https://github.com/Samdei-Labs/samdei-type/blob/main/paper/samdei-type.pdf). No Samdei Type model was trained on it, and their checkpoints and rerank weights were picked on other sets. The models and their results are introduced in the release article, [Samdei Type: open models that turn romanized Khmer into Khmer script](https://huggingface.co/blog/mengsay/samdei-type).

```
{"id": "sb-0001",
 "latin": "knea terb tae merl reung kore chob muoy reung teat, yom laeng herm phnek",
 "khmer": "គ្នាទើបតែមើលរឿងកូរ៉េចប់មួយរឿងទៀត យំឡើងហើមភ្នែក",
 "latin_variants": ["knear terb tae meul roeung kore chob muay roeung tiet, yom laeng herm phnek", "…"],
 "khmer_variants": [],
 "context": []}
```

## Fields

| Field | Type | Content |
|---|---|---|
| `id` | string | `sb-0001` … `sb-2155` |
| `latin` | string | the main romanized input; this is what systems are scored on |
| `khmer` | string | the main Khmer-script target; English words and digits stay as typed |
| `latin_variants` | list of strings | further accepted romanizations of the same message (may be empty) |
| `khmer_variants` | list of strings | further accepted Khmer spellings (rarely used) |
| `context` | list of `{speaker, text}` | for last-message items, the earlier turns of the chat in Khmer script; empty otherwise |

## What is in it

**Content.** Everyday messages written for designed scenes:
- polite requests to a bank, a clinic, a landlord, a teacher or a shop;
- announcements;
- casual chat between friends, partners, family members, and buyers and sellers, including teasing and spoken-register words.

A small part are single words (55) and last messages of short chats (37).

**Inputs.**
- Median length 81 characters (90th percentile 132, maximum 240).
- 584 contain digits, and many contain English words, which a system must copy through.
- Abbreviations appear where a person would use them (`tv` for ទៅ); the target is always the full Khmer.

| Input length (characters) | ≤40 | 41–80 | 81–132 | >132 |
|---|---|---|---|---|
| Items | 227 | 848 | 870 | 210 |

## How it was made

Every item starts from a designed scene, and every Khmer message was checked by a native speaker. The romanized side comes from one of two procedures:

- **Audited drafts (most items).** An LLM drafted Khmer messages and their romanizations for each scene, and people audited both. Most of these items keep two further romanizations as accepted variants.
- **Blind typing (192 items).**
  - Gemma 4 drafted Khmer messages, short dialogues and words across scenes and levels.
  - In a form, reviewers confirmed the Khmer, fixed it, or wrote their own message for the same situation when the draft made no sense.
  - They then typed the message as they would in a chat, without seeing any romanization draft.
  - A second reviewer answered 30 of these items. Their typing is kept as a variant input when both agreed on the Khmer, and their spelling fixes are kept as variant targets.

**Leak checks.**
- Items whose Khmer equals a training target of the Samdei Type models (ignoring spaces and sentence-final punctuation) were removed. Single words were exempt, since common words are in any training data.
- **Correction (2026-11-29).** A later, stricter check (also matching the variant targets, the chat context and punctuation differences) found 61 items whose Khmer still occurs as a target in the generated training data of the Samdei Type models: all 55 word items and 6 short messages of 2 to 6 words. Earlier versions of this card and of the paper said that no message equals a training target; that was wrong. The Samdei Type scores below leave these items out (list under "How to use"); with them, each Samdei Type CER changes by at most 0.0001.
- Items that reviewers skipped were removed.
- Every item is on the banned list of the Samdei Type data generator, so data made later cannot contain it.

**Conventions.**
- English words, brand names and digits stay as typed. Khmer place and festival names (Phnom Penh, Siem Reap, Bon Om Touk, …) are written in Khmer script, even when the input spells them the usual Latin way.
- Several Khmer spellings can be accepted per item.
- Targets often end with ។ and separate clauses with a space, as written Khmer does; a system that keeps a Latin comma there is counted wrong.

## How to use

```python
from datasets import load_dataset
from samdei_type.evaluation import score      # pip install samdei-type

ds = load_dataset("samdei/samdei-type-bench", split="test")
hyps = [my_system(x["latin"]) for x in ds]
print(score(hyps, [x["khmer"] for x in ds]))   # {'cer': ..., 'exact': ..., 'n': 2155}
```

**Metric.** Report character error rate (CER) and exact match on each item's main `latin` input against its main `khmer` target, after this normalization:
- Unicode Khmer normalization with SIL `khnormal`;
- spaces removed;
- lowercase;
- coeng-DA (U+17D2 U+178A) merged with coeng-TA (U+17D2 U+178F), which render the same;
- the independent vowels ឲ (U+17B2) and ឱ (U+17B1) merged, since both spellings of ឲ្យ / ឱ្យ are standard.

CER is the total edit distance divided by the total target length over all items. The variant fields are there for further analyses; the scores below do not use them.

The items come from several procedures and annotators (see "How it was made"). Report scores on the whole set, or, for a system trained on the Samdei Type training data, on the 2,094 items without these 61, as we do for the Samdei Type models since v4.0:

<details>
<summary>The 61 items whose Khmer occurs in the Samdei Type training data</summary>

```python
excluded = set("""
sb-0056 sb-0063 sb-0069 sb-0088 sb-0114 sb-0146 sb-0180 sb-0221 sb-0249 sb-0300
sb-0320 sb-0455 sb-0459 sb-0461 sb-0513 sb-0525 sb-0539 sb-0562 sb-0596 sb-0612
sb-0710 sb-0755 sb-0770 sb-0795 sb-0853 sb-0858 sb-0885 sb-0912 sb-0941 sb-0948
sb-1038 sb-1068 sb-1189 sb-1193 sb-1202 sb-1230 sb-1292 sb-1330 sb-1355 sb-1400
sb-1403 sb-1415 sb-1461 sb-1524 sb-1558 sb-1592 sb-1620 sb-1692 sb-1770 sb-1800
sb-1845 sb-1847 sb-1852 sb-1873 sb-1896 sb-1914 sb-1946 sb-1965 sb-2019 sb-2033
sb-2120
""".split())
ds = ds.filter(lambda x: x["id"] not in excluded)   # 2,094 items
```
</details>

## Results

On the 2,094 items without the 61 above. The paper reports Samdei Type v0.1 on all 2,155 items (Mini 0.058, Base 0.052).

- **Samdei Type models:** beam 5, reranked, inputs decoded in pieces of at most eight words. Since v1 a comma of the input is written as a space, as Khmer does (a comma between digits stays).
- **Akkhara-mini:** its shipped int8 ONNX with beam 5, on the whole input and in six-word pieces, as its model card advises for long input.
- **AkaraAlpha:** converts one word at a time with its package defaults.
- **All systems:** outputs are scored after `samdei_type.text.drop_commas`, the same comma rule as the Samdei Type models. Earlier versions of this card scored Akkhara-mini and AkaraAlpha with the commas they copy from the input; the targets almost never have a comma, so this counted against them (with their commas: Akkhara-mini 0.159 / 26% on the whole input and 0.066 / 21% in pieces, AkaraAlpha 0.281 / <1%).

| System | Parameters | CER | Exact |
|---|---|---|---|
| Samdei Type Mini v4.0 | 7.2M | 0.045 | 34% |
| Samdei Type Base v4.0 | 18.2M | 0.036 | 42% |
| Samdei Type Mini v1 | 7.2M | 0.049 | 29% |
| Samdei Type Base v1 | 18.2M | 0.040 | 39% |
| Akkhara-mini, whole input | 17.8M | 0.154 | 31% |
| Akkhara-mini, 6-word pieces | 17.8M | 0.061 | 26% |
| AkaraAlpha, word by word | 0.08M | 0.280 | <1% |

- **Message length matters.** Models trained on short pieces drop or repeat words on long inputs. In the paper (v0.1, all items, every system scored with its commas), on inputs over 132 characters, whole-input CER without LMs is 0.40 for Samdei Type Base and 0.58 for Akkhara-mini, against 0.070 and 0.079 in pieces.

## Limitations

- **No messages from real conversations yet.** Messages are written for designed scenes and checked by people. Most romanizations are audited LLM drafts; 192 were typed blind.
- **Review depth.** Most blind-typed items were reviewed by one person. Where a second person reviewed, the two agreed on the Khmer in 21 of 30 items, and several disagreements were spelling slips the first reviewer had missed. Some targets may still contain small errors.
- **Scenario-designed content.** The set covers the designed scenes and registers, not the full range of Khmer chat.
- **Punctuation conventions.** Targets use ។ and clause spaces more often than chat often does, and the metric counts these as errors.

## License

**CC BY 4.0** ([license text](https://creativecommons.org/licenses/by/4.0/)). Please cite the paper below when you use Samdei Type Bench or report results on it.

## Citation

```bibtex
@misc{samdei-type-2026,
  title  = {Samdei Type: Separating What Is Written from How It Is Spelled for Romanized Khmer Transliteration},
  author = {Mengsay Loem},
  year   = {2026},
  note   = {Technical report},
  url    = {https://github.com/Samdei-Labs/samdei-type/blob/main/paper/samdei-type.pdf}
}
```

Contact: open a discussion in this repository's [Community tab](https://huggingface.co/datasets/samdei/samdei-type-bench/discussions).
