# Real chat data

Put your checked public comments here, in the same record format as the generated shards:

```json
{"w": [["nh", "ខ្ញុំ", 0], ["jg", "ចង់", 0], ["tv", "ទៅ", 0], ["ABA", "", 1], ["?", "", 2]], "src": "real", "group": "post-0412"}
```

Each word is `[typed, khmer, tag]` with tag 0 = convert, 1 = keep as typed, 2 = number or punctuation.

Rules:

- Public comments only. Remove names, phone numbers and @mentions before saving.
- An AI draft is fine as a starting point, but every line must be corrected by a person.
- `group` is the post or video the comment came from. Split by group, so near-identical comments
  never sit in both training and test: `dev.jsonl` and `test.jsonl` for evaluation, `train.jsonl.gz`
  for stage 3.
- `test.jsonl` is locked like the benchmark: never tune on it.
