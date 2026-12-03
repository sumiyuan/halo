# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): qwen3-4b-tokenization-cpu16
- Best-use tracks: modal
- Team lead: @sumiyuan
- Branch of the public fork that holds the final code: not chosen yet

## What changed and why

A raw-text bake tokenized one document per call, so the HF tokenizer wrapper's per-call setup ran for every row. `build_text_batch_processor` (`halo/data/pipeline/text_rows.py`) encodes each map batch in one call and keeps every row's ids, EOS, truncation and rejection slot. For an HF fast tokenizer that call goes straight to the Rust backend's `encode_batch_fast` (`encode_untruncated` in `halo/model_loading/tokenizer_backend.py`). It skips the character offsets the HF call computes and throws away. It first resets the truncation, padding and split-special-tokens state, as the HF call does.

The rejection filter after the map turned every stored token id and mask value back into Python to check each row. `valid_example_mask` (`halo/data/pipeline/rejected_rows.py`) makes the same decision from the Arrow buffers, and `coordinated_filter_rejected_rows` routes integer-list columns to it, so the training scripts' `coordinated_map_and_filter` gets it too. The gigatoken backend's startup check now also compares a batched call against the HF tokenizer.

## Result

3,112,443.8 text-tokens/s without the change and 4,398,913.9 with it, on the reference row `qwen3-4b-tokenization-cpu16`: Qwen/Qwen3-4B-Instruct-2507's tokenizer over 100,000 FineWeb-Edu rows, CPU only, 16 map workers on 16 pinned CPUs, 3 interleaved repeats per side, measured on a Modal CPU container. The token ids match the base on every repeat.

- whole sample: 3,112,443.8 before, 4,398,913.9 after

The other five tokenization rows gain too, run the same way, with token ids matching the base on every repeat:

| Row | Before (tokens/s) | After (tokens/s) | Speedup |
|---|---|---|---|
| `gpt-oss-20b-tokenization-cpu16` | 4,416,960.4 | 6,644,970.4 | 1.504 |
| `gemma4-26b-a4b-tokenization-cpu16` | 2,905,235.5 | 3,976,991.9 | 1.369 |
| `mistral-small-4-tokenization-cpu16` | 5,104,069.1 | 7,517,401.4 | 1.473 |
| `nemotron-3.5-lightning-tokenization-cpu16` | 4,835,655.1 | 7,354,800.0 | 1.521 |
| `inkling2-small-tokenization-cpu16` | 3,870,996.8 | 5,471,842.6 | 1.414 |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-tokenization-cpu16
```

No GPU: it runs on CPU only and needs 16 usable CPUs. Measured on a Modal CPU container, which reports no GPU type. Its run time from an empty cache has not been measured yet. `competition/modal_reference.py` runs the full base-vs-change comparison on Modal.

## What it builds on

Nothing.

## Limits

The batched map covers raw-text bakes only; chat and VLM bakes still map per row. The Arrow filter applies to integer-list id columns, and text prompt columns keep the per-row check. Everything was measured on Modal. Multi-node runs were not timed: a test runs the tokenize stage on four ranks laid out as two nodes, with a shared and a per-node cache, and checks that every rank gets the same rows as one process. Only one rank per filesystem runs the map and the filter while the others load its output, so the gain is that rank's.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @sumiyuan, 2026-12-01
