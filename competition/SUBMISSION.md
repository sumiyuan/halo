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

A raw-text bake tokenized one document per call, so the HF tokenizer wrapper's per-call setup ran for every row. `build_text_batch_processor` (`halo/data/pipeline/text_rows.py`) encodes each map batch in one call and keeps every row's ids, EOS, truncation and rejection slot. The rejection filter after the map turned every stored token id and mask value back into Python to check each row. `valid_example_mask` (`halo/data/pipeline/rejected_rows.py`) makes the same decision from the Arrow buffers, and `coordinated_filter_rejected_rows` routes integer-list columns to it, so the training scripts' `coordinated_map_and_filter` gets it too. The gigatoken backend's startup check now also compares a batched call against the HF tokenizer.

## Result

3,005,697.1 text-tokens/s without the change and 4,401,161.9 with it, on the reference row `qwen3-4b-tokenization-cpu16`: Qwen/Qwen3-4B-Instruct-2507's tokenizer over 100,000 FineWeb-Edu rows, CPU only, 16 map workers on 16 pinned CPUs, 3 interleaved repeats per side, measured on a Modal CPU container. The token ids match the base on every repeat.

- whole sample: 3,005,697.1 before, 4,401,161.9 after

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-tokenization-cpu16
```

No GPU: it runs on CPU only and needs 16 usable CPUs. Measured on a Modal CPU container, which reports no GPU type. Its run time from an empty cache has not been measured yet. `competition/modal_reference.py` runs the full base-vs-change comparison on Modal.

## What it builds on

Nothing.

## Limits

The batched map covers raw-text bakes only; chat and VLM bakes still map per row. The Arrow filter applies to integer-list id columns, and text prompt columns keep the per-row check. Only Qwen3's tokenizer was benchmarked, on Modal; multi-node runs and other tokenizers were not.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @sumiyuan, 2026-12-01
