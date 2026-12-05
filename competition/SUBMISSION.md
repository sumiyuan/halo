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
- Branch of the public fork that holds the final code: opt-hf-tokenization

## What changed and why

A raw-text bake tokenized one document per call, so the HF tokenizer wrapper's per-call setup ran for every row. `build_text_batch_processor` (`halo/data/pipeline/text_rows.py`) encodes each map batch in one call and keeps every document's ids, EOS and truncation. For an HF fast tokenizer that call goes straight to the Rust backend's `encode_batch_fast` (`encode_untruncated` in `halo/model_loading/tokenizer_backend.py`). It skips the character offsets the HF call computes and throws away. It first resets the truncation, padding and split-special-tokens state, as the HF call does.

The rejection filter after the map turned every stored token id and mask value back into Python to check each row. `valid_example_mask` (`halo/data/pipeline/rejected_rows.py`) makes the same decision from the Arrow buffers, and `coordinated_filter_rejected_rows` routes integer-list columns to it, so the chat and VLM bakes and the training scripts' `coordinated_map_and_filter` get it too. The gigatoken backend's startup check now also compares a batched call against the HF tokenizer.

A raw-text bake no longer runs that filter at all. The text map leaves empty documents out itself, so the separate pass, which cost 1.3 to 1.7 s of the stage, mostly in starting 16 workers, is gone. The map pins its column types: a worker whose whole slice is empty would otherwise store the ids as `int32`.

A map with 16 workers pickles its function once and sends it to each worker. That pickle uses dill, which is written in Python, and Qwen2's and Gemma's tokenizers keep their vocabulary and merges as Python objects. So it took 2.3 s for Qwen3 and 6.5 s for Gemma 4 before any worker started. `_MapCallablePickler` (`halo/data/pipeline/coordinated_map.py`) hands a captured tokenizer to Python's C pickler instead: 0.16 s and 0.56 s. A tokenizer the C pickler refuses still goes through dill.

## Result

3,045,481.0 text-tokens/s without the change and 5,205,558.5 with it (×1.709), on the reference row `qwen3-4b-tokenization-cpu16`: Qwen/Qwen3-4B-Instruct-2507's tokenizer over 100,000 FineWeb-Edu rows, CPU only, 16 map workers on 16 pinned CPUs, 3 interleaved repeats per side, measured on a Modal CPU container. The token ids match the base on every repeat. Modal's speed moves from job to job, so only the ratio within one job counts; this job's noise margin was 5.0%.

- whole sample: 3,045,481.0 before, 5,205,558.5 after

The other five tokenization rows gain too, run the same way, with token ids matching the base on every repeat:

| Row | Before (tokens/s) | After (tokens/s) | Speedup |
|---|---|---|---|
| `gpt-oss-20b-tokenization-cpu16` | 3,938,898.5 | 6,541,208.6 | 1.661 |
| `gemma4-26b-a4b-tokenization-cpu16` | 2,970,796.2 | 5,753,692.4 | 1.937 |
| `mistral-small-4-tokenization-cpu16` | 3,927,256.8 | 7,179,130.2 | 1.828 |
| `nemotron-3.5-lightning-tokenization-cpu16` | 2,920,386.1 | 5,089,931.2 | 1.743 |
| `inkling2-small-tokenization-cpu16` | 4,050,728.4 | 6,489,610.0 | 1.602 |

The Nemotron job ran on a noisy host, with a 54.6% noise margin.

The full CPU test suite ran on this head on Modal: 24,210 tests pass and 24 fail. Each of the 24 also fails on the base commit, in the sandbox, gloo harness, Nemotron-H mixed image rows, weight sync and other environment checks.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-tokenization-cpu16
```

No GPU: it runs on CPU only and needs 16 usable CPUs. Measured on a Modal CPU container, which reports no GPU type. Its run time from an empty cache has not been measured yet. `competition/modal_reference.py` runs the full base-vs-change comparison on Modal.

## What it builds on

Nothing.

## Limits

The batched map and the dropped filter pass cover raw-text bakes only; chat and VLM bakes still map per row and filter. The Arrow filter applies to integer-list id columns, and text prompt columns keep the per-row check. The C-pickled tokenizer only helps tokenizers that keep their vocabulary and merges as Python objects: Qwen2's and Gemma's here, not the other four. Each worker still gets a contiguous slice of rows, so the slowest slice sets the finish. Everything was measured on Modal.

Multi-node runs were not timed: a test runs the tokenize stage on four ranks laid out as two nodes, with a shared and a per-node cache, and checks that every rank gets the same rows as one process. Only one rank per filesystem runs the map while the others load its output, so the gain is that rank's.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @sumiyuan, 2026-12-01
