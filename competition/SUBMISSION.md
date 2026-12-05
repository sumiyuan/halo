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

3,070,520.8 text-tokens/s without the change and 4,552,307.5 with it (×1.483), on the reference row `qwen3-4b-tokenization-cpu16`: Qwen/Qwen3-4B-Instruct-2507's tokenizer over 100,000 FineWeb-Edu rows, CPU only, 16 map workers on 16 pinned CPUs, 3 interleaved repeats per side. It ran on a Modal container with one H100, which the row leaves idle. The token ids match the base on every repeat. Modal's speed moves from job to job, so only the ratio within one job counts; this job's noise margin was 26.2%. The kit at this base counts loading the tokenizer and the sample in the clock, which both sides pay, so the ratio is lower than under the Dec 1 kit.

- whole sample: 3,070,520.8 before, 4,552,307.5 after

The other five tokenization rows gain too, run the same way against the same base on Modal CPU containers, with token ids matching the base on every repeat:

| Row | Before (tokens/s) | After (tokens/s) | Speedup | Noise margin |
|---|---|---|---|---|
| `gpt-oss-20b-tokenization-cpu16` | 3,129,718.8 | 4,724,386.8 | 1.510 | 6.7% |
| `gemma4-26b-a4b-tokenization-cpu16` | 3,368,677.4 | 5,640,186.4 | 1.674 | 8.7% |
| `mistral-small-4-tokenization-cpu16` | 3,649,435.3 | 5,992,641.2 | 1.642 | 8.3% |
| `nemotron-3.5-lightning-tokenization-cpu16` | 4,074,277.2 | 6,457,542.5 | 1.585 | 17.4% |
| `inkling2-small-tokenization-cpu16` | 4,120,073.8 | 6,545,474.6 | 1.589 | 10.2% |

The full CPU test suite ran on Modal on this work before the merge of the competition tip: 24,210 tests pass and 24 fail. Each of the 24 also fails on the previous base commit, in the sandbox, gloo harness, Nemotron-H mixed image rows, weight sync and other environment checks. After the merge, ruff and the conventions, data and model-loading tests ran: 4,351 pass, and the 6 that fail are gloo harness and host memory tests from that same list.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-tokenization-cpu16
```

It runs on CPU only and needs 16 usable CPUs. On the H100 machine it took 1.4 minutes from an empty data root and Hugging Face cache, with the data build and the tokenizer download. `competition/modal_reference.py` runs the full base-vs-change comparison on Modal; `--gpu H100` attaches the GPU.

## What it builds on

Nothing.

## Limits

The batched map and the dropped filter pass cover raw-text bakes only; chat and VLM bakes still map per row and filter. The Arrow filter applies to integer-list id columns, and text prompt columns keep the per-row check. The C-pickled tokenizer only helps tokenizers that keep their vocabulary and merges as Python objects: Qwen2's and Gemma's here, not the other four. Each worker still gets a contiguous slice of rows, so the slowest slice sets the finish. Everything was measured on Modal.

Multi-node runs were not timed: a test runs the tokenize stage on four ranks laid out as two nodes, with a shared and a per-node cache, and checks that every rank gets the same rows as one process. Only one rank per filesystem runs the map while the others load its output, so the gain is that rank's.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @sumiyuan, 2026-12-01
