# Status and how to resume

Everything needed to continue is in this repo or on the Modal volume `bme-results`.

## Continue

```bash
python3 modal_runner/budget.py                                          # money used so far
modal run modal_runner/app.py --stage smoke --timeout 240               # runs only the missing rows
```

- A run is refused if its worst case (timeout plus 90 s) would pass the cap in `state/ledger.json`.
- Rows are saved to the volume every 10 s and copied to `results/<stage>.jsonl` at the end.
  If a run is killed: `modal volume get bme-results smoke.jsonl results/`.
- A finished row is keyed by its settings and the hash of the compiled extension. Failed rows are retried;
  rebuilding the kernels makes every row run again, so finish a stage before rebuilding.
- This repo stays local for now: do not push it to GitHub.
- Waiting in Modal's GPU queue is free. Modal credit is shared with other apps in the workspace.

## Build and test (no Modal credit)

```bash
scripts/build.sh       # compile for sm_103a on the box
scripts/test_box.sh    # quantizer, routing and block logic on the box GPU
```

## Checkpoints

- [x] Phase 2 code: quantizer matches the PyTorch reference bit for bit; scale layout matches CUTLASS (box)
- [x] Phase 3 code: routing and MoE block logic tested with a reference GEMM (box)
- [x] Phase 1 gate: native SM103 NVFP4 is correct on a B300, baselines recorded (`smoke`, build 451a89391f7f)
- [x] Phase 3 gate: whole block runs on a B300 and agrees with the BF16 loop within quantization error (`smoke`)
- [ ] Left from phases 1 to 3: CI, cuDNN baseline, quantizer latency, skewed groups, repeat of the baseline run
- [x] Phase 4, step 1: fused block stages (`block`), 160 rows, two repeats, no failures
- [ ] Phase 4, step 2: few-token experts (per-tile overhead, tile assignment)
- [ ] Phase 5: autotuner
- [ ] Phase 6: CUDA graphs, stream semantics
- [ ] Phase 7: final benchmarks and report

## Notes

- `nvcc -arch=sm_103a` targets plain sm_103 and loses the FP4 instructions. Use
  `-gencode arch=compute_103a,code=sm_103a`.
- SM103 scales use a different tile layout from SM100 (`sm103_blockscaled_layout.hpp`).
- Modal imports the runner as `/root/app.py`. An import error there restarts the container in a loop on the paid
  GPU and looks like queueing from the client. `preflight` now runs the same imports on a CPU container first.

## What the first session says (one run, 2026-12-28)

- GEMM only: NVFP4 is 2.3x to 2.6x faster than the best BF16 kernel on all four shapes (peak 2,632 TFLOP/s).
- Skipping the TMA descriptor upload (`reuse`) did not change GPU time. Not worth pursuing for latency.
- The whole NVFP4 block is no faster than BF16: 0.456 ms against 0.294 ms at 64 tokens, 0.666 against 0.652 at
  2,048. Submitting its many small kernels takes 0.44 ms of host time, while a GEMM takes about 0.05 ms.

## Phase 4, step 1: fused stages (B300, 2026-12-28, median of 60, best kernel per row)

- NVFP4 block, fused against our own first version: 1.44x to 5.1x faster, largest at 8 tokens. The first version was
  a plain PyTorch-op draft, so this is not a gain over any published library.
- NVFP4 against BF16 with the same fusion: 1.3x to 2.2x faster at 8 to 8,192 tokens on both model shapes.
- Host time per call fell from about 0.61 ms to 0.08 ms. At 8 tokens it is still most of the block's time.
- Error against the BF16 loop is unchanged (0.235 against 0.234 at worst, on random Gaussian data).

Next candidates:

1. Few-token experts: 64 experts at 8 rows each take 0.050 ms, and reading the weights alone should take
   about a third of that. Check per-tile overhead and tile assignment.
2. Large batches: at 8,192 tokens profile routing, SwiGLU+quantize and combine separately from the GEMMs.
3. Move the block's orchestration into one C++ call to cut the remaining host time.
