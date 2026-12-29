# Status and how to resume

Everything needed to continue is in this repo or on the Modal volume `bme-results`.

## Continue

```bash
python3 modal_runner/budget.py                                          # money used so far
scripts/stage.sh final 290                                              # runs only the missing rows
python3 scripts/report.py                                               # rebuild docs/RESULTS.md and the plots
```

- A run is refused if its worst case (timeout plus 90 s) would pass the cap in `state/ledger.json`.
- Rows are saved to the volume every 10 s and copied to `results/<stage>.jsonl` at the end.
  If a run is killed: `modal volume get bme-results smoke.jsonl results/`.
- A finished row is keyed by its settings and the hash of the compiled extension and the Python
  sources. Failed rows are retried; any code change makes every row run again.
- Waiting in Modal's GPU queue is free. Modal credit is shared with other apps in the workspace.

## Build and test (no Modal credit)

```bash
scripts/build.sh       # compile for sm_100a and sm_103a on the box
scripts/test_box.sh    # quantizer, routing and block logic on the box GPU
```

## Checkpoints

- [x] Phase 2 code: quantizer matches the PyTorch reference bit for bit; scale layout matches CUTLASS (box)
- [x] Phase 3 code: routing and MoE block logic tested with a reference GEMM (box)
- [x] Phase 1 gate: native SM103 NVFP4 is correct on a B300, baselines recorded (`smoke`, build 451a89391f7f)
- [x] Phase 3 gate: whole block runs on a B300 and agrees with the BF16 loop within quantization error (`smoke`)
- [x] Phase 4: fused stages, few-token experts, overlap, once-per-token quantizing, 32-byte and TMA output
- [x] Phase 5: autotuner with an on-disk cache (`bmoe/tune.py`, stage `tune`)
- [x] Phase 6: CUDA graphs, streams, buffer lifetime, input checks (`tests/test_kernels.py`, stage `suite`)
- [x] Leftovers: cuDNN baseline (`vs_cudnn`), skewed experts, PyTorch loop, quantizer latency (`stages`), CI file
- [x] Phase 7: 36 block workloads, 385 kernel correctness configurations, plots and report (`docs/RESULTS.md`)

- [x] Real model: Qwen3-30B-A3B, perplexity, MMLU and speed (`model`; weights fetched by `modal_runner/fetch.py`)
- [x] FlashInfer comparison, both backends (`vs_flashinfer`)
- [x] Small batches: benchmark mistake fixed, shorter-K kernels added (`cold`, `vs_cudnn`)
- [x] Compute Sanitizer on the B300, with planted bugs as controls (`sanitize`)
- [x] B200 (`suite`, `final`) and two-GPU expert parallelism (`multi`, `scripts/stage.sh multi 200 B300:2`)

- [x] SwiGLU and the final sum inside the multiplies (`glu`, `vs_flashinfer`, `sanitize`, `suite`)
- [x] vLLM plugin (`vllm_serve`), NVIDIA's calibrated weights (`model`), four and eight GPUs (`multi`)

Open: decode in vLLM is slower than with vLLM's own kernels, and small batches trail FlashInfer. Not tested: the fused kernels on a B200,
the vLLM plugin together with expert parallelism, more than one machine. The "Complete block", tuner, stage and B200 tables predate the fused stages.

## Notes

- `nvcc -arch=sm_103a` targets plain sm_103 and loses the FP4 instructions. Use
  `-gencode arch=compute_103a,code=sm_103a`.
- CUTLASS writes the SM100 and SM103 scale layouts differently, but every offset is the same (`tests/test_quantize.py`).
- Modal imports the runner as `/root/app.py`. An import error there restarts the container in a loop on the paid
  GPU and looks like queueing from the client. `preflight` now runs the same imports on a CPU container first.

The sections below are a log of how the design got here. Current numbers are in `docs/RESULTS.md`.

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

## Phase 4, step 2: few-token experts (`few`, `fixed`, `overlap`, B300, 2026-12-28)

- A nearly empty GEMM takes 17 us. Each 2048x2048 expert then adds 0.434 us, which is 5.4 TB/s of weights, 85% of the
  6.4 TB/s read bandwidth measured on the same GPU. The kernel is close to its limit here.
- Rejected: weight prefetching (two new modes, a few percent slower almost everywhere) and splitting small and large
  experts into two launches (slower in every case, the second launch costs 15 to 50 us).
- Overlapped launches plus graph replay: about 10% at 8 tokens, 6% at 64, 3% at 512, nothing or a small loss from
  2,048 tokens. The engine now overlaps only up to 4,096 token rows. Outputs are bit-identical.
- Graph replay cuts host time per call from about 38 us to 2 us.

## Phase 4, step 3: stages between the GEMMs (`parts`, B300, 2026-12-29)

At 8,192 tokens the two quantize stages took longer than the GEMMs. Median us, NVFP4, 64 experts, H 2048, I 1024:

| stage | before | after | change |
|---|---|---|---|
| gather + quantize | 294 | 36 | quantize a token once, not once per expert it goes to |
| SwiGLU + quantize | 410 | 107 | no idle threads, 16-byte loads, one pass, no slow division |
| combine | 87 | 63 | 16-byte loads |
| route (512 tokens) | 40 | 28 | shorter chunks per block |

The BF16 stages got the same changes. Correction to earlier numbers: `bf16_swap2sm_n64` is up to 1.6x faster than the
BF16 kernels used as the baseline before, so earlier NVFP4 against BF16 ratios are too high for some shapes.

## Phase 5: what the cuDNN comparison changed (2026-12-29)

The first comparison showed cuDNN ahead: up to 2x in BF16 and about 20% in NVFP4 at 65,536 rows. Sweeping K with a fixed output size
showed why: writing the output took 140 us (NVFP4) and 220 to 420 us (BF16) however small the multiply was.

- Stores were 16 bytes, half a memory sector. Declaring 32-byte alignment switches CUTLASS to 256-bit stores:
  NVFP4 went from 187 to 146 us (64 experts, 2048 x 2048) and from 540 to 394 us (32 experts, 4096 x 4096).
- Output through shared memory and TMA is better still for BF16 (322 to 191 us at K 1024) and for NVFP4 at K 1024.
- The GEMM now overlaps with its own argument kernel.
- Tried and dropped: larger SM clusters as the main fix (a few percent), swapped 256-wide tiles (slower).
- Bug fixed: with overlap, the first call in a process failed unless a plain call had run before it.
- Still open: with a cold cache cuDNN is faster on small NVFP4 batches, and in BF16 at large K.

Later correction: most of the cold small-batch gap was the benchmark recomputing `alpha` inside our timed region (about 10 us).

## Phase 8: small batches, FlashInfer, a real model (2026-12-29)

- CUTLASS fixes the K tile of the B300-only NVFP4 kernels at 768. The plain NVFP4 kernels use 256, start sooner, and run on
  both GPUs: 37 to 32 us for 64 experts, 2048 x 1024, 512 rows, cold cache. They won most small workloads in the tuner.
- Tried and dropped: a swapped one-SM variant of them (slower everywhere). Writing arguments costs almost nothing.
- cuDNN's first plan raises an illegal instruction when every expert has exactly one row (64 experts). Ours are fine.
- `memcheck` does not see writes through TMA: a deliberate overrun went unnoticed. Guard rows in `tests/test_kernels.py` cover it.
- tokenizers 1.0 removed `Tokenizer.encode`; the image pins 0.22.2.

## Phase 9: fused output stages, vLLM, calibrated weights, 4 and 8 GPUs (2026-12-29)

- SwiGLU plus requantization and the sum over experts moved into custom CUTLASS output stages. At 8,192 tokens and 64 experts the block went
  from 490 to about 330 us. The sum adds four BF16 values per atomic (`red...v4.bf16x2`), so its last bits depend on the order of arrival.
- vLLM needs `VLLM_HAS_FLASHINFER_CUBIN=1` with the PyPI wheels. Without it vLLM quietly leaves FlashInfer out, and the baseline is unfair.
  vLLM also sets BF16 as torch's default dtype, which broke the tuner until every dtype there was explicit.
- vLLM decode: 20 us per layer slower at one request, of which the isolated benchmark shows about 6. Next step: trace one decode step with both
  kernels and look at instruction cache misses and the number of launches.
- The error of NVIDIA's calibrated weights equals plain rounding's, so nothing was gained or lost by loading them.
- Expert parallelism: the first version used NCCL barriers around the stores, a fixed cost of about 200 us. Flags in peer memory, waited on by
  a kernel, removed it and made CUDA graphs possible. The waiting kernel traps after 60 s, so a missing GPU does not hang the others forever.
- PyTorch's own IPC mapping gave addresses our kernels could not use; `open_peer` maps the handle in the current device context instead.
