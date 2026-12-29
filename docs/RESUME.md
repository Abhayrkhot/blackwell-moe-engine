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
- Waiting in Modal's GPU queue is free. Modal credit is shared with other apps in the workspace.

## Build and test (no Modal credit)

```bash
scripts/build.sh       # compile for sm_103a on the box
scripts/test_box.sh    # quantizer, routing and block logic on the box GPU
```

## Checkpoints

- [x] Phase 2 code: quantizer matches the PyTorch reference bit for bit; scale layout matches CUTLASS (box)
- [x] Phase 3 code: routing and MoE block logic tested with a reference GEMM (box)
- [ ] Phase 1 gate: native SM103 NVFP4 is correct on a B300, baselines recorded (`smoke`)
- [ ] Phase 3 gate: whole block correct on a B300 (`smoke`, step `block`)
- [ ] Phase 4: profile, then one original optimization
- [ ] Phase 5: autotuner
- [ ] Phase 6: CUDA graphs, stream semantics
- [ ] Phase 7: final benchmarks and report

## Notes

- `nvcc -arch=sm_103a` targets plain sm_103 and loses the FP4 instructions. Use
  `-gencode arch=compute_103a,code=sm_103a`.
- SM103 scales use a different tile layout from SM100 (`sm103_blockscaled_layout.hpp`).
