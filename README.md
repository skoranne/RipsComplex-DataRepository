# RipsComplex Data Repository

Data, code, and experiment outputs for:

**Simplicial Neural Homotopy Continuation via Centered NTK Vietoris–Rips Complexes for GPU-Accelerated VLSI Physical Synthesis** (Sandeep Koranne)

## Contents

- `code/` — solver, GPU, PnR/signoff, and benchmark scripts.
- `results/` — captured experiment logs and tables.
- `benchmarks/` — benchmark notes / case references.
- `paper/` — manuscript snapshot.

## Key scripts

- `code/RipsHomotopyKnapsack.jl` — 1D Rips/NTK/Hodge homotopy knapsack solver.
- `code/gpu_rips_tcad_experiments.jl` — GPU TCAD benchmark suite.
- `code/reviewer_gpu_suite.jl` — reviewer control suite.
- `code/rips_ntk_mdkp_mckp.jl` — coupled-constraint Rips/NTK MDKP+MCKP construction.
- `code/rips_ntk_hodge_mdkp_v2.jl` — Hodge-guided swap MDKP solver.
- `code/ibex_public_signoff.jl` — public ibex_sky130hd routed+OpenSTA signoff (2-Row Greedy control).
- `code/unconfounded_pnr_ablation.jl` — congested-only PnR ablation.
- `code/kaporin_49k_signoff.jl` — kaporin TDMA 49k signoff script (internal testcase evidence).

## Reproduce

```bash
julia -t 4 code/RipsHomotopyKnapsack.jl
julia --project=. code/rips_ntk_mdkp_mckp.jl
```

GPU/PnR experiments require NVIDIA CUDA / OpenROAD / DREAMPlace / TritonRoute / OpenRCX / OpenSTA as used on the original host.

## Notes

Internal/non-public design artifacts (e.g. kaporin) are included only as experiment scripts/log references where available; redistribution may be restricted by original design licenses.
