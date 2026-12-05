# Experiment Summary (snapshot)

## GPU TCAD suite (spark-bc08, NVIDIA GB10)
- n=200: Exact DP 465.32us | Core DP r=8 42.16us | 0D GPU 4.33us | Rips k=2 GPU 52.72us (8.8x vs DP), placement gap 0.0105%, overflows 0/256
- n=1000: Exact DP 11451.61us | Core DP r=8 386.01us | 0D GPU 5.02us | Rips k=2 GPU 24.24us (472.5x vs DP), placement gap 0.0026%, overflows 0/256
See `gpu_tcad_spark_run.txt`.

## Reviewer GPU suite (spark-bc08)
- 256-batch GPU runs with HiGHS MILP verification, Dantzig+1Sw, Rips kernel/E2E.
- MultiStart16-Dantzig+3B vs Rips(k=2)+Polish reported per regime.
See `reviewer_gpu_suite_spark_v4.txt`.

## Standalone benchmark
- Completed on spark-bc08. See `standalone_spark_v5.txt`.

## Public ibex signoff (OpenROAD + OpenSTA, 2-Row Greedy control)
- OpenROAD: Greedy better WNS/TNS than Rips on ibex_sky130hd.
- DREAMPlace+ABCD: both 2-row controls degraded WNS/TNS vs baseline.
See `ibex_public_signoff.txt`.

## Kaporin signoff evidence (internal testcase)
- Script: `code/kaporin_49k_signoff.jl`; log: `kaporin_49k_signoff.txt`.

## MDKP/MCKP (coupled constraints)
- MCKP (2 constraints): groups=8 greedy 2.926% vs RipsNTK-MCKP 2.743%; groups=10 2.124% vs 1.907% mean gap.
- MDKP Hodge-guided v2: n=30 3.318/3.318/3.289%; n=40 3.254/3.254/3.254%; n=50 3.281/3.281/3.276% (scalar/Toyoda/RipsNTK mean gap).
See `mdkp_comprehensive.txt`.

## Controls
- CPU MS16-D3B: 3.30/200.15/205.91 ms/inst (n=200/1000/1000,R=10^3/10^3/10^7).
- GPU MS16-D1Sw: naive 21.90 ms/inst, block-parallel 6.43–6.47 ms/inst (n=1000).
- GPU MS16-D3B block-parallel: 2.34 ms/inst (n=200), 293.8/473.5 ms/inst (n=1000).
