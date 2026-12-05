# Results Manifest (for reviewer)

Repository: https://github.com/skoranne/RipsComplex-DataRepository

## (a) Accuracy / PPA gain of RIPS over baselines (measured)

### CPU SOTA (Greedy vs MS16-D3B vs Rips-Homotopy, 12 rows, 30 inst/row)
- Placement NP-complete subproblem (module solvers) `results/placement_sota_spark.txt`: Rips-k2 best at n=1000 (0.0020%) vs MS16-D3B (0.0026%), 0D-ANN (0.1307%), CoreDP (0.0833%), Greedy (0.0113%).
Source: `results/full_sota_cpu_spark.txt`, `results/ppa_accuracy_table.md` section I.
- Rips-Homotopy lowest mean gap on all 12/12 rows (0.0150%..0.0000%) vs Greedy (2.7071%..0.0000%) and MS16-D3B (0.1783%..0.0000%).
- CPU runtime tradeoff: Rips slower than Greedy; faster than MS16-D3B at n=1000 in 3/4 regimes (15.5s vs 75.1s vlsi, 12.8s vs 52.2s stdcell, 14.2s vs 49.2s strongly_corr, 16.5s vs 1572.8s subset_sum).

### 1D knapsack / EDA-local subproblem accuracy (GPU TCAD suite, spark-bc08 GB10)
Source: `results/gpu_tcad_spark_run.txt`
- n=50/200/1000, regimes vlsi_gate_sizing, stdcell_placement, strongly_corr, subset_sum.
- Rips k=2(Hodge) has lowest mean gap in most rows; e.g. n=1000 stdcell_placement 0.002% vs Greedy 0.011%, Core(r=2) 0.053%, 0D 0.271%.
- Placement quality (256 windows): n=200 gap 0.0105% overflows 0/256; n=1000 gap 0.0026% overflows 0/256.

### HiGHS-verified GPU suite (controls)
Source: `results/reviewer_gpu_suite_spark_v4.txt`
- Includes GPU Bellman DP, HiGHS MILP, Dantzig+1Sw, Rips kernel/E2E, MultiStart16-Dantzig+3B vs Rips(k=2)+Polish.

### CPU standalone benchmark
Source: `results/standalone_spark_v5.txt`
- 12.8k-cell 8x8 global placement gap 0.0087%, overflows 0/64, 0.55s.

### 7nm ASAP7 dual-Vth post-SPEF (PPA proxy)
Source: `results/asap7_spark_v6.txt`
- Methods: TILOS_Greedy, Core2_DP, ANN_0D, Rips_k2, Exact_MILP.
- Rips_k2 matches Exact_MILP on reported post-SPEF WNS/TNS/leakage/mean-gap rows (e.g. SRImageProc1M_7nm WNS -1229.18 ps, TNS -8454.05 ps, MeanGap 0.000%).

### 130nm SkyWater OpenSTA gate sizing (PPA proxy)
Source: `results/opensta_spark_v7.txt`
- Methods: TILOS_Greedy, Core2_DP, ANN_0D, Rips_k2, Exact_MILP.
- Reports OpenSTA WNS/TNS/Power/MeanTRGap per design.

### Public ibex signoff (routed + OpenSTA, 2-Row Greedy control)
Source: `results/ibex_public_signoff.txt`
- OpenROAD ibex_sky130hd: 2-Row Greedy better WNS/TNS than Rips (-0.1399/-0.1399ns vs -0.1541/-0.1541ns).
- DREAMPlace+ABCD ibex: both 2-row controls degraded WNS/TNS vs baseline (negative control).

### KAPORIN buffered ablation (routed/OpenSTA control)
Source: `results/unconfounded_spark_v3.txt`
- Includes OpenROAD/DREAMPlace+ABCD + 2-Row Greedy and +2-Row Rips(k=2) HPWL/GR WL/WNS/TNS/wins.

## (b) Learned ANN trained in sub-exponential/polynomial time

- Rips/NTK ANN: p=241 SiLU, M=1100 active samples, training 1.19s (`results/standalone_spark_v5.txt`, `results/gpu_tcad_spark_run.txt`).
- Active selection/training cost is polynomial in labeled items (paper Theorem 4/complexity section); training scales linearly in M in benchmark.
- Inference fixed-shape GPU kernel: 166.7us E2E at n=1000 R=10^7 (`results/reviewer_gpu_suite_spark_v4.txt` / gpu suite logs).
- MDKP/MCKP Rips/NTK solvers trained with same Rips/HVP NTK construction (`code/rips_ntk_mdkp_mckp.jl`, `code/rips_ntk_hodge_mdkp_v2.jl`).

## (c) KAPORIN testcase / repository evidence

- `benchmarks/kaporin/kaporin_defence.pdf` and `.tex` (KAPORIN testcase paper).
- `benchmarks/kaporin/KAPORIN.png` figure.
- `benchmarks/kaporin/kaporin_49k_signoff.jl` and `kaporin_49k_signoff.txt`.
- `results/unconfounded_spark_v3.txt` includes kaporin buffered 2-row greedy/rips ablation with routed/OpenSTA metrics.

## Coupled-constraint MDKP/MCKP (honest)

Source: `results/mdkp_comprehensive.txt`, `results/mckp_comprehensive.txt`
- MDKP (scalar/Toyoda/RipsNTK-Hodge mean,max gap): n=30 3.3176/3.3176/3.2885%; n=40 3.2542/3.2542/3.2542%; n=50 3.2806/3.2806/3.2757% (small/no gain).
- MCKP (greedy/RipsNTK mean,max gap): 8x4 5.7087/5.8308%; 10x4 4.5949/4.0712%; 12x4 4.2161/4.1087%; 10x6 4.7701/5.3871% (mixed; some gains).

## Limitations (must be stated)

- Public ibex signoff is mixed/negative for Rips on some metrics.
- GPU MS16-D3B optimized kernel not fully implemented; measured naive/block-parallel controls included.
- MDKP/MCKP coupled-constraint construction is preliminary; no universal outperformance.
- Some PnR/OpenSTA runs are environment/toolchain-specific (OpenROAD/DREAMPlace/ABCDPlace docker flows).
