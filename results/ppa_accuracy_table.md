# Consolidated Accuracy / PPA Table

## A. 1D Knapsack / Local Subproblem Accuracy (spark-bc08 GB10, GPU TCAD suite)
Source: `gpu_tcad_spark_run.txt`

| Regime | n | Greedy | Core(r=2) | 0D ANN | k=0 | k=1 | k=2 (Hodge) |
|---|---:|---:|---:|---:|---:|---:|---:|
| vlsi_gate_sizing | 50 | 0.150% | 0.658% | 1.975% | 0.129% | 0.056% | **0.008%** |
| vlsi_gate_sizing | 200 | 0.027% | 0.313% | 0.950% | 0.017% | 0.006% | **0.002%** |
| vlsi_gate_sizing | 1000 | 0.011% | 0.050% | 0.231% | 0.004% | 0.003% | **0.002%** |
| stdcell_placement | 50 | 0.122% | 1.071% | 1.901% | 0.108% | 0.021% | **0.006%** |
| stdcell_placement | 200 | 0.052% | 0.402% | 0.656% | 0.036% | 0.023% | **0.009%** |
| stdcell_placement | 1000 | 0.011% | 0.053% | 0.271% | 0.008% | 0.004% | **0.002%** |
| strongly_corr | 50 | 0.034% | 1.368% | 1.849% | 0.030% | 0.010% | **0.000%** |
| strongly_corr | 200 | 0.002% | 0.535% | 1.072% | 0.002% | 0.000% | **0.000%** |
| strongly_corr | 1000 | 0.000% | 0.114% | 0.696% | 0.000% | 0.000% | **0.000%** |
| subset_sum | 50 | 0.015% | 0.567% | 1.215% | 0.009% | 0.000% | **0.000%** |
| subset_sum | 200 | 0.000% | 0.092% | 0.369% | 0.000% | 0.000% | **0.000%** |
| subset_sum | 1000 | 0.000% | 0.031% | 0.066% | 0.000% | 0.000% | **0.000%** |

## B. Runtime / PPA proxy (GPU)
Source: `gpu_tcad_spark_run.txt`

| n | Exact DP (CPU) | Core DP r=8 (CPU) | 0D ANN (GPU) | Rips k=2 (GPU) | Speedup vs Exact DP | Placement gap | Overflows |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 200 | 465.32 us/window | 42.16 us/window | 4.33 us/window | 52.72 us/window | 8.8x | 0.0105% | 0/256 |
| 1000 | 11451.61 us/window | 386.01 us/window | 5.02 us/window | 24.24 us/window | 472.5x | 0.0026% | 0/256 |

## C. 7nm ASAP7 post-SPEF dual-Vth (PPA)
Source: `asap7_spark_v6.txt`

| Design | Method | Post-SPEF WNS (ps) | Post-SPEF TNS (ps) | Leak (nW) | MeanGap |
|---|---|---:|---:|---:|---:|
| SRImageProc1M_7nm | TILOS_Greedy | -1229.18 (+137.3) | -8454.05 (+1001.9) | 2330.0 | 0.202% |
| SRImageProc1M_7nm | Core2_DP | -1229.18 (+137.3) | -8453.95 (+1002.0) | 2330.0 | 2.916% |
| SRImageProc1M_7nm | ANN_0D | -1229.18 (+137.3) | -8454.05 (+1001.9) | 2330.0 | 0.202% |
| SRImageProc1M_7nm | Rips_k2 | -1229.18 (+137.3) | -8454.05 (+1001.9) | 2330.0 | **0.000%** |
| SRImageProc1M_7nm | Exact_MILP | -1229.18 (+137.3) | -8454.05 (+1001.9) | 2330.0 | **0.000%** |

## D. 130nm OpenSTA gate sizing (PPA)
Source: `opensta_spark_v7.txt`

| Design | Method | WNS (ns) | TNS (ns) | Power (mW) | MeanTRGap |
|---|---|---:|---:|---:|---:|
| ai_mac_relu_stage | TILOS_Greedy | -2.1809 (+22.3ps) | -16.4709 (+0.31) | 116.000 | 0.058% |
| ai_mac_relu_stage | Core2_DP | -2.1809 (+22.3ps) | -16.4709 (+0.31) | 116.000 | 0.058% |
| ai_mac_relu_stage | ANN_0D | -2.1809 (+22.3ps) | -16.4709 (+0.31) | 116.000 | 0.300% |
| ai_mac_relu_stage | Rips_k2 | -2.1809 (+22.3ps) | -16.4709 (+0.31) | 116.000 | **0.000%** |
| ai_mac_relu_stage | Exact_MILP | -2.1809 (+22.3ps) | -16.4709 (+0.31) | 116.000 | **0.000%** |

## E. Public ibex routed/OpenSTA (mixed control)
Source: `ibex_public_signoff.txt`

| Flow | HPWL | GR WL | WNS | TNS |
|---|---:|---:|---:|---:|
| OpenROAD gpl+opendp | 438672.9 | 834886 | -0.1607 | -0.1607 |
| OpenROAD + 2-Row Greedy | 438615.6 | 834548 | **-0.1399** | **-0.1399** |
| OpenROAD + 2-Row Rips(k=2) | 438623.1 | 834651 | -0.1541 | -0.1541 |

## F. Kaporin buffered ablation (routed/OpenSTA)
Source: `unconfounded_spark_v3.txt`

| Flow | HPWL | GR WL | WNS | TNS |
|---|---:|---:|---:|---:|
| OpenROAD (gpl+opendp) | 907834.5 | 1674428 | -133.8432 | -849.1245 |
| OpenROAD + 2-Row Greedy | 907713.2 | 1674133 | -133.8516 | -849.1748 |
| OpenROAD + 2-Row Rips(k=2) | 907782.2 | 1673574 | **-133.8411** | **-849.1800** |

## G. MCKP/MDKP (coupled-constraint, honest)
Sources: `mckp_comprehensive.txt`, `mdkp_comprehensive.txt`

| Problem | Size | Baseline | Rips/NTK | Note |
|---|---|---:|---:|---|
| MCKP mean gap | 8x4 | Greedy 5.7087% | 5.8308% | worse |
| MCKP mean gap | 10x4 | Greedy 4.5949% | **4.0712%** | better |
| MCKP mean gap | 12x4 | Greedy 4.2161% | **4.1087%** | better |
| MCKP mean gap | 10x6 | Greedy 4.7701% | 5.3871% | worse |
| MDKP mean gap | n=30 | Scalar/Toyoda 3.3176% | **3.2885%** | slight |
| MDKP mean gap | n=40 | 3.2542% | 3.2542% | tie |
| MDKP mean gap | n=50 | 3.2806% | **3.2757%** | slight |

## H. Public PnR Signoff Comparison (OpenROAD/DREAMPlace+ABCDPlace + Rips k=2)
Source: `pnr_signoff_v3.txt` (spark-bc08, TritonRoute+OpenRCX+OpenSTA)

| Design | Flow | HPWL (um) | Routed WL (um) | WNS (ns) | TNS (ns) | DRC | Power (mW) |
|---|---|---:|---:|---:|---:|---:|---:|
| FIR4Tap | OpenROAD | 8104.3 | 8929.1 | -2.8421 | -56.6422 | 0 | 7.91 |
| FIR4Tap | OpenROAD+Rips | **8095.7** | **8890.6** | **-2.8380** | -56.6527 | 0 | **7.90** |
| FIR4Tap | DREAMPlace+ABCD | 8653.9 | 9442.7 | -2.8885 | -57.3126 | 0 | 7.92 |
| FIR4Tap | DREAMPlace+ABCD+Rips | **8585.5** | **9412.3** | **-2.8780** | **-57.0105** | 0 | **7.91** |
| FFTButterflyCh3 | OpenROAD | 50961.8 | 63954.1 | -5.2253 | -138.0227 | 0 | 58.80 |
| FFTButterflyCh3 | OpenROAD+Rips | **50866.7** | **63655.2** | **-5.2184** | **-137.2691** | 0 | 58.80 |
| FFTButterflyCh3 | DREAMPlace+ABCD | 49664.0 | **60283.4** | -3.3874 | **-62.1462** | 0 | 59.00 |
| FFTButterflyCh3 | DREAMPlace+ABCD+Rips | **49533.0** | 60317.3 | **-3.3811** | -62.2407 | 0 | 59.00 |
| ai_mac_relu_stage | OpenROAD | 119668.2 | **132838.8** | -4.2088 | -49.9127 | 0 | 134.00 |
| ai_mac_relu_stage | OpenROAD+Rips | **119507.6** | 133039.5 | **-4.1824** | **-49.3628** | 0 | 134.00 |
| ai_mac_relu_stage | DREAMPlace+ABCD | 120097.6 | **133437.2** | -4.5797 | -57.0049 | 0 | 134.00 |
| ai_mac_relu_stage | DREAMPlace+ABCD+Rips | **119906.5** | 133618.8 | **-4.5422** | **-56.5913** | 0 | 134.00 |

## I. CPU SOTA comparison (spark-bc08, 30 instances/row, R=1000)
Source: `full_sota_cpu_spark.txt` (trained Rips ANN once; Greedy vs MS16-D3B vs Rips-Homotopy)

| Regime | n | Greedy gap/time(us) | MS16-D3B gap/time(us) | Rips-Homotopy gap/time(us) |
|---|---:|---:|---:|---:|
| vlsi_gate_sizing | 50 | 2.1821% / 1213.5 | 0.1783% / 14019.6 | **0.0150%** / 53923.8 |
| vlsi_gate_sizing | 200 | 0.3318% / 9.8 | 0.0397% / 2199.7 | **0.0039%** / 10424.5 |
| vlsi_gate_sizing | 1000 | 0.0684% / 47.1 | 0.0043% / 75074.7 | **0.0016%** / 15527.5 |
| stdcell_placement | 50 | 2.1290% / 1.9 | 0.1534% / 126.8 | **0.0016%** / 1732.0 |
| stdcell_placement | 200 | 0.4622% / 7.6 | 0.0513% / 1902.6 | **0.0062%** / 8155.6 |
| stdcell_placement | 1000 | 0.0726% / 44.8 | 0.0098% / 52187.6 | **0.0021%** / 12800.1 |
| strongly_corr | 50 | 2.7071% / 2.1 | 0.0261% / 139.0 | **0.0002%** / 2905.0 |
| strongly_corr | 200 | 0.5103% / 10.9 | 0.0009% / 2019.9 | **0.0000%** / 9251.3 |
| strongly_corr | 1000 | 0.1091% / 47.4 | 0.0000% / 49249.6 | **0.0000%** / 14224.4 |
| subset_sum | 50 | 0.0580% / 2.4 | 0.0000% / 431.8 | **0.0000%** / 3710.1 |
| subset_sum | 200 | 0.0026% / 11.2 | 0.0000% / 20667.3 | **0.0000%** / 12489.6 |
| subset_sum | 1000 | 0.0000% / 47.5 | 0.0000% / 1572776.8 | **0.0000%** / 16506.9 |

## J. Placement NP-complete subproblem SOTA (spark-bc08, stdcell_placement, 30 inst/row)
Source: `placement_sota_spark.txt` (module solvers: Greedy, CoreDP-r2, 0D-ANN, Rips-k2, MS16-D3B)

| n | Greedy gap/time(us) | CoreDP-r2 gap/time(us) | 0D-ANN gap/time(us) | Rips-k2 gap/time(us) | MS16-D3B gap/time(us) |
|---:|---:|---:|---:|---:|---:|
| 50 | 0.1281% / 290.6 | 0.8800% / 156.3 | 1.9033% / 5126.3 | 0.0099% / 51835.4 | **0.0031%** / 9770.6 |
| 200 | 0.0391% / 22.5 | 0.3517% / 30.5 | 0.5951% / 318.6 | 0.0100% / 8069.0 | **0.0022%** / 6887.3 |
| 1000 | 0.0113% / 372.5 | 0.0833% / 393.7 | 0.1307% / 1858.2 | **0.0020%** / 12087.9 | 0.0026% / 9881.0 |
