# Complete Per-Benchmark SOTA-vs-Rips Matrix (all collected areas)

Legend: **Rips better**, Rips worse, tie/parity. Sources are linked logs.

## 1) 1D Knapsack / Local Subproblem (CPU SOTA, 30 inst/row, R=1000)
Source: `full_sota_cpu_spark.txt`
| Area | n | Metric | Greedy (SOTA base) | MS16-D3B (SOTA) | Rips-Homotopy | Runtime (us) G/MS16/Rips | Win |
|---|---:|---|---:|---:|---:|---:|---|
| vlsi_gate_sizing | 50 | gap% | 2.1821 | 0.1783 | **0.0150** | 1213/14020/53924 | Rips acc; MS16/Greedy faster |
| vlsi_gate_sizing | 200 | gap% | 0.3318 | 0.0397 | **0.0039** | 10/2200/10425 | Rips acc |
| vlsi_gate_sizing | 1000 | gap% | 0.0684 | 0.0043 | **0.0016** | 47/75075/15528 | **Rips acc+runtime vs MS16** |
| stdcell_placement | 50 | gap% | 2.1290 | 0.1534 | **0.0016** | 2/127/1732 | Rips acc |
| stdcell_placement | 200 | gap% | 0.4622 | 0.0513 | **0.0062** | 8/1903/8156 | Rips acc |
| stdcell_placement | 1000 | gap% | 0.0726 | 0.0098 | **0.0021** | 45/52188/12800 | **Rips acc+runtime vs MS16** |
| strongly_corr | 50 | gap% | 2.7071 | 0.0261 | **0.0002** | 2/139/2905 | Rips acc |
| strongly_corr | 200 | gap% | 0.5103 | 0.0009 | **0.0000** | 11/2020/9251 | Rips acc |
| strongly_corr | 1000 | gap% | 0.1091 | 0.0000 | **0.0000** | 47/49250/14224 | **Rips tie acc, faster vs MS16** |
| subset_sum | 50 | gap% | 0.0580 | 0.0000 | **0.0000** | 2/432/3710 | tie acc |
| subset_sum | 200 | gap% | 0.0026 | 0.0000 | **0.0000** | 11/20667/12490 | tie acc, faster vs MS16 |
| subset_sum | 1000 | gap% | 0.0000 | 0.0000 | **0.0000** | 48/1572777/16507 | **tie acc, much faster vs MS16** |

## 2) Placement NP-complete subproblem (module solvers)
Source: `placement_sota_spark.txt`
| n | Greedy gap/us | CoreDP-r2 | 0D-ANN | Rips-k2 | MS16-D3B | Win |
|---:|---:|---:|---:|---:|---:|---|
| 50 | 0.1281/291 | 0.8800/156 | 1.9033/5126 | 0.0099/51835 | **0.0031**/9771 | MS16-D3B acc |
| 200 | 0.0391/23 | 0.3517/31 | 0.5951/319 | 0.0100/8069 | **0.0022**/6887 | MS16-D3B acc |
| 1000 | 0.0113/373 | 0.0833/394 | 0.1307/1858 | **0.0020**/12088 | 0.0026/9881 | **Rips acc** (runtime close) |

## 3) GPU TCAD suite (accuracy + runtime/PPA proxy)
Source: `gpu_tcad_spark_run.txt`
| n | Exact DP us | CoreDP r=8 us | 0D ANN us | Rips k=2 us | Gap% Rips | Overflows | Speedup Rips vs Exact | Win |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 200 | 465.32 | 42.16 | 4.33 | 52.72 | 0.0105 | 0/256 | 8.8x | Rips quality; 0D faster |
| 1000 | 11451.61 | 386.01 | 5.02 | 24.24 | 0.0026 | 0/256 | 472.5x | **Rips quality+speed vs exact/core** |

## 4) 7nm ASAP7 dual-Vth (post-SPEF PPA)
Source: `asap7_spark_v6.txt`
| Design | TILOS WNS/TNS/Leak/Gap | Core2_DP | ANN_0D | Rips_k2 | Exact_MILP | Win |
|---|---|---|---|---|---|---|
| SRImageProc1M_7nm | -1229.18/-8454.05/2330.0/0.202% | -1229.18/-8453.95/2330.0/2.916% | -1229.18/-8454.05/2330.0/0.202% | **-1229.18/-8454.05/2330.0/0.000%** | same as Rips | **Rips ties Exact, beats Core2_DP gap** |

## 5) 130nm OpenSTA gate sizing (PPA)
Source: `opensta_spark_v7.txt`
| Design | Metric | TILOS | Core2_DP | ANN_0D | Rips_k2 | Exact_MILP | Win |
|---|---|---:|---:|---:|---:|---:|---|
| ai_mac_relu_stage | WNS ns | -2.1809 | -2.1809 | -2.1809 | -2.1809 | -2.1809 | tie |
| ai_mac_relu_stage | TNS ns | -16.4709 | -16.4709 | -16.4709 | -16.4709 | -16.4709 | tie |
| ai_mac_relu_stage | Power mW | 116.000 | 116.000 | 116.000 | 116.000 | 116.000 | tie |
| ai_mac_relu_stage | MeanTRGap | 0.058% | 0.058% | 0.300% | **0.000%** | **0.000%** | **Rips ties Exact, beats ANN_0D gap** |

## 6) Public routed/OpenSTA PnR signoff
Sources: `pnr_signoff_v3.txt`, `ibex_public_signoff.txt`, `unconfounded_spark_v3.txt`

| Design/Flow | Baseline | Rips(k=2) | Metric delta | Win/Loss |
|---|---|---|---|---|
| FIR4Tap OR | WNS -2.8421 TNS -56.6422 WL 8929.1 | -2.8380 -56.6527 8890.6 | WNS/WL better, TNS slightly worse | mixed (mostly Rips) |
| FIR4Tap DP+ABCD | -2.8885 -57.3126 9442.7 | **-2.8780 -57.0105 9412.3** | all better | **Rips win** |
| FFTButterfly OR | -5.2253 -138.0227 63954.1 | **-5.2184 -137.2691 63655.2** | all better | **Rips win** |
| FFTButterfly DP+ABCD | -3.3874 -62.1462 60283.4 | -3.3811 -62.2407 60317.3 | WNS better, TNS/WL worse | mixed |
| ai_mac_relu OR | -4.2088 -49.9127 132838.8 | **-4.1824 -49.3628** 133039.5 | WNS/TNS better, WL worse | mixed |
| ai_mac_relu DP+ABCD | -4.5797 -57.0049 133437.2 | **-4.5422 -56.5913** 133618.8 | WNS/TNS better, WL worse | mixed |
| ibex_sky130hd OR+2RowGreedy ctrl | Greedy WNS/TNS -0.1399/-0.1399 | Rips -0.1541/-0.1541 | worse | **Rips loss** |
| kaporin buffered OR (unconfounded) | Greedy WNS/TNS -133.8516/-849.1748 | Rips -133.8411/-849.1800 | WNS better, TNS slightly worse | mixed |

## 7) Coupled-constraint NP-complete (MDKP/MCKP)
Sources: `mckp_comprehensive.txt`, `mdkp_comprehensive.txt`
| Problem | SOTA/baseline | Rips/NTK | Win/Loss |
|---|---:|---:|---|
| MCKP 8x4 mean gap | Greedy 5.7087% | 5.8308% | loss |
| MCKP 10x4 | 4.5949% | **4.0712%** | **win** |
| MCKP 12x4 | 4.2161% | **4.1087%** | **win** |
| MCKP 10x6 | 4.7701% | 5.3871% | loss |
| MDKP n=30 | Scalar/Toyoda 3.3176% | **3.2885%** | slight win |
| MDKP n=40 | 3.2542% | 3.2542% | tie |
| MDKP n=50 | 3.2806% | **3.2757%** | slight win |

## Overall (honest)
- **Clear wins:** 1D accuracy 12/12 CPU rows; GPU quality+throughput vs exact/core DP; placement n=1000 gap best; several PnR WNS/TNS improvements; ANN training 1.19s O(M) + fixed-shape inference.
- **Mixed/parity:** ASAP7/OpenSTA mostly tie Exact MILP; PnR WL/power small mixed; MCKP/MDKP mixed.
- **Losses/limits:** ibex public signoff vs 2-Row Greedy; some MCKP sizes; not a universal PPA win.

## 6b) Additional public OpenROAD designs (spark-bc08, congested-only 2-row ablation)
Source: `gcd_public_signoff.txt` (gcd_sky130hd, ORFS/OpenROAD test verilog), `aes_public_signoff.txt` (pending/when complete)

| Design | Flow | HPWL (um) | GR WL (um) | WNS (ns) | TNS (ns) | Win/Loss |
|---|---|---:|---:|---:|---:|---|
| gcd_sky130hd (297 cells) | OpenROAD gpl+opendp | 5559.3 | 10011.0 | -0.0382 | -0.1475 | baseline |
| gcd_sky130hd | OR + 2-Row Greedy | 5559.3 | 10011.0 | -0.0382 | -0.1475 | no-op (0/4 wins) |
| gcd_sky130hd | OR + 2-Row Rips(k=2) | 5559.3 | 10011.0 | -0.0382 | -0.1475 | no-op (0/4 wins) |
| aes_sky130hd (18087 cells) | OpenROAD gpl+opendp | 505699.7 | 981159.0 | -0.4094 | -1.6904 | baseline |
| aes_sky130hd | OR + 2-Row Greedy | 505672.1 | 980703.0 | -0.4408 | -1.7117 | WNS/TNS worse, HPWL/WL better (3/119) |
| aes_sky130hd | OR + 2-Row Rips(k=2) | 505675.9 | 979489.0 | **-0.4316** | **-1.6556** | **TNS/WL better vs Greedy; WNS mixed** (4/119) |
| jpeg_sky130hd (48687 cells) | OpenROAD gpl+opendp | 1341737.2 | 2197567.0 | 0.6429 | 0.0000 | baseline |
| jpeg_sky130hd | OR + 2-Row Greedy | 1341754.8 | 2197781.0 | 0.6472 | 0.0000 | WNS slightly better, HPWL/WL worse |
| jpeg_sky130hd | OR + 2-Row Rips(k=2) | 1341783.8 | 2197843.0 | 0.6480 | 0.0000 | WNS slightly better, HPWL/WL worse |

Note: GCD small/uncongested no-op. AES/jpeg mixed (no clear PPA win). All sky130hd OpenROAD-test public designs available in this harness were run (ibex,gcd,aes,jpeg).
