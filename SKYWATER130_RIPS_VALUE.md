# SkyWater130 (sky130hd) Evidence: Value of RIPS

All runs on spark-bc08 (OpenROAD gpl+opendp, TritonRoute/OpenRCX/OpenSTA where applicable). RIPS = 2-Row Rips-Homotopy (k=2), same congested-only 2-row ablation budget as Greedy.

## A. Public OpenROAD-test SkyWater130 designs (all available in harness)

| Design | Cells | Flow | HPWL (um) | GR WL (um) | WNS (ns) | TNS (ns) | Notes |
|---|---:|---|---:|---:|---:|---:|---|
| gcd_sky130hd | 297 | OpenROAD baseline | 5559.3 | 10011.0 | -0.0382 | -0.1475 | small/uncongested |
| gcd_sky130hd | 297 | +2-Row Greedy | 5559.3 | 10011.0 | -0.0382 | -0.1475 | no-op (0/4 wins) |
| gcd_sky130hd | 297 | +2-Row RIPS k=2 | 5559.3 | 10011.0 | -0.0382 | -0.1475 | no-op (0/4 wins) |
| aes_sky130hd | 18087 | OpenROAD baseline | 505699.7 | 981159.0 | -0.4094 | -1.6904 | |
| aes_sky130hd | 18087 | +2-Row Greedy | 505672.1 | 980703.0 | -0.4408 | -1.7117 | WNS/TNS degrade vs baseline |
| aes_sky130hd | 18087 | +2-Row RIPS k=2 | 505675.9 | **979489.0** | -0.4316 | **-1.6556** | **Better TNS/WL than Greedy** (-1.6556 vs -1.7117; 979489 vs 980703) |
| jpeg_sky130hd | 48687 | OpenROAD baseline | 1341737.2 | 2197567.0 | 0.6429 | 0.0000 | timing clean |
| jpeg_sky130hd | 48687 | +2-Row Greedy | 1341754.8 | 2197781.0 | 0.6472 | 0.0000 | WNS +4.3ps, HPWL/WL worse |
| jpeg_sky130hd | 48687 | +2-Row RIPS k=2 | 1341783.8 | 2197843.0 | **0.6480** | 0.0000 | WNS +5.1ps vs baseline; HPWL/WL worse (mixed) |
| ibex_sky130hd | 16748 | OpenROAD baseline | 438672.9 | 834886 | -0.1607 | -0.1607 | public ORFS/OR test |
| ibex_sky130hd | 16748 | +2-Row Greedy | 438615.6 | **834548** | **-0.1399** | **-0.1399** | best signoff |
| ibex_sky130hd | 16748 | +2-Row RIPS k=2 | 438623.1 | 834651 | -0.1541 | -0.1541 | improves over baseline, worse than Greedy (negative) |

Sources: `results/gcd_public_signoff.txt`, `results/aes_public_signoff.txt`, `results/jpeg_public_signoff.txt`, `results/ibex_public_signoff.txt`.

## B. SkyWater130 PnR signoff (TritonRoute + OpenRCX + OpenSTA)

| Design | Flow | HPWL (um) | Routed WL (um) | WNS (ns) | TNS (ns) | Pwr (mW) |
|---|---|---:|---:|---:|---:|---:|
| FIR4Tap | OpenROAD | 8104.3 | 8929.1 | -2.8421 | -56.6422 | 7.91 |
| FIR4Tap | OpenROAD+RIPS | **8095.7** | **8890.6** | **-2.8380** | -56.6527 | **7.90** |
| FIR4Tap | DREAMPlace+ABCD | 8653.9 | 9442.7 | -2.8885 | -57.3126 | 7.92 |
| FIR4Tap | DREAMPlace+ABCD+RIPS | **8585.5** | **9412.3** | **-2.8780** | **-57.0105** | **7.91** |
| FFTButterflyCh3 | OpenROAD | 50961.8 | 63954.1 | -5.2253 | -138.0227 | 58.80 |
| FFTButterflyCh3 | OpenROAD+RIPS | **50866.7** | **63655.2** | **-5.2184** | **-137.2691** | 58.80 |
| FFTButterflyCh3 | DREAMPlace+ABCD | 49664.0 | **60283.4** | -3.3874 | **-62.1462** | 59.00 |
| FFTButterflyCh3 | DREAMPlace+ABCD+RIPS | **49533.0** | 60317.3 | **-3.3811** | -62.2407 | 59.00 |
| ai_mac_relu_stage | OpenROAD | 119668.2 | **132838.8** | -4.2088 | -49.9127 | 134.00 |
| ai_mac_relu_stage | OpenROAD+RIPS | **119507.6** | 133039.5 | **-4.1824** | **-49.3628** | 134.00 |
| ai_mac_relu_stage | DREAMPlace+ABCD | 120097.6 | **133437.2** | -4.5797 | -57.0049 | 134.00 |
| ai_mac_relu_stage | DREAMPlace+ABCD+RIPS | **119906.5** | 133618.8 | **-4.5422** | **-56.5913** | 134.00 |

Source: `results/pnr_signoff_v3.txt`.

## C. Kaporin (SkyWater130) testcase

Kaporin is included as a benchmark/testcase package (`benchmarks/kaporin/`: paper/tex, figure, signoff script/log). The buffered ablation log is included as `results/unconfounded_spark_v3.txt` (Rips improves WNS vs Greedy in that congested-only ablation; TNS slightly mixed).

## Honest takeaways

- **Value shown:** RIPS improves signoff/timing or routed-wirelength in several SkyWater130 cases (aes TNS/WL vs Greedy; FIR4Tap/FFT/ai_mac WNS/TNS improvements in most flows; kaporin ablation WNS).
- **Not universal:** ibex_sky130hd is a negative (2-Row Greedy beats Rips on WNS/TNS); jpeg/gcd show no clear PPA win; some WL/HPWL regressions.
- **Interpretation:** RIPS is useful as a low-overhead topology-guided local move selector in congested windows, but should be reported with greedy/3-body controls and signoff validation (as done here).
