# Review analyses (auto-generated)

## R1. H-fert as a slope test (Belebele + Dakshina, zho excluded; points = language x model x dataset)

| config | n | slope b [95% CI, language-cluster bootstrap] | intercept a [CI] | corr(rho, log tok ratio) |
|---|---|---|---|---|
| Q4_K_M | 48 | 1.07 [0.72, 1.41] | -0.16 [-0.33, +0.06] | +0.09 |
| Q3_K_M | 48 | 1.09 [0.74, 1.43] | -0.09 [-0.26, +0.12] | +0.11 |
| Q2_K | 48 | 1.17 [0.88, 1.51] | +0.10 [-0.04, +0.30] | +0.22 |
| Q8_0-kvq4_0 | 48 | 1.23 [0.93, 1.51] | -0.20 [-0.33, -0.03] | +0.30 |

## R2. Residual rho: language-cluster bootstrap, with/without Sinhala, leave-one-out

| config | sample | n points | n languages | mean rho [95% CI cluster bootstrap] | factor romanized | LOLO range | LOMO range | mean per-passage log ratio |
|---|---|---|---|---|---|---|---|---|
| Q4_K_M | excl. Sinhala | 40 | 7 | -0.24 [-0.35, -0.03] | x1.27 | -0.31..-0.20 | -0.29..-0.20 | -0.28 |
| Q4_K_M | all | 48 | 8 | -0.15 [-0.33, +0.08] | x1.16 | -0.24..-0.10 | -0.18..-0.12 | -0.17 |
| Q3_K_M | excl. Sinhala | 40 | 7 | -0.17 [-0.29, +0.04] | x1.19 | -0.25..-0.13 | -0.23..-0.13 | -0.20 |
| Q3_K_M | all | 48 | 8 | -0.08 [-0.27, +0.16] | x1.08 | -0.17..-0.03 | -0.12..-0.04 | -0.10 |
| Q2_K | excl. Sinhala | 40 | 7 | +0.05 [-0.07, +0.24] | x0.95 | -0.02..+0.10 | -0.02..+0.08 | +0.03 |
| Q2_K | all | 48 | 8 | +0.13 [-0.05, +0.35] | x0.88 | +0.05..+0.19 | +0.08..+0.16 | +0.12 |
| Q8_0-kvq4_0 | excl. Sinhala | 40 | 7 | -0.26 [-0.36, -0.09] | x1.29 | -0.32..-0.22 | -0.30..-0.23 | -0.31 |
| Q8_0-kvq4_0 | all | 48 | 8 | -0.16 [-0.33, +0.06] | x1.17 | -0.26..-0.12 | -0.19..-0.11 | -0.20 |

## R3. Controls (rho per pair, mean over models; FLORES: second script listed in data.py)

FLORES pairs (native/first script vs second): ace/bjn/min/knc = Arab vs **Latn (standard orthography for ace, bjn, min)**; kas = Arab vs Deva; taq = Tfng vs Latn; arb = Arab vs Latn (romanized MSA).

| lang   |   Q2_K |   Q3_K_M |   Q4_K_M |   Q8_0-kvq4_0 |
|:-------|-------:|---------:|---------:|--------------:|
| ace    |  -0.34 |    -0.46 |    -0.45 |         -0.35 |
| arb    |   0.16 |    -0.21 |    -0.35 |         -0.4  |
| bjn    |  -0.36 |    -0.4  |    -0.35 |         -0.32 |
| kas    |   0.18 |     0.25 |     0.24 |          0.26 |
| knc    |   0    |    -0    |    -0.06 |         -0.08 |
| min    |  -0.43 |    -0.47 |    -0.43 |         -0.38 |
| taq    |  -0.31 |    -0.2  |    -0.32 |         -0.31 |

Chinese Simplified vs Traditional (Belebele), rho over models:

| config      |   mean |   min |   max |
|:------------|-------:|------:|------:|
| Q2_K        |  -0.08 | -0.14 |  0.01 |
| Q3_K_M      |  -0.06 | -0.08 | -0.01 |
| Q4_K_M      |  -0.05 | -0.11 | -0    |
| Q8_0-kvq4_0 |  -0.12 | -0.31 |  0.02 |

## R4. Competence: corr(full-precision accuracy gap, rho), Belebele, excl. Sinhala/zho, with Fisher 95% CI

- Q4_K_M: n=20 r=-0.11 [-0.53, +0.35] p=0.64
- Q3_K_M: n=20 r=-0.03 [-0.46, +0.42] p=0.91
- Q2_K: n=20 r=+0.48 [+0.05, +0.76] p=0.03
- Q8_0-kvq4_0: n=20 r=-0.15 [-0.56, +0.31] p=0.52

## R5. Answer flips, reference correct in both scripts, by reference answer margin (p_top - p_second over the 4 letters)


**Q4_K_M** (flip % native vs romanized; ratio; bootstrap CI of the difference over passages)

| model | items | all: nat / rom (ratio) | margin >= 0.5 in BOTH scripts: n, nat / rom (ratio) | margin < 0.5 in both: n, nat / rom |
|---|---|---|---|---|
| llama31-8b | 1075 | 4.5 / 13.3 (x3.0; diff CI 6.3..11.3 pts) | 451, 1.3 / 0.4 (x0.3) | 101, 25.7 / 21.8 |
| qwen35-9b | 1408 | 3.5 / 12.5 (x3.6; diff CI 7.2..10.9 pts) | 612, 0.2 / 1.1 (x7.0) | 158, 21.5 / 24.1 |
| gemma3-12b | 1613 | 1.5 / 7.8 (x5.2; diff CI 4.9..7.8 pts) | 1564, 1.4 / 6.6 (x4.7) | 1, 0.0 / 100.0 |
| gemma4-12b | 1966 | 2.4 / 6.6 (x2.8; diff CI 3.1..5.4 pts) | 1927, 2.1 / 5.9 (x2.8) | 1, 100.0 / 100.0 |

**Q3_K_M** (flip % native vs romanized; ratio; bootstrap CI of the difference over passages)

| model | items | all: nat / rom (ratio) | margin >= 0.5 in BOTH scripts: n, nat / rom (ratio) | margin < 0.5 in both: n, nat / rom |
|---|---|---|---|---|
| llama31-8b | 1075 | 9.0 / 22.5 (x2.5; diff CI 10.5..16.5 pts) | 451, 2.9 / 6.2 (x2.2) | 101, 42.6 / 43.6 |
| qwen35-9b | 1408 | 5.4 / 22.2 (x4.1; diff CI 14.2..19.2 pts) | 612, 1.1 / 6.5 (x5.7) | 158, 31.6 / 34.8 |
| gemma3-12b | 1613 | 3.5 / 14.8 (x4.2; diff CI 9.3..13.3 pts) | 1564, 3.3 / 13.4 (x4.0) | 1, 100.0 / 100.0 |
| gemma4-12b | 1966 | 3.7 / 15.3 (x4.1; diff CI 10.0..13.2 pts) | 1927, 3.5 / 14.5 (x4.2) | 1, 100.0 / 100.0 |

**Q8_0-kvq4_0** (flip % native vs romanized; ratio; bootstrap CI of the difference over passages)

| model | items | all: nat / rom (ratio) | margin >= 0.5 in BOTH scripts: n, nat / rom (ratio) | margin < 0.5 in both: n, nat / rom |
|---|---|---|---|---|
| llama31-8b | 1075 | 4.1 / 13.0 (x3.2; diff CI 6.6..11.3 pts) | 451, 1.1 / 1.3 (x1.2) | 101, 28.7 / 23.8 |
| qwen35-9b | 1408 | 0.9 / 2.8 (x3.2; diff CI 1.0..2.9 pts) | 612, 0.0 / 0.0 (xnan) | 158, 7.6 / 5.1 |
| gemma3-12b | 1613 | 1.6 / 6.4 (x4.0; diff CI 3.5..6.1 pts) | 1564, 1.3 / 4.9 (x3.9) | 1, 100.0 / 100.0 |
| gemma4-12b | 1966 | 0.8 / 4.1 (x5.4; diff CI 2.4..4.3 pts) | 1927, 0.6 / 3.5 (x6.2) | 1, 0.0 / 100.0 |
