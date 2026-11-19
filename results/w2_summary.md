# Week-2 summary (auto-generated)

## 1. Crossover: corr(log token ratio, log KL ratio)

- gemma3-12b  Q2_K         n=12 r=0.80 sign agreement 12/12
- gemma3-12b  Q3_K_M       n=12 r=0.81 sign agreement 12/12
- gemma3-12b  Q4_K_M       n=12 r=0.82 sign agreement 12/12
- gemma3-12b  Q8_0-kvq4_0  n=12 r=0.82 sign agreement 12/12
- gemma4-12b  Q2_K         n=12 r=0.95 sign agreement 12/12
- gemma4-12b  Q3_K_M       n=12 r=0.92 sign agreement 11/12
- gemma4-12b  Q4_K_M       n=12 r=0.90 sign agreement 11/12
- gemma4-12b  Q8_0-kvq4_0  n=12 r=0.95 sign agreement 12/12
- llama31-8b  Q2_K         n=12 r=0.80 sign agreement 11/12
- llama31-8b  Q3_K_M       n=12 r=0.76 sign agreement 9/12
- llama31-8b  Q4_K_M       n=12 r=0.79 sign agreement 8/12
- llama31-8b  Q8_0-kvq4_0  n=12 r=0.86 sign agreement 9/12
- qwen35-9b   Q2_K         n=12 r=0.79 sign agreement 11/12
- qwen35-9b   Q3_K_M       n=12 r=0.87 sign agreement 7/12
- qwen35-9b   Q4_K_M       n=12 r=0.84 sign agreement 7/12
- qwen35-9b   Q8_0-kvq4_0  n=12 r=0.81 sign agreement 5/12
- POOLED Q4_K_M       n=48 r=0.80
- POOLED Q3_K_M       n=48 r=0.81
- POOLED Q2_K         n=48 r=0.84
- POOLED Q8_0-kvq4_0  n=48 r=0.86

## 2. Residual beyond tokens, log(KL ratio / token ratio); < 0 = romanized more fragile than its token share

- Q4_K_M       excl. Sinhala: n=40 mean=-0.24 95% CI [-0.34, -0.14] (t=-4.5, p=5.5e-05) = romanized x1.27 | Sinhala: gemma3-12b/bele=+0.57, gemma4-12b/bele=+0.23, llama31-8b/bele=+0.42, qwen35-9b/bele=+0.71, gemma3-12b/daks=+0.59, gemma4-12b/daks=-0.01, llama31-8b/daks=+0.20, qwen35-9b/daks=-0.28
- Q3_K_M       excl. Sinhala: n=40 mean=-0.17 95% CI [-0.28, -0.06] (t=-3.2, p=3.0e-03) = romanized x1.19 | Sinhala: gemma3-12b/bele=+0.56, gemma4-12b/bele=+0.29, llama31-8b/bele=+0.61, qwen35-9b/bele=+0.63, gemma3-12b/daks=+0.56, gemma4-12b/daks=+0.15, llama31-8b/daks=+0.36, qwen35-9b/daks=-0.10
- Q2_K         excl. Sinhala: n=40 mean=+0.05 95% CI [-0.05, +0.15] (t=0.9, p=3.7e-01) = romanized x0.95 | Sinhala: gemma3-12b/bele=+0.79, gemma4-12b/bele=+0.18, llama31-8b/bele=+0.82, qwen35-9b/bele=+0.91, gemma3-12b/daks=+0.88, gemma4-12b/daks=+0.00, llama31-8b/daks=+0.62, qwen35-9b/daks=+0.17
- Q8_0-kvq4_0  excl. Sinhala: n=40 mean=-0.26 95% CI [-0.35, -0.17] (t=-5.5, p=2.7e-06) = romanized x1.29 | Sinhala: gemma3-12b/bele=+0.35, gemma4-12b/bele=+0.41, llama31-8b/bele=+0.73, qwen35-9b/bele=+0.39, gemma3-12b/daks=+0.58, gemma4-12b/daks=+0.04, llama31-8b/daks=+0.55, qwen35-9b/daks=-0.50

## 3. Residual vs full-precision competence gap (Belebele only, excl. sin/zho)

- Q4_K_M       n=20 r=-0.11 p=0.64
- Q3_K_M       n=20 r=-0.03 p=0.91
- Q2_K         n=20 r=+0.48 p=0.03
- Q8_0-kvq4_0  n=20 r=-0.15 p=0.52

## 4. Per-language table at Q3_K_M

| src      | lang   | model      |   n |   tok_ratio |   kl_ratio |   resid |   comp_gap |
|:---------|:-------|:-----------|----:|------------:|-----------:|--------:|-----------:|
| belebele | arb    | gemma3-12b | 488 |        0.64 |       0.41 |   -0.45 |       0.34 |
| belebele | arb    | gemma4-12b | 488 |        0.64 |       0.54 |   -0.17 |       0.22 |
| belebele | arb    | llama31-8b | 488 |        0.68 |       0.54 |   -0.24 |       0.45 |
| belebele | arb    | qwen35-9b  | 488 |        0.56 |       0.4  |   -0.34 |       0.41 |
| belebele | ben    | gemma3-12b | 488 |        0.68 |       0.51 |   -0.28 |       0.22 |
| belebele | ben    | gemma4-12b | 488 |        0.68 |       0.49 |   -0.33 |       0.1  |
| belebele | ben    | llama31-8b | 488 |        2.98 |       1.68 |   -0.57 |       0.34 |
| belebele | ben    | qwen35-9b  | 488 |        1.24 |       0.95 |   -0.27 |       0.22 |
| belebele | hin    | gemma3-12b | 488 |        0.79 |       0.44 |   -0.58 |       0.05 |
| belebele | hin    | gemma4-12b | 488 |        0.79 |       0.61 |   -0.26 |       0.03 |
| belebele | hin    | llama31-8b | 488 |        1.32 |       0.8  |   -0.5  |       0.11 |
| belebele | hin    | qwen35-9b  | 488 |        1.09 |       0.72 |   -0.42 |       0.06 |
| belebele | npi    | gemma3-12b | 488 |        0.89 |       0.64 |   -0.33 |       0.26 |
| belebele | npi    | gemma4-12b | 488 |        0.89 |       0.86 |   -0.04 |       0.12 |
| belebele | npi    | llama31-8b | 488 |        1.36 |       1.51 |    0.11 |       0.26 |
| belebele | npi    | qwen35-9b  | 488 |        1.22 |       1.01 |   -0.19 |       0.35 |
| belebele | sin    | gemma3-12b | 488 |        1.15 |       2    |    0.56 |       0.47 |
| belebele | sin    | gemma4-12b | 488 |        1.15 |       1.54 |    0.29 |       0.32 |
| belebele | sin    | llama31-8b | 488 |        3.88 |       7.16 |    0.61 |       0.32 |
| belebele | sin    | qwen35-9b  | 488 |        1.75 |       3.27 |    0.63 |       0.47 |
| belebele | urd    | gemma3-12b | 488 |        0.81 |       0.61 |   -0.29 |       0.19 |
| belebele | urd    | gemma4-12b | 488 |        0.81 |       0.93 |    0.14 |       0.11 |
| belebele | urd    | llama31-8b | 488 |        1.44 |       0.88 |   -0.49 |       0.27 |
| belebele | urd    | qwen35-9b  | 488 |        0.97 |       0.86 |   -0.12 |       0.24 |
| belebele | zho    | gemma3-12b | 488 |        0.97 |       0.89 |   -0.08 |      -0.01 |
| belebele | zho    | gemma4-12b | 488 |        0.97 |       0.96 |   -0.01 |      -0.01 |
| belebele | zho    | llama31-8b | 488 |        0.96 |       0.89 |   -0.08 |       0.02 |
| belebele | zho    | qwen35-9b  | 488 |        0.92 |       0.85 |   -0.07 |       0.01 |
| dakshina | bn     | gemma3-12b | 300 |        0.72 |       0.71 |   -0.01 |       0    |
| dakshina | bn     | gemma4-12b | 300 |        0.72 |       0.75 |    0.05 |       0    |
| dakshina | bn     | llama31-8b | 300 |        3.14 |       1.92 |   -0.49 |       0    |
| dakshina | bn     | qwen35-9b  | 300 |        1.29 |       0.89 |   -0.37 |       0    |
| dakshina | hi     | gemma3-12b | 300 |        0.82 |       0.6  |   -0.32 |       0    |
| dakshina | hi     | gemma4-12b | 300 |        0.82 |       0.8  |   -0.02 |       0    |
| dakshina | hi     | llama31-8b | 300 |        1.35 |       0.99 |   -0.31 |       0    |
| dakshina | hi     | qwen35-9b  | 300 |        1.15 |       0.85 |   -0.3  |       0    |
| dakshina | pa     | gemma3-12b | 300 |        1.52 |       1.26 |   -0.19 |       0    |
| dakshina | pa     | gemma4-12b | 300 |        1.52 |       1.62 |    0.07 |       0    |
| dakshina | pa     | llama31-8b | 300 |        3.89 |       2.18 |   -0.58 |       0    |
| dakshina | pa     | qwen35-9b  | 300 |        1.99 |       1.45 |   -0.32 |       0    |
| dakshina | sd     | gemma3-12b | 300 |        1.08 |       2.57 |    0.86 |       0    |
| dakshina | sd     | gemma4-12b | 300 |        1.08 |       1.56 |    0.36 |       0    |
| dakshina | sd     | llama31-8b | 300 |        1.32 |       3.7  |    1.03 |       0    |
| dakshina | sd     | qwen35-9b  | 300 |        1.29 |       1.06 |   -0.2  |       0    |
| dakshina | si     | gemma3-12b | 300 |        1.22 |       2.13 |    0.56 |       0    |
| dakshina | si     | gemma4-12b | 300 |        1.22 |       1.42 |    0.15 |       0    |
| dakshina | si     | llama31-8b | 300 |        4.1  |       5.9  |    0.36 |       0    |
| dakshina | si     | qwen35-9b  | 300 |        1.86 |       1.68 |   -0.1  |       0    |
| dakshina | ur     | gemma3-12b | 300 |        0.86 |       0.77 |   -0.11 |       0    |
| dakshina | ur     | gemma4-12b | 300 |        0.86 |       1.06 |    0.21 |       0    |
| dakshina | ur     | llama31-8b | 300 |        1.48 |       1.1  |   -0.29 |       0    |
| dakshina | ur     | qwen35-9b  | 300 |        1.01 |       0.76 |   -0.29 |       0    |
| flores   | ace    | gemma3-12b | 200 |        1.24 |       0.58 |   -0.76 |       0    |
| flores   | ace    | gemma4-12b | 200 |        1.24 |       1.65 |    0.28 |       0    |
| flores   | ace    | llama31-8b | 200 |        1.45 |       0.69 |   -0.75 |       0    |
| flores   | ace    | qwen35-9b  | 200 |        1.53 |       0.84 |   -0.6  |       0    |
| flores   | arb    | gemma3-12b | 200 |        0.64 |       0.43 |   -0.39 |       0    |
| flores   | arb    | gemma4-12b | 200 |        0.64 |       0.71 |    0.11 |       0    |
| flores   | arb    | llama31-8b | 200 |        0.68 |       0.61 |   -0.11 |       0    |
| flores   | arb    | qwen35-9b  | 200 |        0.57 |       0.37 |   -0.43 |       0    |
| flores   | bjn    | gemma3-12b | 200 |        1.57 |       0.86 |   -0.6  |       0    |
| flores   | bjn    | gemma4-12b | 200 |        1.57 |       2.02 |    0.25 |       0    |
| flores   | bjn    | llama31-8b | 200 |        1.58 |       0.74 |   -0.76 |       0    |
| flores   | bjn    | qwen35-9b  | 200 |        1.85 |       1.14 |   -0.48 |       0    |
| flores   | kas    | gemma3-12b | 200 |        1.21 |       1.56 |    0.25 |       0    |
| flores   | kas    | gemma4-12b | 200 |        1.21 |       1.54 |    0.24 |       0    |
| flores   | kas    | llama31-8b | 200 |        1.23 |       2.04 |    0.51 |       0    |
| flores   | kas    | qwen35-9b  | 200 |        1.05 |       1.05 |   -0    |       0    |
| flores   | knc    | gemma3-12b | 200 |        1.23 |       0.94 |   -0.27 |       0    |
| flores   | knc    | gemma4-12b | 200 |        1.23 |       1.84 |    0.4  |       0    |
| flores   | knc    | llama31-8b | 200 |        1.14 |       1.5  |    0.27 |       0    |
| flores   | knc    | qwen35-9b  | 200 |        1.11 |       0.74 |   -0.41 |       0    |
| flores   | min    | gemma3-12b | 200 |        1.53 |       0.72 |   -0.75 |       0    |
| flores   | min    | gemma4-12b | 200 |        1.53 |       1.98 |    0.26 |       0    |
| flores   | min    | llama31-8b | 200 |        1.67 |       0.72 |   -0.84 |       0    |
| flores   | min    | qwen35-9b  | 200 |        1.8  |       1.05 |   -0.54 |       0    |
| flores   | taq    | gemma3-12b | 200 |        2.74 |       1.69 |   -0.48 |       0    |
| flores   | taq    | gemma4-12b | 200 |        2.74 |       3.52 |    0.25 |       0    |
| flores   | taq    | llama31-8b | 200 |        4.62 |       5.29 |    0.13 |       0    |
| flores   | taq    | qwen35-9b  | 200 |        4.71 |       2.36 |   -0.69 |       0    |
