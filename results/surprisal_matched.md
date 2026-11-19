# R6. Per-token KL ratio native/romanized, raw vs reference-surprisal matched (log scale; <0 = romanized worse)

| config      | sample        |   n |   raw |   matched | share_matched_neg   |   mean_surprisal_nat |   mean_surprisal_rom |
|:------------|:--------------|----:|------:|----------:|:--------------------|---------------------:|---------------------:|
| Q4_K_M      | excl. Sinhala |  40 | -0.24 |     -0.13 | 30/40               |                 4.69 |                 6.68 |
| Q4_K_M      | all           |  48 | -0.15 |     -0.03 | 32/48               |                 4.57 |                 6.79 |
| Q3_K_M      | excl. Sinhala |  40 | -0.17 |     -0.08 | 28/40               |                 4.69 |                 6.68 |
| Q3_K_M      | all           |  48 | -0.08 |      0.02 | 29/48               |                 4.57 |                 6.79 |
| Q8_0-kvq4_0 | excl. Sinhala |  40 | -0.26 |     -0.14 | 29/40               |                 4.69 |                 6.68 |
| Q8_0-kvq4_0 | all           |  48 | -0.16 |     -0.04 | 30/48               |                 4.57 |                 6.79 |

Per pair at Q3_K_M:

| model      | config   | src      | lang   |   raw_logratio |   matched_logratio |   surpr_nat |   surpr_rom |
|:-----------|:---------|:---------|:-------|---------------:|-------------------:|------------:|------------:|
| llama31-8b | Q3_K_M   | belebele | urd    |          -0.49 |              -0.18 |        1.62 |        4.18 |
| llama31-8b | Q3_K_M   | belebele | hin    |          -0.5  |              -0.36 |        1.65 |        3.23 |
| llama31-8b | Q3_K_M   | belebele | ben    |          -0.57 |              -0.31 |        0.83 |        4.83 |
| llama31-8b | Q3_K_M   | belebele | npi    |           0.11 |               0.15 |        2.09 |        4.85 |
| llama31-8b | Q3_K_M   | belebele | sin    |           0.61 |               0.8  |        0.72 |        5.25 |
| llama31-8b | Q3_K_M   | belebele | arb    |          -0.24 |              -0.13 |        2.57 |        3.86 |
| llama31-8b | Q3_K_M   | dakshina | ur     |          -0.29 |              -0.08 |        2.01 |        4.54 |
| llama31-8b | Q3_K_M   | dakshina | sd     |           1.03 |               0.91 |        2.86 |        6.32 |
| llama31-8b | Q3_K_M   | dakshina | pa     |          -0.58 |              -0.41 |        0.84 |        5.68 |
| llama31-8b | Q3_K_M   | dakshina | hi     |          -0.31 |              -0.23 |        2.18 |        4.32 |
| llama31-8b | Q3_K_M   | dakshina | bn     |          -0.49 |              -0.44 |        0.95 |        5.78 |
| llama31-8b | Q3_K_M   | dakshina | si     |           0.36 |               0.5  |        0.86 |        5.94 |
| llama31-8b | Q3_K_M   | flores   | ace    |          -0.75 |              -0.78 |        4.47 |        5.43 |
| llama31-8b | Q3_K_M   | flores   | bjn    |          -0.76 |              -0.75 |        4.73 |        4.76 |
| llama31-8b | Q3_K_M   | flores   | kas    |           0.51 |               0.48 |        3.66 |        4.71 |
| llama31-8b | Q3_K_M   | flores   | knc    |           0.27 |               0.31 |        4.73 |        5.84 |
| llama31-8b | Q3_K_M   | flores   | min    |          -0.84 |              -0.85 |        4.59 |        4.49 |
| llama31-8b | Q3_K_M   | flores   | taq    |           0.13 |              -0.13 |        1.44 |        5.74 |
| llama31-8b | Q3_K_M   | flores   | arb    |          -0.11 |              -0.05 |        2.94 |        4.56 |
| qwen35-9b  | Q3_K_M   | belebele | urd    |          -0.12 |               0.05 |        2.82 |        4.65 |
| qwen35-9b  | Q3_K_M   | belebele | hin    |          -0.42 |              -0.26 |        2.43 |        3.95 |
| qwen35-9b  | Q3_K_M   | belebele | ben    |          -0.27 |              -0.06 |        2.54 |        5.38 |
| qwen35-9b  | Q3_K_M   | belebele | npi    |          -0.19 |               0.03 |        2.42 |        5.51 |
| qwen35-9b  | Q3_K_M   | belebele | sin    |           0.63 |               1.15 |        1.56 |        5.82 |
| qwen35-9b  | Q3_K_M   | belebele | arb    |          -0.34 |              -0.22 |        3.63 |        4.37 |
| qwen35-9b  | Q3_K_M   | dakshina | ur     |          -0.29 |              -0.29 |        4.38 |        6.99 |
| qwen35-9b  | Q3_K_M   | dakshina | sd     |          -0.2  |              -0.17 |        4.15 |        8.19 |
| qwen35-9b  | Q3_K_M   | dakshina | pa     |          -0.32 |              -0.3  |        2.7  |        7.95 |
| qwen35-9b  | Q3_K_M   | dakshina | hi     |          -0.3  |              -0.28 |        4.06 |        6.95 |
| qwen35-9b  | Q3_K_M   | dakshina | bn     |          -0.37 |              -0.31 |        3.7  |        8.4  |
| qwen35-9b  | Q3_K_M   | dakshina | si     |          -0.1  |              -0.05 |        2.84 |        8.01 |
| qwen35-9b  | Q3_K_M   | flores   | ace    |          -0.6  |              -0.54 |        5.45 |        7.68 |
| qwen35-9b  | Q3_K_M   | flores   | bjn    |          -0.48 |              -0.46 |        5.87 |        7.61 |
| qwen35-9b  | Q3_K_M   | flores   | kas    |          -0    |               0.01 |        5.41 |        6.03 |
| qwen35-9b  | Q3_K_M   | flores   | knc    |          -0.41 |              -0.43 |        5.7  |        7.23 |
| qwen35-9b  | Q3_K_M   | flores   | min    |          -0.54 |              -0.52 |        5.79 |        7.24 |
| qwen35-9b  | Q3_K_M   | flores   | taq    |          -0.69 |              -0.39 |        1.79 |        7.27 |
| qwen35-9b  | Q3_K_M   | flores   | arb    |          -0.43 |              -0.38 |        4.54 |        6.8  |
| gemma4-12b | Q3_K_M   | belebele | urd    |           0.14 |               0.16 |        8    |        8.84 |
| gemma4-12b | Q3_K_M   | belebele | hin    |          -0.26 |              -0.25 |        6.87 |        7.72 |
| gemma4-12b | Q3_K_M   | belebele | ben    |          -0.33 |              -0.32 |        8.29 |        8.95 |
| gemma4-12b | Q3_K_M   | belebele | npi    |          -0.04 |              -0    |        8.07 |        8.96 |
| gemma4-12b | Q3_K_M   | belebele | sin    |           0.29 |               0.38 |        6.63 |        9.47 |
| gemma4-12b | Q3_K_M   | belebele | arb    |          -0.17 |              -0.12 |        6.28 |        7.63 |
| gemma4-12b | Q3_K_M   | dakshina | ur     |           0.21 |               0.21 |       11.13 |       10.51 |
| gemma4-12b | Q3_K_M   | dakshina | sd     |           0.36 |               0.37 |       11.66 |       11.96 |
| gemma4-12b | Q3_K_M   | dakshina | pa     |           0.07 |               0.07 |       11.71 |       12.1  |
| gemma4-12b | Q3_K_M   | dakshina | hi     |          -0.02 |              -0.01 |        9.88 |       10.33 |
| gemma4-12b | Q3_K_M   | dakshina | bn     |           0.05 |               0.04 |       11.73 |       11.52 |
| gemma4-12b | Q3_K_M   | dakshina | si     |           0.15 |               0.14 |       11.93 |       11.54 |
| gemma4-12b | Q3_K_M   | flores   | ace    |           0.28 |               0.28 |       10.59 |       11.6  |
| gemma4-12b | Q3_K_M   | flores   | bjn    |           0.25 |               0.25 |       10.55 |       11.04 |
| gemma4-12b | Q3_K_M   | flores   | kas    |           0.24 |               0.23 |       11.59 |       11.56 |
| gemma4-12b | Q3_K_M   | flores   | knc    |           0.4  |               0.4  |       10.6  |       11.65 |
| gemma4-12b | Q3_K_M   | flores   | min    |           0.26 |               0.25 |       10.58 |       10.98 |
| gemma4-12b | Q3_K_M   | flores   | taq    |           0.25 |               0.27 |       10.94 |       12.06 |
| gemma4-12b | Q3_K_M   | flores   | arb    |           0.11 |               0.13 |        8.77 |        9.93 |
| gemma3-12b | Q3_K_M   | belebele | urd    |          -0.29 |              -0.2  |        3.86 |        5.42 |
| gemma3-12b | Q3_K_M   | belebele | hin    |          -0.58 |              -0.52 |        3.61 |        4.68 |
| gemma3-12b | Q3_K_M   | belebele | ben    |          -0.28 |              -0.17 |        5.38 |        6.03 |
| gemma3-12b | Q3_K_M   | belebele | npi    |          -0.33 |              -0.18 |        4.05 |        6.12 |
| gemma3-12b | Q3_K_M   | belebele | sin    |           0.56 |               0.79 |        3.32 |        6.29 |
| gemma3-12b | Q3_K_M   | belebele | arb    |          -0.45 |              -0.3  |        3.5  |        4.36 |
| gemma3-12b | Q3_K_M   | dakshina | ur     |          -0.11 |              -0.06 |        4.71 |        5.69 |
| gemma3-12b | Q3_K_M   | dakshina | sd     |           0.86 |               0.95 |        4.6  |        7.35 |
| gemma3-12b | Q3_K_M   | dakshina | pa     |          -0.19 |               0.01 |        3.09 |        6.82 |
| gemma3-12b | Q3_K_M   | dakshina | hi     |          -0.32 |              -0.26 |        4.88 |        5.54 |
| gemma3-12b | Q3_K_M   | dakshina | bn     |          -0.01 |               0.1  |        5.94 |        6.54 |
| gemma3-12b | Q3_K_M   | dakshina | si     |           0.56 |               0.72 |        3.95 |        6.77 |
| gemma3-12b | Q3_K_M   | flores   | ace    |          -0.76 |              -0.77 |        5.94 |        6.23 |
| gemma3-12b | Q3_K_M   | flores   | bjn    |          -0.6  |              -0.64 |        5.8  |        6.12 |
| gemma3-12b | Q3_K_M   | flores   | kas    |           0.25 |               0.26 |        5.87 |        6.94 |
| gemma3-12b | Q3_K_M   | flores   | knc    |          -0.27 |              -0.12 |        5.05 |        6.99 |
| gemma3-12b | Q3_K_M   | flores   | min    |          -0.75 |              -0.8  |        5.89 |        5.71 |
| gemma3-12b | Q3_K_M   | flores   | taq    |          -0.48 |              -0.31 |        3.02 |        7.08 |
| gemma3-12b | Q3_K_M   | flores   | arb    |          -0.39 |              -0.23 |        3.66 |        4.7  |
