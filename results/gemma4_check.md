# Gemma-4 check (review 8)

Reference NLL per passage token (Q8_0; Belebele chat-framed, Dakshina plain text):

| Model | Bel. eng | Bel. native | Bel. romanized | Dak. native | Dak. romanized |
|---|---|---|---|---|---|
| llama31-8b | 2.63 | 1.38 | 4.37 | 1.25 | 5.47 |
| qwen35-9b | 3.12 | 2.60 | 4.94 | 3.45 | 7.78 |
| gemma3-12b | 3.80 | 3.90 | 5.45 | 4.31 | 6.49 |
| gemma4-12b | 5.67 | 7.25 | 8.57 | 11.46 | 11.36 |
| qwen3-8b | 2.96 | 1.61 | 4.97 | 1.92 | 7.02 |
| nemo-12b | 2.55 | 1.67 | 4.69 | 2.20 | 5.96 |
| gemma3-4b | 4.25 | 4.53 | 6.39 | 5.60 | 7.61 |

Passage KL per token vs answer-letter KL (Belebele):

| Model | Config | Script | passage KL/token | answer KL (mean) | Spearman (items) |
|---|---|---|---|---|---|
| llama31-8b | Q4_K_M | eng | 0.019 | 0.0237 | 0.09 |
| llama31-8b | Q4_K_M | nat | 0.031 | 0.0590 | 0.17 |
| llama31-8b | Q4_K_M | rom | 0.043 | 0.0411 | 0.16 |
| llama31-8b | Q3_K_M | eng | 0.062 | 0.0572 | 0.08 |
| llama31-8b | Q3_K_M | nat | 0.117 | 0.1371 | 0.21 |
| llama31-8b | Q3_K_M | rom | 0.142 | 0.1014 | 0.18 |
| qwen35-9b | Q4_K_M | eng | 0.053 | 0.0136 | 0.07 |
| qwen35-9b | Q4_K_M | nat | 0.076 | 0.0320 | 0.02 |
| qwen35-9b | Q4_K_M | rom | 0.085 | 0.0485 | 0.09 |
| qwen35-9b | Q3_K_M | eng | 0.127 | 0.0964 | -0.02 |
| qwen35-9b | Q3_K_M | nat | 0.191 | 0.2039 | 0.01 |
| qwen35-9b | Q3_K_M | rom | 0.218 | 0.2116 | 0.06 |
| gemma3-12b | Q4_K_M | eng | 0.091 | 0.0462 | -0.01 |
| gemma3-12b | Q4_K_M | nat | 0.125 | 0.1488 | 0.10 |
| gemma3-12b | Q4_K_M | rom | 0.174 | 0.4373 | -0.11 |
| gemma3-12b | Q3_K_M | eng | 0.222 | 0.1372 | 0.02 |
| gemma3-12b | Q3_K_M | nat | 0.330 | 0.3980 | 0.10 |
| gemma3-12b | Q3_K_M | rom | 0.427 | 1.0207 | -0.08 |
| gemma4-12b | Q4_K_M | eng | 0.486 | 0.0540 | 0.03 |
| gemma4-12b | Q4_K_M | nat | 0.916 | 0.1865 | 0.15 |
| gemma4-12b | Q4_K_M | rom | 1.084 | 0.4510 | 0.06 |
| gemma4-12b | Q3_K_M | eng | 1.185 | 0.1105 | 0.04 |
| gemma4-12b | Q3_K_M | nat | 1.981 | 0.3027 | 0.15 |
| gemma4-12b | Q3_K_M | rom | 2.099 | 0.7739 | 0.00 |
| qwen3-8b | Q4_K_M | eng | 0.040 | 0.0431 | -0.05 |
| qwen3-8b | Q4_K_M | nat | 0.054 | 0.1561 | 0.02 |
| qwen3-8b | Q4_K_M | rom | 0.081 | 0.1997 | -0.10 |
| qwen3-8b | Q3_K_M | eng | 0.145 | 0.1712 | 0.00 |
| qwen3-8b | Q3_K_M | nat | 0.197 | 0.4466 | 0.02 |
| qwen3-8b | Q3_K_M | rom | 0.285 | 0.5300 | -0.10 |
| nemo-12b | Q4_K_M | eng | 0.022 | 0.0146 | -0.01 |
| nemo-12b | Q4_K_M | nat | 0.035 | 0.0430 | 0.22 |
| nemo-12b | Q4_K_M | rom | 0.044 | 0.0307 | 0.09 |
| nemo-12b | Q3_K_M | eng | 0.071 | 0.0645 | 0.04 |
| nemo-12b | Q3_K_M | nat | 0.128 | 0.1884 | 0.18 |
| nemo-12b | Q3_K_M | rom | 0.149 | 0.1090 | 0.14 |
| gemma3-4b | Q4_K_M | eng | 0.124 | 0.2922 | -0.07 |
| gemma3-4b | Q4_K_M | nat | 0.259 | 0.8489 | 0.19 |
| gemma3-4b | Q4_K_M | rom | 0.279 | 1.4653 | -0.11 |
| gemma3-4b | Q3_K_M | eng | 0.299 | 0.8674 | -0.04 |
| gemma3-4b | Q3_K_M | nat | 0.660 | 1.9360 | 0.19 |
| gemma3-4b | Q3_K_M | rom | 0.681 | 2.5710 | -0.03 |
