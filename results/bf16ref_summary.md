# BF16 reference check (P5)


## llama31-8b (200 passages, 3000 items)

P5a: max over variants of KL(BF16->Q8_0)/KL(BF16->Q4_K_M) = 0.0169 (sin_Latn); vs Q3_K_M max 0.0052. Holds: True

| variant | Q8_0/Q4_K_M | Q8_0/Q3_K_M |
|---|---|---|
| arb_Arab | 0.0142 | 0.0037 |
| arb_Latn | 0.0156 | 0.0048 |
| ben_Beng | 0.0139 | 0.0037 |
| ben_Latn | 0.0139 | 0.0041 |
| eng_Latn | 0.0148 | 0.0043 |
| hin_Deva | 0.0136 | 0.0037 |
| hin_Latn | 0.0136 | 0.0039 |
| npi_Deva | 0.0140 | 0.0039 |
| npi_Latn | 0.0149 | 0.0043 |
| sin_Latn | 0.0169 | 0.0052 |
| sin_Sinh | 0.0147 | 0.0038 |
| urd_Arab | 0.0138 | 0.0038 |
| urd_Latn | 0.0129 | 0.0038 |
| zho_Hans | 0.0141 | 0.0038 |
| zho_Hant | 0.0140 | 0.0037 |

Backend (Mac Metal vs Kaggle CUDA, Q8_0): {"n_common": 3000, "max_abs_dnll": 4.828, "median_rel_dnll": 0.000785, "pred_agree": 0.982}

P5b: max |rho(BF16 ref) - rho(Q8_0 ref)| = 0.025. Holds: True

| config | pair | rho, BF16 ref | rho, Q8_0 ref | diff |
|---|---|---|---|---|
| Q4_K_M | urd | -0.599 | -0.594 | -0.005 |
| Q4_K_M | hin | -0.580 | -0.575 | -0.005 |
| Q4_K_M | ben | -0.683 | -0.685 | +0.001 |
| Q4_K_M | npi | +0.042 | +0.049 | -0.007 |
| Q4_K_M | sin | +0.440 | +0.415 | +0.025 |
| Q4_K_M | arb | -0.410 | -0.410 | +0.001 |
| Q4_K_M | zho | -0.075 | -0.079 | +0.004 |
| Q4_K_M | mean excl. sin, zho | -0.446 | -0.443 | |
| Q3_K_M | urd | -0.520 | -0.510 | -0.009 |
| Q3_K_M | hin | -0.516 | -0.509 | -0.007 |
| Q3_K_M | ben | -0.584 | -0.580 | -0.004 |
| Q3_K_M | npi | +0.088 | +0.101 | -0.013 |
| Q3_K_M | sin | +0.608 | +0.616 | -0.008 |
| Q3_K_M | arb | -0.248 | -0.247 | -0.001 |
| Q3_K_M | zho | -0.082 | -0.081 | -0.001 |
| Q3_K_M | mean excl. sin, zho | -0.356 | -0.349 | |

## qwen35-9b (200 passages, 3000 items)

P5a: max over variants of KL(BF16->Q8_0)/KL(BF16->Q4_K_M) = 0.0237 (hin_Deva); vs Q3_K_M max 0.0088. Holds: True

| variant | Q8_0/Q4_K_M | Q8_0/Q3_K_M |
|---|---|---|
| arb_Arab | 0.0115 | 0.0041 |
| arb_Latn | 0.0186 | 0.0076 |
| ben_Beng | 0.0141 | 0.0056 |
| ben_Latn | 0.0096 | 0.0037 |
| eng_Latn | 0.0130 | 0.0052 |
| hin_Deva | 0.0237 | 0.0088 |
| hin_Latn | 0.0110 | 0.0039 |
| npi_Deva | 0.0199 | 0.0079 |
| npi_Latn | 0.0107 | 0.0041 |
| sin_Latn | 0.0096 | 0.0036 |
| sin_Sinh | 0.0208 | 0.0088 |
| urd_Arab | 0.0092 | 0.0036 |
| urd_Latn | 0.0110 | 0.0040 |
| zho_Hans | 0.0091 | 0.0035 |
| zho_Hant | 0.0114 | 0.0047 |

Backend (Mac Metal vs Kaggle CUDA, Q8_0): {"n_common": 3000, "max_abs_dnll": 24.069, "median_rel_dnll": 0.001544, "pred_agree": 0.9847}

P5b: max |rho(BF16 ref) - rho(Q8_0 ref)| = 0.021. Holds: True

| config | pair | rho, BF16 ref | rho, Q8_0 ref | diff |
|---|---|---|---|---|
| Q4_K_M | urd | -0.059 | -0.039 | -0.019 |
| Q4_K_M | hin | -0.396 | -0.408 | +0.012 |
| Q4_K_M | ben | -0.229 | -0.220 | -0.009 |
| Q4_K_M | npi | -0.171 | -0.164 | -0.007 |
| Q4_K_M | sin | +0.776 | +0.755 | +0.021 |
| Q4_K_M | arb | -0.472 | -0.450 | -0.021 |
| Q4_K_M | zho | -0.135 | -0.149 | +0.015 |
| Q4_K_M | mean excl. sin, zho | -0.265 | -0.256 | |
| Q3_K_M | urd | -0.114 | -0.114 | -0.000 |
| Q3_K_M | hin | -0.439 | -0.453 | +0.014 |
| Q3_K_M | ben | -0.261 | -0.257 | -0.004 |
| Q3_K_M | npi | -0.201 | -0.203 | +0.002 |
| Q3_K_M | sin | +0.669 | +0.658 | +0.012 |
| Q3_K_M | arb | -0.336 | -0.337 | +0.001 |
| Q3_K_M | zho | -0.085 | -0.079 | -0.006 |
| Q3_K_M | mean excl. sin, zho | -0.270 | -0.273 | |

**Overall (llama31-8b, qwen35-9b):** P5a True (max 2.4%), P5b True (max |diff| 0.025).
