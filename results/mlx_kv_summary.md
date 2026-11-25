# MLX KV-cache cross-check (mlx-lm 0.32.2, 5 Belebele passages x 5 variants, 8-bit MLX weights, reference = unquantized KV)

Mean per-token KL on passage tokens (coarse top-32 + rest, as in the llama.cpp pipeline; exact full-vocab KL in brackets) and top-1 agreement. MLX uses affine quantization without rotation, so absolute values differ from llama.cpp's q4_0/q8_0; compare models within a mode.

| mode | gemma4-12b | gemma3-12b | qwen35-9b | Gemma-4 / gemma3-12b | Gemma-4 / qwen35-9b |
|---|---|---|---|---|---|
| kv8_all | 0.0446 [0.0507] top1 0.908 | 0.0036 [0.0039] top1 0.976 | 0.0009 [0.0010] top1 0.985 | 12.4x | 51.3x |
| kv4_all | 0.7649 [0.8647] top1 0.618 | 0.1233 [0.1331] top1 0.847 | 0.0089 [0.0102] top1 0.954 | 6.2x | 85.8x |
| kv4_all_g32 | 0.5352 [0.5997] top1 0.666 | 0.0714 [0.0768] top1 0.887 | 0.0076 [0.0085] top1 0.959 | 7.5x | 70.4x |
| kv4_global | 0.2860 [0.3262] top1 0.750 | 0.0471 [0.0506] top1 0.903 | 0.0089 [0.0102] top1 0.954 | 6.1x | 32.1x |
| kv4_sliding | 0.5173 [0.5814] top1 0.698 | 0.0856 [0.0927] top1 0.878 | n/a (no such layers) | 6.0x | n/a |
| k4_all | 0.3344 [0.3773] top1 0.743 | 0.1106 [0.1197] top1 0.851 | 0.0058 [0.0064] top1 0.960 | 3.0x | 58.0x |
| v4_all | 0.5684 [0.6473] top1 0.663 | 0.0177 [0.0191] top1 0.944 | 0.0050 [0.0058] top1 0.970 | 32.1x | 113.0x |
| kv4_all_sim | 0.7649 [0.8647] top1 0.618 | 0.1233 [0.1331] top1 0.847 | 0.0089 [0.0102] top1 0.954 | 6.2x | 85.8x |

Per variant (coarse KL):

| model | mode | eng_Latn | urd_Arab | urd_Latn | hin_Deva | hin_Latn |
|---|---|---|---|---|---|---|
| gemma4-12b | kv8_all | 0.0184 | 0.0632 | 0.0509 | 0.0540 | 0.0366 |
| gemma4-12b | kv4_all | 0.4632 | 0.8929 | 0.9611 | 0.7235 | 0.7839 |
| gemma4-12b | kv4_all_g32 | 0.3146 | 0.5840 | 0.6834 | 0.5634 | 0.5305 |
| gemma4-12b | kv4_global | 0.1509 | 0.3454 | 0.3248 | 0.3509 | 0.2579 |
| gemma4-12b | kv4_sliding | 0.3505 | 0.5429 | 0.6940 | 0.4622 | 0.5369 |
| gemma4-12b | k4_all | 0.2170 | 0.3367 | 0.4725 | 0.3074 | 0.3384 |
| gemma4-12b | v4_all | 0.3613 | 0.6638 | 0.6587 | 0.5879 | 0.5702 |
| gemma4-12b | kv4_all_sim | 0.4632 | 0.8929 | 0.9611 | 0.7235 | 0.7839 |
| gemma3-12b | kv8_all | 0.0020 | 0.0034 | 0.0054 | 0.0021 | 0.0051 |
| gemma3-12b | kv4_all | 0.0769 | 0.1141 | 0.1875 | 0.0614 | 0.1766 |
| gemma3-12b | kv4_all_g32 | 0.0638 | 0.0614 | 0.0998 | 0.0336 | 0.0983 |
| gemma3-12b | kv4_global | 0.0179 | 0.0441 | 0.0793 | 0.0211 | 0.0732 |
| gemma3-12b | kv4_sliding | 0.0521 | 0.0743 | 0.1381 | 0.0432 | 0.1202 |
| gemma3-12b | k4_all | 0.0679 | 0.0837 | 0.1678 | 0.0654 | 0.1679 |
| gemma3-12b | v4_all | 0.0095 | 0.0167 | 0.0249 | 0.0077 | 0.0297 |
| gemma3-12b | kv4_all_sim | 0.0769 | 0.1141 | 0.1875 | 0.0614 | 0.1766 |
| qwen35-9b | kv8_all | 0.0009 | 0.0009 | 0.0009 | 0.0008 | 0.0009 |
| qwen35-9b | kv4_all | 0.0061 | 0.0104 | 0.0107 | 0.0068 | 0.0106 |
| qwen35-9b | kv4_all_g32 | 0.0048 | 0.0067 | 0.0108 | 0.0093 | 0.0064 |
| qwen35-9b | kv4_global | 0.0061 | 0.0104 | 0.0107 | 0.0068 | 0.0106 |
| qwen35-9b | kv4_sliding | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| qwen35-9b | k4_all | 0.0036 | 0.0076 | 0.0068 | 0.0039 | 0.0070 |
| qwen35-9b | v4_all | 0.0032 | 0.0039 | 0.0055 | 0.0077 | 0.0049 |
| qwen35-9b | kv4_all_sim | 0.0061 | 0.0104 | 0.0107 | 0.0068 | 0.0106 |

Quantized layers per mode: {"gemma4-12b": {"kv8_all": 48, "kv4_all": 48, "kv4_all_g32": 48, "kv4_global": 8, "kv4_sliding": 40, "k4_all": 48, "v4_all": 48, "kv4_all_sim": 48}, "gemma3-12b": {"kv8_all": 48, "kv4_all": 48, "kv4_all_g32": 48, "kv4_global": 8, "kv4_sliding": 40, "k4_all": 48, "v4_all": 48, "kv4_all_sim": 48}, "qwen35-9b": {"kv8_all": 8, "kv4_all": 8, "kv4_all_g32": 8, "kv4_global": 8, "kv4_sliding": 0, "k4_all": 8, "v4_all": 8, "kv4_all_sim": 8}}

Sanity, simulated kv4 / native kv4 (coarse KL): {"gemma4-12b": 1.0, "gemma3-12b": 1.0, "qwen35-9b": 1.0}

llama.cpp (CUDA, 200 passages, q4_0/q8_0 with rotation), for comparison: {"gemma3-12b": {"Q8_0-kq4_0": 0.0654, "Q8_0-kvq4_0": 0.0742, "Q8_0-kvq8_0": 0.0035, "Q8_0-vq4_0": 0.0154}, "gemma4-12b": {"Q8_0-kq4_0": 0.1929, "Q8_0-kvq4_0": 0.3465, "Q8_0-kvq8_0": 0.0368, "Q8_0-vq4_0": 0.2335}, "qwen35-9b": {"Q8_0-kq4_0": 0.0048, "Q8_0-kvq4_0": 0.0072, "Q8_0-kvq8_0": 0.001, "Q8_0-vq4_0": 0.0039}}
