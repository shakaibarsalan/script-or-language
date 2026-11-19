# Script or Language? A digraphic natural experiment on weight and KV-cache quantization

Code and per-item results for the paper *Script or Language? A Digraphic Natural Experiment on Weight and KV-Cache Quantization*. The arXiv link will be added at release.

We compare the **same content in two scripts of the same language**: Urdu in Nastaliq vs Roman Urdu, Hindi/Bengali/Nepali/Sinhala in native vs Latin script, and Arabic vs Arabizi. The texts come from Belebele, Dakshina and FLORES-200. We measure how GGUF weight quantization and llama.cpp KV-cache quantization change each model's predictions, using KL divergence from a Q8_0 reference, answer flips and bits per passage. The models are Llama-3.1-8B-Instruct, Qwen3.5-9B, Gemma-3-12B-it and Gemma-4-12B-it.

No model weights are included. Every model and quantized file can be rebuilt from public Hugging Face repositories with the commands below.

## Layout
| Path | What |
|---|---|
| `src/sol/data.py` | Data loading (Belebele aligned by passage link + question number; FLORES-200; Dakshina), chat framing per model family |
| `src/sol/score.py` | Scorer: one llama.cpp forward pass per item (llama-cpp-python, `logits_all`), passage NLL, coarse KL vs reference (top-32 + rest bucket), answer-letter log-probs; KV types incl. K-only / V-only |
| `kaggle/make_kernels.py` | Generates the Kaggle kernels (quantization on CPU, scoring on T4×2). Set `SOL_KAGGLE_USER` to your account |
| `scripts/` | Subset selection (`prep_*.py`), fertility (`fertility.py`), kill test (`analyze_killtest.py`), main analysis (`analyze_main.py`, `summarize_w2.py`), figures and tables (`make_figures.py`), checks (`check_numbers.py`, `check_citations.py`), MLX cross-check (`mlx_kv_check.py`) |
| `data/evalsets/` | Item selections (Belebele keys, FLORES line indices) |
| `data/dakshina/dakshina_sel.json` | The 300 × 6 Dakshina sentence pairs used (CC BY-SA 4.0, © Google; see Roark et al., 2020) |
| `results/*.md, *.csv, *.json` | Aggregated results behind every number in the paper (`paper_numbers.json`) |
| `results_items.zip` (release asset) | Per-item records for every model × configuration (JSONL; no per-token arrays) |
| `paper/` | LaTeX source of the paper |

## Reproduce
1. **Quantize** (CPU): `python kaggle/make_kernels.py`, then push `kaggle/sol-quant-<model>`. This runs llama.cpp `llama-quantize` from BF16 GGUF, with **no importance matrix**, to Q4_K_M, Q3_K_M and Q2_K.
2. **Score** (GPU): push `kaggle/sol-w2-<model>` (T4×2). It installs llama-cpp-python 0.3.37 built for CUDA 13 / sm_75; the build steps are inside the kernel.
3. **Analyse:**
   ```
   python scripts/analyze_main.py <result dirs>
   python scripts/summarize_w2.py
   python scripts/make_figures.py
   ```
   Each script's docstring lists its dependencies (pandas, numpy, scipy, statsmodels, matplotlib).

Exact versions: llama.cpp commits c0159f9c (Llama-3.1, Gemma-3 quants) and a956a852 (Qwen3.5, Gemma-4 quants, and the scorer). Both give bit-identical tensors for Llama-3.1 Q4_K_M and Q2_K (`results/quant_versioncheck.txt`).

## Data licences
- Belebele, FLORES-200 and Dakshina are CC BY-SA 4.0. The scripts download them from their original sources; only the Dakshina subset is redistributed here.
- Models are used under their own licences: the Llama 3.1 Community License, Apache-2.0 for Qwen3.5 and Gemma-4, and the Gemma Terms for Gemma-3.

## Licence
Code: MIT (see `LICENSE`). Results and derived data: CC BY-SA 4.0, with attribution to Belebele, FLORES-200 and Dakshina (Roark et al., 2020).

## Citation
To be added with the arXiv identifier.
