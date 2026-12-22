# Script or Token Count? Weight and KV-cache quantization on the same text in two scripts

Code and per-item results for the paper *Script or Token Count? Weight and KV-Cache Quantization on the Same Text in Two Scripts*.

We compare the same content in two scripts of the same language: Urdu in Perso-Arabic script vs Roman Urdu, Hindi/Bengali/Nepali/Sinhala in native vs Latin script, and Arabic vs Arabizi. The texts come from Belebele, Dakshina and FLORES-200. We measure how GGUF weight quantization and llama.cpp KV-cache quantization change each model's predictions, using KL divergence from a Q8_0 reference, answer flips and bits per passage. The models are Llama-3.1-8B-Instruct, Qwen3.5-9B, Gemma-3-12B-it and Gemma-4-12B-it, plus Qwen3-8B, Mistral-Nemo-12B and Gemma-3-4B-it in the replication.

No model weights are included. Every model and quantized file can be rebuilt from public Hugging Face repositories with the commands below.

## Layout
| Path | What |
|---|---|
| `src/sol/data.py` | Data loading (Belebele aligned by passage link + question number; FLORES-200; Dakshina), chat framing per model family |
| `src/sol/score.py` | Scorer: one llama.cpp forward pass per item (llama-cpp-python, `logits_all`), passage NLL, coarse KL vs reference (top-32 + rest bucket), answer-letter log-probs; KV types incl. K-only / V-only |
| `kaggle/make_kernels.py` | Generates the Kaggle kernels (quantization on CPU, scoring on T4×2). Set `SOL_KAGGLE_USER` to your account |
| `scripts/` | Subset selection (`prep_*.py`), fertility (`fertility.py`), kill test (`analyze_killtest.py`), main analysis (`analyze_main.py`, `summarize_w2.py`), figures and tables (`make_figures.py`; appendix figures redrawn at print size by `fig_appendix_r16.py`), checks (`check_numbers.py`, `check_citations.py`), MLX cross-check (`mlx_kv_check.py`) |
| `kaggle/make_kernels_ext2.py` | Kernels for the second extension: six more Dakshina languages, full-vocabulary KL and a script-matched importance matrix. Replace `KAGGLE_USER_<n>` with your account |
| `scripts/replication.py`, `scripts/ext2_analysis.py` | Analyses for the replication and the second extension; the predictions fixed before these runs are in the paper's appendix |
| `scripts/robustness_r3.py`, `robustness_r3b.py`, `flips_margin_r3.py`, `robustness_tables.py`, `within_model_r3.py`, `token_types_r3.py`, `estimand_r3.py`, `fullkl_impute_r3.py`, `fullkl_impute_boot.py`, `position_r3.py` | Robustness analyses: free-slope intercept with every language, specification curve, language fixed effects, sign-flip tests, answer flips at equal reference margin, MLX confidence intervals, the within-model passage-level slope, per-token KL by token type (needs the per-token arrays), every penalty on the free-slope estimand, a wild cluster bootstrap, full-vocabulary KL imputed from the two measured models |
| `data/evalsets/` | Item selections (Belebele keys, FLORES line indices) |
| `data/dakshina/dakshina_sel.json` | The 300 × 6 Dakshina sentence pairs used (CC BY-SA 4.0, © Google; see Roark et al., 2020) |
| `results/raw/dak2-prep/` | The 300 × 6 sentence pairs for the six added Dakshina languages (CC BY-SA 4.0, © Google) |
| `results/raw/imatx2-cpu-<model>/` | Calibration text and build details of the script-matched importance matrix (Dakshina and FLORES-200 dev splits, CC BY-SA 4.0) |
| `results/*.md, *.csv, *.json` | Aggregated results behind every number in the paper (`paper_numbers.json`) |
| `results_items.zip` (release asset) | Per-item records for every model × configuration (JSONL; no per-token arrays) |
| `paper/` | LaTeX source of the paper |
| `PREDICTIONS.md` | Every prediction fixed before the corresponding runs, word for word, with the commit that fixed it |

## Reproduce
1. **Quantize** (CPU): `python kaggle/make_kernels.py`, then push `kaggle/sol-quant-<model>`. This runs llama.cpp `llama-quantize` from BF16 GGUF, with no importance matrix, to Q4_K_M, Q3_K_M and Q2_K.
2. **Score** (GPU): push `kaggle/sol-w2-<model>` (T4×2). It installs llama-cpp-python 0.3.37 built for CUDA 13 / sm_75; the build steps are inside the kernel.
3. **Analyse:** see the next section.

## Reproduce every number in the paper from the released results
No GPU is needed. Download `results_items.zip` from this repository's latest release page (the latest release adds the full-vocabulary KL runs for Gemma-3-4B, Qwen3-8B, Mistral-Nemo and Gemma-4), then run, from the repository root:
```
pip install numpy pandas scipy statsmodels matplotlib tabulate
unzip results_items.zip -d results/raw
R=results/raw
python scripts/analyze_killtest.py $R/kill/results/full
python scripts/killtest_kl_check.py $R/kill/results/full
python scripts/analyze_main.py $R/w2-llama31/results/w2main $R/w2-qwen35/results/w2main $R/w2-gemma4/results/w2main $R/w2-gemma3/results/w2main
python scripts/summarize_w2.py
python scripts/make_figures.py
python scripts/review_analyses.py
python scripts/surprisal_matched.py
python scripts/surprisal_ci.py
python scripts/kv_split.py
python scripts/summarize_mlx.py
python scripts/replication.py
python scripts/summarize_bf16ref.py
python scripts/ext2_analysis.py
python scripts/appendix_tables.py
python scripts/robustness_r3.py
python scripts/robustness_r3b.py
python scripts/flips_margin_r3.py
python scripts/robustness_tables.py
python scripts/within_model_r3.py
python scripts/estimand_r3.py
python scripts/fullkl_impute_r3.py
python scripts/fullkl_impute_boot.py
python scripts/run9_analysis.py
python scripts/fullkl_matched.py
python scripts/run10_analysis.py
python scripts/gemma4_check_r3.py
python scripts/g4hf_compare.py
python scripts/g4sanity_summary.py
python scripts/round8_r3.py
python scripts/run11_analysis.py
python scripts/round11_r3.py
python scripts/fig_crossover_r11.py
python scripts/round12_r3.py
python scripts/round13_r3.py
python scripts/round14_r3.py
python scripts/round15_r3.py
python scripts/run11b_analysis.py
python scripts/run11b_paper.py
python scripts/run9b_gemma4.py
python scripts/robustness_tables.py
python scripts/round16_r3.py
python scripts/fig_appendix_r16.py
python scripts/check_numbers.py
```
Each script rewrites its files in `results/` and `paper/`; `git diff` then shows what changed (expected: Windows line endings and input-path header lines in some files first written on Windows, and floating-point differences in the last digits, at most about 1e-13 relative). `surprisal_matched.py` needs the per-token arrays, which are not released (about 240 MB, available on request); without them it keeps the shipped `results/surprisal_matched.csv`, from which `surprisal_ci.py` works. `position_r3.py` and `token_types_r3.py` also need the per-token arrays, so they are not in the list above; their outputs are shipped in `results/`. `check_numbers.py` traces every number in the paper sources to these files and should end with `numbers not traced automatically: 0`.

Exact versions: llama.cpp commits c0159f9c (Llama-3.1, Gemma-3 quants) and a956a852 (Qwen3.5, Gemma-4 quants, and the scorer). Both give bit-identical tensors for Llama-3.1 Q4_K_M and Q2_K (`results/quant_versioncheck.txt`).

## Data licences
- Belebele, FLORES-200 and Dakshina are CC BY-SA 4.0. The scripts download them from their original sources; only the Dakshina subsets and the calibration text are redistributed here.
- Models are used under their own licences: the Llama 3.1 Community License, Apache-2.0 for Qwen3.5, Qwen3, Mistral-Nemo and Gemma-4, and the Gemma Terms for Gemma-3.

## Licence
Code: MIT (see `LICENSE`). Results and derived data: CC BY-SA 4.0, with attribution to Belebele, FLORES-200 and Dakshina (Roark et al., 2020).

## Citation
If you use this code or the results, please cite the paper *Script or Token Count? Weight and KV-Cache Quantization on the Same Text in Two Scripts* (2026). A BibTeX entry will be added here once the paper is published.
