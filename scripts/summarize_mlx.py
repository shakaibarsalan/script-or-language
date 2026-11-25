"""Summarize the MLX KV-cache cross-check (scripts/mlx_kv_check.py, run on the Mac) next to the llama.cpp numbers.

Reads results/mlx_kv_<family>_n<N>.json for gemma4, gemma3 and qwen35 and writes results/mlx_kv_summary.json and
results/mlx_kv_summary.md: mean per-token KL (coarse top-32 and exact full-vocab) and top-1 agreement per model and
mode, Gemma-4's ratio to Gemma-3 (same tokenizer) and to Qwen3.5, the K-only / V-only split, and the native vs
simulated kv4 sanity check.
  python -I scripts/summarize_mlx.py [--n 5]
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")
REPO = {"gemma4": "mlx-community/gemma-4-12B-it-8bit", "gemma3": "mlx-community/gemma-3-12b-it-8bit",
        "qwen35": "mlx-community/Qwen3.5-9B-8bit"}
NAME = {"gemma4": "gemma4-12b", "gemma3": "gemma3-12b", "qwen35": "qwen35-9b"}

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=5)
a = ap.parse_args()
runs = {}
for fam in REPO:
    p = os.path.join(ROOT, "results", f"mlx_kv_{fam}_n{a.n}.json")
    if os.path.exists(p):
        runs[fam] = json.load(open(p, encoding="utf-8"))
if "gemma4" not in runs:
    sys.exit("no Gemma-4 MLX run yet")
modes = list(runs["gemma4"]["summary"])
S = {"n_passages": a.n, "variants": [v for v in runs["gemma4"]["summary"][modes[0]] if v != "all"],
     "runtime": {f: {"mlx_lm": r["mlx_lm"], "mlx": r["mlx"], "weights": REPO[f]} for f, r in runs.items()},
     "kl": {}, "kl_full": {}, "top1": {}, "ratio_gemma4_over": {}, "sanity_native_vs_sim_kv4": {}, "quantized_layers": {}}
for f, r in runs.items():
    m = NAME[f]
    S["kl"][m] = {k: v["all"]["kl_top"] for k, v in r["summary"].items()}
    S["kl_full"][m] = {k: v["all"]["kl_full"] for k, v in r["summary"].items()}
    S["top1"][m] = {k: v["all"]["top1"] for k, v in r["summary"].items()}
    S["quantized_layers"][m] = {k: len(v) for k, v in r["quantized_layers"].items()}
    if "kv4_all" in r["summary"] and "kv4_all_sim" in r["summary"]:
        x, y = r["summary"]["kv4_all"]["all"]["kl_top"], r["summary"]["kv4_all_sim"]["all"]["kl_top"]
        S["sanity_native_vs_sim_kv4"][m] = round(y / x, 3) if x else None
g4 = S["kl"]["gemma4-12b"]
for f in runs:
    if f == "gemma4":
        continue
    o = S["kl"][NAME[f]]
    S["ratio_gemma4_over"][NAME[f]] = {k: round(g4[k] / o[k], 1) for k in g4 if k in o and o[k] > 0}
# llama.cpp numbers from the paper, for the side-by-side table
pn = json.load(open(os.path.join(ROOT, "results", "paper_numbers.json"), encoding="utf-8"))
S["llamacpp_kv_kl"] = {m: pn["kv_kl"][m] for m in pn["kv_kl"] if m in S["kl"]}
json.dump(S, open(os.path.join(ROOT, "results", "mlx_kv_summary.json"), "w", encoding="utf-8"), indent=1)

L = [f"# MLX KV-cache cross-check (mlx-lm {runs['gemma4']['mlx_lm']}, {a.n} Belebele passages x "
     f"{len(S['variants'])} variants, 8-bit MLX weights, reference = unquantized KV)\n",
     "Mean per-token KL on passage tokens (coarse top-32 + rest, as in the llama.cpp pipeline; exact full-vocab KL in "
     "brackets) and top-1 agreement. MLX uses affine quantization without rotation, so absolute values differ from "
     "llama.cpp's q4_0/q8_0; compare models within a mode.\n",
     "| mode | " + " | ".join(S["kl"]) + " | " + " | ".join(f"Gemma-4 / {m}" for m in S["ratio_gemma4_over"]) + " |",
     "|---|" + "---|" * (len(S["kl"]) + len(S["ratio_gemma4_over"]))]
for k in modes:
    cells = [f"{S['kl'][m].get(k, float('nan')):.4f} [{S['kl_full'][m].get(k, float('nan')):.4f}] top1 "
             f"{S['top1'][m].get(k, float('nan')):.3f}" if S["quantized_layers"][m].get(k) else "n/a (no such layers)"
             for m in S["kl"]]
    rat = [f"{S['ratio_gemma4_over'][m][k]}x" if k in S["ratio_gemma4_over"][m] else "n/a" for m in S["ratio_gemma4_over"]]
    L.append(f"| {k} | " + " | ".join(cells) + " | " + " | ".join(rat) + " |")
L.append("\nPer variant (coarse KL):\n")
L.append("| model | mode | " + " | ".join(S["variants"]) + " |")
L.append("|---|---|" + "---|" * len(S["variants"]))
for f, r in runs.items():
    for k in modes:
        L.append(f"| {NAME[f]} | {k} | " + " | ".join(f"{r['summary'][k][v]['kl_top']:.4f}" for v in S["variants"]) + " |")
L.append("\nQuantized layers per mode: " + json.dumps(S["quantized_layers"]))
L.append("\nSanity, simulated kv4 / native kv4 (coarse KL): " + json.dumps(S["sanity_native_vs_sim_kv4"]))
L.append("\nllama.cpp (CUDA, 200 passages, q4_0/q8_0 with rotation), for comparison: " + json.dumps(S["llamacpp_kv_kl"]))
open(os.path.join(ROOT, "results", "mlx_kv_summary.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
