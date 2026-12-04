"""Appendix "Additional results" tables, from committed result files only (no raw outputs needed).

Inputs: results/pairs_itemlevel.csv (per-passage KL and token counts, all models/configs) and results/review_numbers.json
(answer flips by reference margin, from scripts/review_analyses.py).
Outputs: results/appendix_numbers.json, results/appendix_tables.md, and paper/tables/{rho_by_language,flores_pairs,flips_margin}.tex.
rho is computed exactly as in scripts/review_analyses.py (ratio of sums per language x model x dataset x config), and the
script asserts that its means reproduce the R2/R3 numbers used in the main text.
  python -I scripts/appendix_tables.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")
MODELS = ["llama31-8b", "qwen35-9b", "gemma3-12b", "gemma4-12b"]
MEAN_MODELS = ["llama31-8b", "qwen35-9b", "gemma3-12b"]  # review round 12: means without Gemma-4 (passage-KL validity rule)
MNAME = {"llama31-8b": "Llama-3.1", "qwen35-9b": "Qwen3.5", "gemma3-12b": "Gemma-3", "gemma4-12b": "Gemma-4"}
CFG = ["Q4_K_M", "Q3_K_M", "Q8_0-kvq4_0"]
CNAME = {"Q4_K_M": r"\qfour", "Q3_K_M": r"\qthree", "Q8_0-kvq4_0": "KV q4\\_0"}
LANG = {"urd": "Urdu", "ur": "Urdu", "hin": "Hindi", "hi": "Hindi", "ben": "Bengali", "bn": "Bengali", "npi": "Nepali",
        "sin": "Sinhala", "si": "Sinhala", "arb": "Arabic", "sd": "Sindhi", "pa": "Punjabi", "zho": "Chinese"}
ROWS_MAIN = [("belebele", l) for l in ["urd", "hin", "ben", "npi", "arb", "sin"]] + \
            [("dakshina", l) for l in ["ur", "hi", "bn", "pa", "sd", "si"]]
FLORES = [("ace", "Arab / Latn$^\\ast$"), ("bjn", "Arab / Latn$^\\ast$"), ("min", "Arab / Latn$^\\ast$"),
          ("knc", "Arab / Latn"), ("arb", "Arab / Latn"), ("taq", "Tfng / Latn"), ("kas", "Arab / Deva")]
FNAME = {"ace": "Acehnese", "bjn": "Banjar", "min": "Minangkabau", "knc": "Central Kanuri", "arb": "Arabic",
         "taq": "Tamasheq", "kas": "Kashmiri"}

t = pd.read_csv(os.path.join(ROOT, "results", "pairs_itemlevel.csv"), dtype={"key": str})
g = t.groupby(["src", "lang", "model", "config"]).agg(tn=("tok_nat", "sum"), tr=("tok_rom", "sum"),
                                                     kn=("kl_nat", "sum"), kr=("kl_rom", "sum")).reset_index()
g["rho"] = np.log(g.kn / g.kr) - np.log(g.tn / g.tr)
R = {(s, l, m, c): float(v) for s, l, m, c, v in zip(g.src, g.lang, g.model, g.config, g.rho)}
rev = json.load(open(os.path.join(ROOT, "results", "review_numbers.json"), encoding="utf-8"))

# consistency with the main-text numbers (R2 means over 40 points excl. Sinhala; R3 FLORES means over models)
for c in CFG:
    pts = [R[(s, l, m, c)] for s, l in ROWS_MAIN if l not in ("sin", "si") for m in MODELS]
    assert len(pts) == 40 and round(np.mean(pts), 2) == rev["rho"][f"{c}|excl. Sinhala"]["mean"], c
    for l, _ in FLORES:
        assert round(np.mean([R[("flores", l, m, c)] for m in MODELS]), 2) == rev["flores_rho"][f"{l}|{c}"], (l, c)

N = {"rho_main": {}, "rho_flores": {}}
for s, l in ROWS_MAIN:
    N["rho_main"][f"{s}|{l}"] = {**{f"{m}|Q3_K_M": round(R[(s, l, m, "Q3_K_M")], 2) for m in MODELS},
                                 **{f"mean|{c}": round(float(np.mean([R[(s, l, m, c)] for m in MEAN_MODELS])), 2) for c in CFG}}
for l, _ in FLORES:
    N["rho_flores"][l] = {**{f"{m}|Q3_K_M": round(R[("flores", l, m, "Q3_K_M")], 2) for m in MODELS},
                          **{f"mean|{c}": round(float(np.mean([R[("flores", l, m, c)] for m in MEAN_MODELS])), 2) for c in CFG}}
json.dump(N, open(os.path.join(ROOT, "results", "appendix_numbers.json"), "w", encoding="utf-8"), indent=1)


def f2(x):
    return f"${x:+.2f}$".replace("+0.00", "0.00").replace("-0.00", "0.00")


def rho_table(rows, key, label_fn):
    head = (r"\begin{tabular}{l" + "r" * 7 + "}\n\\toprule\n"
            r" & \multicolumn{4}{c}{\qthree, per model} & \multicolumn{3}{c}{mean without Gemma-4} \\" + "\n"
            r"\cmidrule(lr){2-5}\cmidrule(lr){6-8}" + "\n"
            " & " + " & ".join(MNAME[m] for m in MODELS) + " & " + " & ".join(CNAME[c] for c in CFG) + r" \\" + "\n\\midrule\n")
    body = ""
    for r in rows:
        d = N[key][r]
        body += label_fn(r) + " & " + " & ".join(f2(d[f"{m}|Q3_K_M"]) for m in MODELS) + " & " + \
            " & ".join(f2(d[f"mean|{c}"]) for c in CFG) + r" \\" + "\n"
    return head + body + "\\bottomrule\n\\end{tabular}\n"


def main_label(r):
    s, l = r.split("|")
    return f"{LANG[l]} ({'Belebele' if s == 'belebele' else 'Dakshina'})"


T1 = rho_table([f"{s}|{l}" for s, l in ROWS_MAIN], "rho_main", main_label)
T2 = rho_table([l for l, _ in FLORES], "rho_flores", lambda l: f"{FNAME[l]} ({dict(FLORES)[l]})")

fl = rev["flips"]
T3 = "\\begin{tabular}{llrlrlrl}\n\\toprule\n" + \
     r" & & \multicolumn{2}{c}{all items} & \multicolumn{2}{c}{margin $\ge 0.5$ in both} & \multicolumn{2}{c}{margin $< 0.5$ in both} \\" + "\n" + \
     r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}" + "\n" + \
     r"Config & Model & $n$ & native / romanized & $n$ & native / romanized & $n$ & native / romanized \\" + "\n\\midrule\n"
for c in CFG:
    for i, m in enumerate(MODELS):
        d = fl[f"{m}|{c}"]
        hi, lo = d["hi_margin"], d["lo_margin"]
        lo_s = f"{lo['nat']:.1f} / {lo['rom']:.1f}" if lo["n"] >= 10 else "n/a"
        T3 += (CNAME[c] if i == 0 else "") + f" & {MNAME[m]} & {d['n']:,} & {d['nat']:.1f} / {d['rom']:.1f} & " \
              f"{hi['n']:,} & {hi['nat']:.1f} / {hi['rom']:.1f} & {lo['n']:,} & {lo_s} \\\\\n"
    if c != CFG[-1]:
        T3 += "\\midrule\n"
T3 += "\\bottomrule\n\\end{tabular}\n"

for name, tex in [("rho_by_language", T1), ("flores_pairs", T2), ("flips_margin", T3)]:
    open(os.path.join(ROOT, "paper", "tables", f"{name}.tex"), "w", encoding="utf-8").write(
        "% generated by scripts/appendix_tables.py; do not edit by hand\n" + tex)
md = ["# Appendix tables (auto-generated by scripts/appendix_tables.py)", "", "## rho by language x dataset", "```", T1, "```",
      "## FLORES pairs", "```", T2, "```", "## Flips by reference margin", "```", T3, "```"]
open(os.path.join(ROOT, "results", "appendix_tables.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
print("\n".join(md))
