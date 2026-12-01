"""LaTeX tables for the review-3 robustness appendix, from committed result files only.

Inputs: results/robustness_r3.json (robustness_r3.py), results/robustness_r3b.json (robustness_r3b.py),
results/flips_margin_r3.json (flips_margin_r3.py).
Outputs: paper/tables/primary_estimand.tex, paper/tables/flips_matched.tex, paper/tables/dakshina_tokens.tex
(token ratios from results/robustness_r3_points.csv).
  python -I scripts/robustness_tables.py
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = lambda f: json.load(open(os.path.join(ROOT, "results", f), encoding="utf-8"))  # noqa: E731
A, Bb, F = R("robustness_r3.json"), R("robustness_r3b.json"), R("flips_margin_r3.json")
TAB = os.path.join(ROOT, "paper", "tables")
CFGS = [("Q4_K_M", r"\qfour"), ("Q3_K_M", r"\qthree"), ("Q2_K", r"\qtwo"), ("Q8_0-kvq4_0", "KV q4\\_0")]
SETS = [("4 original models, 8 languages", "4 models, 8 lang."), ("7 models, 8 languages", "7 models, 8 lang."),
        ("7 models, 14 languages", "7 models, 14 lang.")]


def ci(v, c, sign=True):
    f = "{:+.2f}" if sign else "{:.2f}"
    return f"{f.format(v)} [{f.format(c[0])}, {f.format(c[1])}]"


# primary estimand: intercept (free slope) and mean rho (slope 1), every language kept; FE slope; sign-flip p
L = [r"\begin{tabular}{llcccc}", r"\toprule",
     r"Set & Config & Intercept $a$ & Mean $\rho$ & Slope, language FE & Sign-flip $p$ \\", r"\midrule"]
for skey, sname in SETS:
    for i, (c, cn) in enumerate(CFGS):
        a = A["A"][f"{skey}|{c}"]
        fe = Bb["E"].get(f"{skey}|{c}")
        fl = Bb["F"][f"{skey}|{c}|included"]
        fe_txt = ci(fe["fe"], fe["fe_ci"], sign=False) if fe else "--"
        L.append(f"{sname if i == 0 else ''} & {cn} & {ci(a['intercept'], a['intercept_ci'])} & {ci(a['rho'], a['rho_ci'])} & {fe_txt} & {fl['p']:.2f} \\\\")
    L.append(r"\midrule" if skey != SETS[-1][0] else r"\bottomrule")
L.append(r"\end{tabular}")
open(os.path.join(TAB, "primary_estimand.tex"), "w", encoding="utf-8").write("\n".join(L) + "\n")

# answer flips at equal reference margin, per model, Q4_K_M and Q3_K_M
NAME = {"llama31-8b": "Llama-3.1", "qwen35-9b": "Qwen3.5", "gemma3-12b": "Gemma-3", "gemma4-12b": "Gemma-4",
        "qwen3-8b": "Qwen3-8B", "nemo-12b": "Mistral-Nemo", "gemma3-4b": "Gemma-3-4B"}
L = [r"\begin{tabular}{llcccc}", r"\toprule",
     r"Config & Model & Raw nat / rom (\%) & Standardized nat / rom (\%) & Ratio [CI] & Odds ratio at equal margin [CI] \\", r"\midrule"]
for c, cn in [("Q4_K_M", r"\qfour"), ("Q3_K_M", r"\qthree")]:
    for i, m in enumerate(NAME):
        v = F[f"all six pairs|{c}|{m}"]
        sp = v["condlogit_spline"]
        sp_txt = f"{sp['or_equal_margin']:.2f} [{sp['or_ci'][0]:.2f}, {sp['or_ci'][1]:.2f}]" if sp else "--"
        L.append(f"{cn if i == 0 else ''} & {NAME[m]} & {v['raw'][0]:.1f} / {v['raw'][1]:.1f} & {v['std'][0]:.1f} / {v['std'][1]:.1f} & "
                 f"{v['ratio']:.1f} [{v['ratio_ci'][0]:.1f}, {v['ratio_ci'][1]:.1f}] & {sp_txt} \\\\")
    L.append(r"\midrule" if c == "Q4_K_M" else r"\bottomrule")
L.append(r"\end{tabular}")
open(os.path.join(TAB, "flips_matched.tex"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("wrote primary_estimand.tex, flips_matched.tex")

# token ratios (native / romanized) of the scored runs for every Dakshina language and model
import csv  # noqa: E402
pts = [r for r in csv.DictReader(open(os.path.join(ROOT, "results", "robustness_r3_points.csv"), encoding="utf-8"))
       if r["src"] == "dakshina" and r["config"] == "Q4_K_M"]
import math  # noqa: E402
langs = ["urdu", "sindhi", "punjabi", "hindi", "bengali", "sinhala", "gujarati", "kannada", "malayalam", "marathi", "tamil", "telugu"]
tab = {(r["model"], r["language"]): math.exp(float(r["x"])) for r in pts}
L = [r"\begin{tabular}{l" + "c" * len(NAME) + "}", r"\toprule", "Language & " + " & ".join(NAME.values()) + r" \\", r"\midrule"]
for lg in langs:
    L.append(lg.capitalize() + " & " + " & ".join(f"{tab[(m, lg)]:.2f}" if (m, lg) in tab else "--" for m in NAME) + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(TAB, "dakshina_tokens.tex"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("wrote dakshina_tokens.tex")

# absolute mean per-token KL (top-32) per model, configuration and script (Belebele, six digraphic pairs)
M = Bb["M_abs"]
L = [r"\begin{tabular}{l" + "cc" * 3 + "}", r"\toprule",
     r" & \multicolumn{2}{c}{\qfour} & \multicolumn{2}{c}{\qthree} & \multicolumn{2}{c}{\qtwo} \\",
     r"Model & native & romanized & native & romanized & native & romanized \\", r"\midrule"]
for m in NAME:
    cells = [f"{M[f'{m}|{c}|{sc}']:.3f}" for c in ["Q4_K_M", "Q3_K_M", "Q2_K"] for sc in ["native", "romanized"]]
    L.append(f"{NAME[m]} & " + " & ".join(cells) + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(TAB, "abs_kl.tex"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("wrote abs_kl.tex")
