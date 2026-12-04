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
        fe_txt = ci(fe["fe"], fe["fe_ci"], sign=False) if fe else "n/a"
        L.append(f"{sname if i == 0 else ''} & {cn} & {ci(a['intercept'], a['intercept_ci'])} & {ci(a['rho'], a['rho_ci'])} & {fe_txt} & {fl['p']:.2f} \\\\")
    L.append(r"\midrule" if skey != SETS[-1][0] else r"\bottomrule")
L.append(r"\end{tabular}")
open(os.path.join(TAB, "with_gemma4.tex"), "w", encoding="utf-8").write("\n".join(L) + "\n")  # round 11: sets with Gemma-4

# answer flips at equal reference margin, per model, Q4_K_M and Q3_K_M
NAME = {"llama31-8b": "Llama-3.1", "qwen35-9b": "Qwen3.5", "gemma3-12b": "Gemma-3", "gemma4-12b": "Gemma-4",
        "qwen3-8b": "Qwen3-8B", "nemo-12b": "Mistral-Nemo", "gemma3-4b": "Gemma-3-4B"}
L = [r"\begin{tabular}{llccccc}", r"\toprule",
     r"Config & Model & Raw nat / rom (\%) & Standardized nat / rom (\%) & Ratio [CI] & OR, prob.\ margin [CI] & OR, log-odds margin [CI] \\", r"\midrule"]
for c, cn in [("Q4_K_M", r"\qfour"), ("Q3_K_M", r"\qthree")]:
    for i, m in enumerate(NAME):
        v = F[f"all six pairs|{c}|{m}"]
        sp = v["condlogit_spline"]
        sp_txt = f"{sp['or_equal_margin']:.2f} [{sp['or_ci'][0]:.2f}, {sp['or_ci'][1]:.2f}]" if sp else "n/a"
        lo = F.get(f"logodds|{c}|{m}")
        sp_txt += " & " + (f"{lo['or_equal_margin']:.2f} [{lo['or_ci'][0]:.2f}, {lo['or_ci'][1]:.2f}]" if lo else "n/a")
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
    L.append(lg.capitalize() + " & " + " & ".join(f"{tab[(m, lg)]:.2f}" if (m, lg) in tab else "n/a" for m in NAME) + r" \\")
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

# ---- review round 8: estimates without Gemma-4, Gemma-4 check, accuracy drops with CIs
R8, G4 = R("round8.json"), R("gemma4_check.json")
L = [r"\begin{tabular}{llcccc}", r"\toprule",
     r"Set & Config & Intercept $a$ [CI] & Wild $p$ & FE slope [CI] & Wild $p$ (slope $=1$) \\", r"\midrule"]
S8 = [("6 models, 14 languages", "6 models, 14 lang."), ("6 models, 8 languages", "6 models, 8 lang."), ("3 original models, 8 languages", "3 models, 8 lang.")]
for i_s, (skey, sname) in enumerate(S8):
    for i, (c, cn) in enumerate(CFGS):
        v = R8["A"][f"{skey}|{c}"]
        pf = lambda x: "$<$0.001" if x < 0.001 else (f"{x:.3f}" if x < 0.01 else f"{x:.2f}")  # noqa: E731
        L.append(f"{sname if i == 0 else ''} & {cn} & {ci(v['intercept'], v['intercept_ci'])} & {pf(v['wild_p'])} & {ci(v['fe'], v['fe_ci'], sign=False)} & {pf(v['fe_p1'])} \\\\")
    L.append(r"\midrule" if i_s < len(S8) - 1 else r"\bottomrule")
L.append(r"\end{tabular}")
open(os.path.join(TAB, "primary_estimand.tex"), "w", encoding="utf-8").write("\n".join(L) + "\n")  # round 11: primary = without Gemma-4

L = [r"\begin{tabular}{lccccccccc}", r"\toprule",
     r" & \multicolumn{5}{c}{Reference NLL per token (nats)} & \multicolumn{2}{c}{Passage KL / token, \qfour} & \multicolumn{2}{c}{Answer KL, \qfour} \\",
     r"Model & Bel.\ eng & Bel.\ nat & Bel.\ rom & Dak.\ nat & Dak.\ rom & nat & rom & nat & rom \\", r"\midrule"]
for m in NAME:
    n = G4[f"{m}|nll_ref"]
    cells = [f"{n[k]:.2f}" for k in ["belebele|eng", "belebele|nat", "belebele|rom", "dakshina|nat", "dakshina|rom"]]
    cells += [f"{G4[f'{m}|Q4_K_M|{sc}']['passage_kl_per_token']:.3f}" for sc in ["nat", "rom"]]
    cells += [f"{G4[f'{m}|Q4_K_M|{sc}']['answer_kl_mean']:.3f}" for sc in ["nat", "rom"]]
    L.append(f"{NAME[m]} & " + " & ".join(cells) + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(TAB, "gemma4_check.tex"), "w", encoding="utf-8").write("\n".join(L) + "\n")

L = [r"\begin{tabular}{llcccc}", r"\toprule",
     r"Config & Model & Native drop [CI] & Romanized drop [CI] & Rom.\ $-$ nat.\ [CI] & Share of above-chance lost, nat / rom (\%) \\", r"\midrule"]
for c, cn in [("Q4_K_M", r"\qfour"), ("Q3_K_M", r"\qthree")]:
    for i, m in enumerate(NAME):
        v = R8["D"][f"{m}|{c}"]; rel = F[f"accuracy|{m}"][f"drop_rel|{c}"]
        f1 = lambda a, b: f"{a:.1f} [{b[0]:.1f}, {b[1]:.1f}]"  # noqa: E731
        L.append(f"{cn if i == 0 else ''} & {NAME[m]} & {f1(v['native'], v['native_ci'])} & {f1(v['romanized'], v['romanized_ci'])} & "
                 f"{v['diff']:+.1f} [{v['diff_ci'][0]:+.1f}, {v['diff_ci'][1]:+.1f}] & {rel['native']:.1f} / {rel['romanized']:.1f} \\\\")
    L.append(r"\midrule" if c == "Q4_K_M" else r"\bottomrule")
L.append(r"\end{tabular}")
open(os.path.join(TAB, "acc_drop.tex"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("wrote primary_estimand.tex (without Gemma-4), gemma4_check.tex, acc_drop.tex")

# ---- review round 11: headline tests with wild p and Holm adjustment (main text); round 14: wild-inverted CIs
R11, R14, RB = R("round11.json"), R("round14.json"), R("run11b_paper.json")  # run 11b (3 Dec): six measured full-KL models, 200 passages
WI = R14["A"]
a6 = R8["A"]["6 models, 14 languages|Q4_K_M"]; q2 = R8["A"]["6 models, 14 languages|Q2_K"]; f6 = RB["A"]["Q4_K_M"]["yf"]
kv = R11["A"]["6 models, 14 languages"]; H = RB["B"]  # Holm with the six-model full-KL test in the family
pf = lambda x: "$<$0.001" if x < 0.001 else f"{x:.3f}"  # noqa: E731
rows = [("Slope within language (H$_0$: 1)", "top-32, \\qfour", ci(a6["fe"], WI["fe_slope_q4"]["ci"], sign=False), "within-language slope = 1 (Q4_K_M, top-32, 6 models, 14 languages)"),
        ("Intercept", "top-32, \\qfour", ci(a6["intercept"], WI["intercept_top32_q4"]["ci"]), "top-32 intercept = 0 (Q4_K_M, 6 models, 14 languages)"),
        ("Intercept", "full KL, \\qfour$^{a}$", ci(f6["intercept"], f6["ci"]), "full-KL intercept = 0 (Q4_K_M, 6 measured models, 200 passages)"),
        ("Intercept", "top-32, \\qtwo", ci(q2["intercept"], WI["intercept_top32_q2"]["ci"]), "top-32 intercept = 0 at Q2_K (6 models, 14 languages)"),
        ("Slope, KV q4\\_0 $-$ \\qfour", "top-32", ci(kv["slope_diff"], WI["kv_minus_q4_slope"]["ci"]), "KV q4_0 minus Q4_K_M within-language slope = 0 (6 models, 14 languages)")]
L = [r"\begin{tabular}{llccc}", r"\toprule", r"Estimand & Metric & Estimate [95\% wild CI] & Wild $p$ & Holm $p$ \\", r"\midrule"]
for name, met, est, key in rows:
    L.append(f"{name} & {met} & {est} & {pf(H[key]['p'])} & {pf(H[key]['holm'])} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(TAB, "headline.tex"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("wrote headline.tex")

# ---- review round 12: FLORES token ratios (all four original models) with rho means WITHOUT Gemma-4
E3, R12 = R("estimand_r3.json"), R("round12.json")
FNAME = {"ace": "Acehnese (Arab / Latn$^\\ast$)", "bjn": "Banjar (Arab / Latn$^\\ast$)", "min": "Minangkabau (Arab / Latn$^\\ast$)",
         "knc": "Kanuri (Arab / Latn)", "kas": "Kashmiri (Arab / Deva)", "taq": "Tamasheq (Tfng / Latn)", "arb": "Arabic (Arab / Latn)"}
ORIG4 = ["llama31-8b", "qwen35-9b", "gemma3-12b", "gemma4-12b"]
L = [r"\begin{tabular}{lccccrr}", r"\toprule",
     r"Pair & Llama-3.1 & Qwen3.5 & Gemma-3 & Gemma-4 & $\rho$ & $\rho$ adj. \\", r"\midrule"]
for l in ["ace", "bjn", "min", "knc", "kas", "taq", "arb"]:
    tr = E3["flores"][l]["tok_ratio"]; v = R12["F"]["flores_q3"][l]
    L.append(f"{FNAME[l]} & " + " & ".join(f"{tr[m]:.2f}" for m in ORIG4) + f" & {v['rho']:+.2f} & {v['rho_adj']:+.2f} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(TAB, "flores_tokens_r12.tex"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("wrote flores_tokens_r12.tex")

# ---- review round 12: Table "flips by language" with a symbol instead of bold for "native needs more tokens"
import re  # noqa: E402
src = open(os.path.join(TAB, "flips_by_language.tex"), encoding="utf-8").read()
open(os.path.join(TAB, "flips_by_language_r12.tex"), "w", encoding="utf-8").write(re.sub(r"\\textbf\{([0-9.]+)\}", r"\1$^\\dagger$", src))
print("wrote flips_by_language_r12.tex")
