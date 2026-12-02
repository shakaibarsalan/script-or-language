"""Figures, LaTeX tables and a numbers file for the paper draft (all numbers come from result files).

  uv run --with pandas --with numpy --with scipy --with matplotlib python -I scripts/make_figures.py
Needs results/pairs_itemlevel.csv (scripts/analyze_main.py over the 4 result dirs) and results/raw/*.
"""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "paper", "figures")
TAB = os.path.join(ROOT, "paper", "tables")
os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)
sys.stdout.reconfigure(encoding="utf-8")
MODELS = ["llama31-8b", "qwen35-9b", "gemma3-12b", "gemma4-12b"]
NAME = {"llama31-8b": "Llama-3.1-8B", "qwen35-9b": "Qwen3.5-9B", "gemma3-12b": "Gemma-3-12B", "gemma4-12b": "Gemma-4-12B"}
MARK = {"llama31-8b": "o", "qwen35-9b": "s", "gemma3-12b": "^", "gemma4-12b": "D"}
COL = {"llama31-8b": "#1f77b4", "qwen35-9b": "#2ca02c", "gemma3-12b": "#d62728", "gemma4-12b": "#9467bd"}
DIRS = {"llama31-8b": ["results/raw/w2-llama31/results/w2main", "results/raw/w2-llama31/results/w2kv"],
        "qwen35-9b": ["results/raw/w2-qwen35/results/w2main", "results/raw/w2-qwen35/results/w2kv"],
        "gemma4-12b": ["results/raw/w2-gemma4/results/w2main", "results/raw/w2-gemma4/results/w2kv"],
        "gemma3-12b": ["results/raw/w2-gemma3/results/w2main", "results/raw/w2-gemma3/results/w2kv"]}
N = {}

# ---------- load per-item records ----------
rows = []
for m, ds in DIRS.items():
    for d in ds:
        for f in glob.glob(os.path.join(ROOT, d, f"{m}__*.jsonl")):
            cfg = os.path.basename(f)[:-6].split("__")[1]
            run = os.path.basename(d)
            for line in open(f, encoding="utf-8"):
                r = json.loads(line)
                rows.append({"model": m, "config": cfg, "run": run, "src": r["src"], "variant": r["variant"],
                             "key": r["key"], "kl_mean": r.get("kl_mean"), "pred": r.get("pred"),
                             "answer": r.get("answer"), "uid": r["uid"]})
df = pd.DataFrame(rows)

# ---------- Table: reference accuracy ----------
ref = df[(df.config == "Q8_0") & (df.src == "belebele") & (df.run != "w2kv")].drop_duplicates(["model", "uid"])
acc = ref.assign(ok=ref.pred == ref.answer).groupby(["variant", "model"]).ok.mean().unstack()[MODELS]
npass = ref.groupby("model").key.nunique().to_dict()
N["passages"] = npass
pairs = [("eng_Latn", None), ("urd_Arab", "urd_Latn"), ("hin_Deva", "hin_Latn"), ("ben_Beng", "ben_Latn"),
         ("npi_Deva", "npi_Latn"), ("sin_Sinh", "sin_Latn"), ("arb_Arab", "arb_Latn"), ("zho_Hans", "zho_Hant")]
lines = [r"\begin{tabular}{l" + "c" * len(MODELS) + "}", r"\toprule",
         "Variant & " + " & ".join(NAME[m] for m in MODELS) + r" \\", r"\midrule"]
for a, b in pairs:
    for v in [a, b]:
        if v is None:
            continue
        lines.append(v.replace("_", r"\_") + " & " + " & ".join(f"{100 * acc.loc[v, m]:.1f}" for m in MODELS) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(TAB, "ref_accuracy.tex"), "w").write("\n".join(lines))
N["ref_acc"] = {m: {v: round(float(acc.loc[v, m]), 3) for v in acc.index} for m in MODELS}

# ---------- Table: fertility ----------
fert = json.load(open(os.path.join(ROOT, "results", "fertility_belebele.json")))
tk = {"llama31-8b": "llama31", "qwen35-9b": "qwen35", "gemma3-12b": "gemma3", "gemma4-12b": "gemma4"}
lines = [r"\begin{tabular}{l" + "c" * len(MODELS) + "}", r"\toprule",
         "Pair (native / romanized) & " + " & ".join(NAME[m] for m in MODELS) + r" \\", r"\midrule"]
for a, b in pairs[1:]:
    cells = []
    for m in MODELS:
        e = fert["eng_Latn"][tk[m]]
        cells.append(f"{fert[a][tk[m]] / e:.2f} / {fert[b][tk[m]] / e:.2f}")
    lines.append(f"{a.split('_')[0]} ({a.split('_')[1]} / {b.split('_')[1]}) & " + " & ".join(cells) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(TAB, "fertility.tex"), "w").write("\n".join(lines))

# ---------- pair-level aggregates ----------
t = pd.read_csv(os.path.join(ROOT, "results", "pairs_itemlevel.csv"), dtype={"key": str})
g = t.groupby(["src", "lang", "model", "config"]).agg(
    tn=("tok_nat", "sum"), tr=("tok_rom", "sum"), kn=("kl_nat", "sum"), kr=("kl_rom", "sum"),
    acc_n=("ok_ref_nat", "mean"), acc_r=("ok_ref_rom", "mean"), n=("key", "size")).reset_index()
g["tok_ratio"] = g.tn / g.tr; g["kl_ratio"] = g.kn / g.kr
g["resid"] = np.log(g.kl_ratio / g.tok_ratio); g["comp_gap"] = g.acc_n - g.acc_r
x = g[g.src.isin(["belebele", "dakshina"]) & (g.lang != "zho")]
CFG = ["Q4_K_M", "Q3_K_M", "Q2_K", "Q8_0-kvq4_0"]
N["crossover"] = {}
for c in CFG:
    y = x[x.config == c]
    N["crossover"][c] = {"pooled_r": round(float(np.corrcoef(np.log(y.tok_ratio), np.log(y.kl_ratio))[0, 1]), 2), "n": int(len(y)),
                         "per_model_r": {m: round(float(np.corrcoef(np.log(z.tok_ratio), np.log(z.kl_ratio))[0, 1]), 2)
                                         for m, z in y.groupby("model")}}

# Figure 1: crossover at Q3_K_M
fig, ax = plt.subplots(figsize=(4.2, 3.6))
y = x[x.config == "Q3_K_M"]
for m in MODELS:
    z = y[y.model == m]
    for src, fill in [("belebele", True), ("dakshina", False)]:
        w = z[z.src == src]
        ax.scatter(np.log2(w.tok_ratio), np.log2(w.kl_ratio), marker=MARK[m], s=28,
                   facecolors=COL[m] if fill else "none", edgecolors=COL[m], linewidths=1,
                   label=f"{NAME[m]}" if src == "belebele" else None)
    for r in z.itertuples():  # label every point with its language (Dakshina labels in italics)
        ax.annotate(r.lang, (np.log2(r.tok_ratio), np.log2(r.kl_ratio)), fontsize=4.5, xytext=(2, 1.5), textcoords="offset points",
                    color=COL[m], style="normal" if r.src == "belebele" else "italic")
lim = [-1.2, 3.2]
ax.plot(lim, lim, color="grey", lw=0.8, ls="--", label="slope 1 (H-fert)")
bfit, afit = np.polyfit(np.log2(y.tok_ratio), np.log2(y.kl_ratio), 1)
xx = np.array(lim); ax.plot(xx, afit + bfit * xx, color="black", lw=0.9, label=f"pooled fit (slope {bfit:.2f})")
# within-language slope (language x dataset fixed effects), drawn through the centroid of the points
_lx, _ly = np.log2(y.tok_ratio), np.log2(y.kl_ratio)
_g = y.lang + "|" + y.src
_xd = _lx - _lx.groupby(_g).transform("mean"); _yd = _ly - _ly.groupby(_g).transform("mean")
bfe = float((_xd * _yd).sum() / (_xd ** 2).sum())
N["crossover_fe_slope_q3"] = round(bfe, 2)
ax.plot(xx, _ly.mean() + bfe * (xx - _lx.mean()), color="black", lw=0.9, ls=":", label=f"within-language slope ({bfe:.2f})")
ax.axhline(0, color="lightgrey", lw=0.6); ax.axvline(0, color="lightgrey", lw=0.6)
ax.set_xlabel("log$_2$ token ratio (native / romanized)"); ax.set_ylabel("log$_2$ KL ratio (native / romanized)")
ax.legend(fontsize=6.5, loc="upper left", frameon=False)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "crossover_q3km.pdf")); plt.close(fig)

# Figure 2: residual by config (excluding Sinhala) + Sinhala points
N["residual"] = {}
fig, ax = plt.subplots(figsize=(4.2, 2.8))
labels = {"Q4_K_M": "Q4_K_M", "Q3_K_M": "Q3_K_M", "Q2_K": "Q2_K", "Q8_0-kvq4_0": "KV q4_0"}
for i, c in enumerate(CFG):
    z = x[(x.config == c) & ~x.lang.isin(["sin", "si"])]
    m_, se = z.resid.mean(), z.resid.std(ddof=1) / np.sqrt(len(z))
    tt = stats.ttest_1samp(z.resid, 0.0)
    N["residual"][c] = {"mean": round(float(m_), 2), "lo": round(float(m_ - 1.96 * se), 2), "hi": round(float(m_ + 1.96 * se), 2),
                        "factor_romanized": round(float(np.exp(-m_)), 2), "n": int(len(z)), "p": float(f"{tt.pvalue:.2g}")}
    RN = json.load(open(os.path.join(ROOT, "results", "review_numbers.json")))
    SM = json.load(open(os.path.join(ROOT, "results", "surprisal_matched_ci.json")))
    rr = RN["rho"][f"{c}|excl. Sinhala"]
    ax.errorbar(i - 0.12, rr["mean"], yerr=[[rr["mean"] - rr["lo"]], [rr["hi"] - rr["mean"]]], fmt="o", color="black",
                capsize=3, label="raw (excl. Sinhala)" if i == 0 else None)
    if f"{c}|excl. Sinhala" in SM:
        sm = SM[f"{c}|excl. Sinhala"]
        ax.errorbar(i + 0.04, sm["matched"], yerr=[[sm["matched"] - sm["lo"]], [sm["hi"] - sm["matched"]]], fmt="s",
                    color="grey", capsize=3, label="surprisal-matched" if i == 0 else None)
    s = x[(x.config == c) & x.lang.isin(["sin", "si"])]
    for r in s.itertuples():
        ax.scatter(i + 0.18, r.resid, marker=MARK[r.model], color=COL[r.model],
                   facecolors=COL[r.model] if r.src == "belebele" else "none", s=16)
    N["residual"][c]["sinhala"] = {f"{r.model}/{r.src}": round(float(r.resid), 2) for r in s.itertuples()}
ax.axhline(0, color="grey", lw=0.8, ls="--")
ax.set_xticks(range(len(CFG))); ax.set_xticklabels([labels[c] for c in CFG], fontsize=8)
ax.set_ylabel(r"$\rho$ = ln(KL ratio / token ratio)")
ax.legend(fontsize=6, loc="upper left", frameon=False)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "residual_by_config.pdf")); plt.close(fig)

# competence
b = g[(g.src == "belebele") & ~g.lang.isin(["sin", "zho"])]
N["competence_r"] = {c: [round(float(v), 2) for v in stats.pearsonr(b[b.config == c].comp_gap, b[b.config == c].resid)]
                     for c in CFG}

# Figure 3: KV arm (per-token KL, Belebele, kill-test passages for comparability)
kill_keys = set(json.load(open(os.path.join(ROOT, "data", "evalsets", "killtest_v1_selection.json")))["belebele_keys"])
kv = df[(df.src == "belebele") & df.key.isin(kill_keys) & df.config.isin(["Q8_0-kvq8_0", "Q8_0-kq4_0", "Q8_0-vq4_0", "Q8_0-kvq4_0"])]
kv = kv.drop_duplicates(["model", "config", "uid"])
kvm = kv.groupby(["model", "config"]).kl_mean.mean().unstack()
N["kv_kl"] = {m: {c: round(float(kvm.loc[m, c]), 4) for c in kvm.columns if pd.notna(kvm.loc[m, c])} for m in kvm.index}
# Gemma-4 over Gemma-3 (same tokenizer) and over the other two models, per KV config
N["kv_ratio_gemma4_over"] = {o: {c: round(float(kvm.loc["gemma4-12b", c] / kvm.loc[o, c]), 1) for c in kvm.columns
                                 if pd.notna(kvm.loc[o, c])} for o in kvm.index if o != "gemma4-12b"}
fig, ax = plt.subplots(figsize=(4.4, 2.8))
cfgs = [("Q8_0-kvq8_0", "K+V q8_0"), ("Q8_0-kq4_0", "K q4_0"), ("Q8_0-vq4_0", "V q4_0"), ("Q8_0-kvq4_0", "K+V q4_0")]
w = 0.19
for j, (c, lab) in enumerate(cfgs):
    vals = [kvm.loc[m, c] if (m in kvm.index and c in kvm.columns and pd.notna(kvm.loc[m, c])) else np.nan for m in MODELS]
    ax.bar(np.arange(len(MODELS)) + (j - 1.5) * w, vals, width=w, label=lab)
ax.set_yscale("log"); ax.set_xticks(range(len(MODELS))); ax.set_xticklabels([NAME[m] for m in MODELS], fontsize=7)
ax.set_ylabel("mean per-token KL (nats)"); ax.legend(fontsize=6.5, ncol=2, frameon=False)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "kv_arm.pdf")); plt.close(fig)

# flips, competence-matched (reference correct in both scripts), Q3_K_M and KV q4_0
tb = t[(t.src == "belebele") & t.ok_ref_nat & t.ok_ref_rom & (t.lang != "zho")]
fl = tb.groupby(["model", "config"]).agg(flip_nat=("flip_nat", "mean"), flip_rom=("flip_rom", "mean"), n=("key", "size"))
N["flips_matched"] = {f"{m}|{c}": {k: round(float(v), 3) for k, v in r.items()} for (m, c), r in fl.iterrows()
                      if c in ("Q3_K_M", "Q8_0-kvq4_0", "Q4_K_M")}

json.dump(N, open(os.path.join(ROOT, "results", "paper_numbers.json"), "w"), indent=1)
print(json.dumps({k: N[k] for k in ["crossover", "residual", "competence_r", "kv_kl"]}, indent=1)[:3500])
print({k: v for k, v in N["flips_matched"].items() if "Q3_K_M" in k})
