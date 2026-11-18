"""Week-2 summary from results/pairs_itemlevel.csv (written by analyze_main.py).

1) crossover: log(native/romanized KL ratio) vs log(token ratio), per model x config (Belebele + Dakshina, zho excluded)
2) residual beyond tokens: log(KL ratio / token ratio) per language; mean + 95% CI excluding sin/zho; Sinhala separately
3) residual vs full-precision competence gap (Belebele accuracy native - romanized)
  uv run --with pandas --with numpy --with scipy python -I scripts/summarize_w2.py
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")
t = pd.read_csv(os.path.join(ROOT, "results", "pairs_itemlevel.csv"), dtype={"key": str})
g = t.groupby(["src", "lang", "model", "config"]).agg(
    tn=("tok_nat", "sum"), tr=("tok_rom", "sum"), kn=("kl_nat", "sum"), kr=("kl_rom", "sum"),
    acc_n=("ok_ref_nat", "mean"), acc_r=("ok_ref_rom", "mean"), n=("key", "size")).reset_index()
g["tok_ratio"] = g.tn / g.tr
g["kl_ratio"] = g.kn / g.kr
g["resid"] = np.log(g.kl_ratio / g.tok_ratio)
g["comp_gap"] = g.acc_n - g.acc_r
CFG = ["Q4_K_M", "Q3_K_M", "Q2_K", "Q8_0-kvq4_0"]
out = []
x = g[g.src.isin(["belebele", "dakshina"]) & (g.lang != "zho")]
out.append("## 1. Crossover: corr(log token ratio, log KL ratio)\n")
for (m, c), y in x[x.config.isin(CFG)].groupby(["model", "config"]):
    r = np.corrcoef(np.log(y.tok_ratio), np.log(y.kl_ratio))[0, 1]
    agree = int(((y.tok_ratio > 1) == (y.kl_ratio > 1)).sum())
    out.append(f"- {m:11s} {c:12s} n={len(y):2d} r={r:.2f} sign agreement {agree}/{len(y)}")
for c in CFG:
    y = x[x.config == c]
    out.append(f"- POOLED {c:12s} n={len(y)} r={np.corrcoef(np.log(y.tok_ratio), np.log(y.kl_ratio))[0, 1]:.2f}")
out.append("\n## 2. Residual beyond tokens, log(KL ratio / token ratio); < 0 = romanized more fragile than its token share\n")
for c in CFG:
    y = x[(x.config == c) & ~x.lang.isin(["sin", "si"])]
    m, se = y.resid.mean(), y.resid.std(ddof=1) / np.sqrt(len(y))
    tt = stats.ttest_1samp(y.resid, 0.0)
    s = x[(x.config == c) & x.lang.isin(["sin", "si"])]
    out.append(f"- {c:12s} excl. Sinhala: n={len(y)} mean={m:+.2f} 95% CI [{m - 1.96 * se:+.2f}, {m + 1.96 * se:+.2f}] "
               f"(t={tt.statistic:.1f}, p={tt.pvalue:.1e}) = romanized x{np.exp(-m):.2f} | Sinhala: "
               + ", ".join(f"{r.model}/{r.src[:4]}={r.resid:+.2f}" for r in s.itertuples()))
out.append("\n## 3. Residual vs full-precision competence gap (Belebele only, excl. sin/zho)\n")
b = g[(g.src == "belebele") & ~g.lang.isin(["sin", "zho"])]
for c in CFG:
    y = b[b.config == c]
    r, p = stats.pearsonr(y.comp_gap, y.resid)
    out.append(f"- {c:12s} n={len(y)} r={r:+.2f} p={p:.2f}")
out.append("\n## 4. Per-language table at Q3_K_M\n")
out.append(g[g.config == "Q3_K_M"][["src", "lang", "model", "n", "tok_ratio", "kl_ratio", "resid", "comp_gap"]]
           .round(2).to_markdown(index=False))
txt = "\n".join(out)
open(os.path.join(ROOT, "results", "w2_summary.md"), "w", encoding="utf-8").write("# Week-2 summary (auto-generated)\n\n" + txt + "\n")
print(txt[:4000])
