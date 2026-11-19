"""Analyses requested by the internal hostile review (19 Nov). Writes results/review_analyses.md and
results/review_numbers.json.

R1  H-fert as a slope test: log KL ratio ~ a + b log token ratio (H-fert: b = 1, a = 0), language-cluster bootstrap CIs;
    and corr(rho, log token ratio).
R2  Residual rho with language-cluster bootstrap (pseudo-replication across models/datasets/configs), with and without
    Sinhala; leave-one-language-out / leave-one-model-out; ratio-of-sums vs mean of per-passage log ratios.
R3  Controls: FLORES pairs where Latin is the standard orthography (ace, bjn, min) and Arabic-script pairs,
    and Simplified/Traditional Chinese (no romanization).
R4  Competence: r with Fisher CI.
R5  Answer flips (reference correct in both scripts) by reference margin bin, with bootstrap CIs and ratios per model.

  uv run --with pandas --with numpy --with scipy --with tabulate python -I scripts/review_analyses.py
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from sol import data as D  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
rng = np.random.default_rng(0)
B = 10000
OUT, N = [], {}
t = pd.read_csv(os.path.join(ROOT, "results", "pairs_itemlevel.csv"), dtype={"key": str})
LANG = {"urd": "urdu", "ur": "urdu", "hin": "hindi", "hi": "hindi", "ben": "bengali", "bn": "bengali", "npi": "nepali",
        "sin": "sinhala", "si": "sinhala", "arb": "arabic", "sd": "sindhi", "pa": "punjabi", "zho": "chinese"}
g = t.groupby(["src", "lang", "model", "config"]).agg(
    tn=("tok_nat", "sum"), tr=("tok_rom", "sum"), kn=("kl_nat", "sum"), kr=("kl_rom", "sum"),
    acc_n=("ok_ref_nat", "mean"), acc_r=("ok_ref_rom", "mean"), n=("key", "size")).reset_index()
g["x"] = np.log(g.tn / g.tr); g["y"] = np.log(g.kn / g.kr); g["rho"] = g.y - g.x
g["comp_gap"] = g.acc_n - g.acc_r
g["language"] = g.lang.map(LANG).fillna(g.lang)
eps = 1e-9
t["rho_item"] = np.log((t.kl_nat + eps) / (t.kl_rom + eps)) - np.log(t.tok_nat / t.tok_rom)
CFG = ["Q4_K_M", "Q3_K_M", "Q2_K", "Q8_0-kvq4_0"]
main = g[g.src.isin(["belebele", "dakshina"]) & (g.lang != "zho")]


def cluster_boot(df, stat, cluster="language"):
    cl = df[cluster].unique()
    groups = {c: df[df[cluster] == c] for c in cl}
    vals = []
    for _ in range(B):
        pick = rng.choice(cl, size=len(cl), replace=True)
        vals.append(stat(pd.concat([groups[c] for c in pick])))
    return np.quantile(vals, [0.025, 0.975])


# R1
OUT.append("## R1. H-fert as a slope test (Belebele + Dakshina, zho excluded; points = language x model x dataset)\n")
OUT.append("| config | n | slope b [95% CI, language-cluster bootstrap] | intercept a [CI] | corr(rho, log tok ratio) |")
OUT.append("|---|---|---|---|---|")
N["slope"] = {}
for c in CFG:
    y = main[main.config == c]
    b, a = np.polyfit(y.x, y.y, 1)
    blo, bhi = cluster_boot(y, lambda d: np.polyfit(d.x, d.y, 1)[0])
    alo, ahi = cluster_boot(y, lambda d: np.polyfit(d.x, d.y, 1)[1])
    r_rx = np.corrcoef(y.rho, y.x)[0, 1]
    N["slope"][c] = dict(b=round(b, 2), b_lo=round(blo, 2), b_hi=round(bhi, 2), a=round(a, 2), a_lo=round(alo, 2),
                         a_hi=round(ahi, 2), r_rho_x=round(r_rx, 2), n=len(y))
    OUT.append(f"| {c} | {len(y)} | {b:.2f} [{blo:.2f}, {bhi:.2f}] | {a:+.2f} [{alo:+.2f}, {ahi:+.2f}] | {r_rx:+.2f} |")

# R2
OUT.append("\n## R2. Residual rho: language-cluster bootstrap, with/without Sinhala, leave-one-out\n")
OUT.append("| config | sample | n points | n languages | mean rho [95% CI cluster bootstrap] | factor romanized | LOLO range | LOMO range | mean per-passage log ratio |")
OUT.append("|---|---|---|---|---|---|---|---|---|")
N["rho"] = {}
for c in CFG:
    for label, df in [("excl. Sinhala", main[(main.config == c) & (main.language != "sinhala")]),
                      ("all", main[main.config == c])]:
        m = df.rho.mean()
        lo, hi = cluster_boot(df, lambda d: d.rho.mean())
        lolo = [df[df.language != L].rho.mean() for L in df.language.unique()]
        lomo = [df[df.model != M].rho.mean() for M in df.model.unique()]
        items = t[(t.config == c) & t.src.isin(["belebele", "dakshina"]) & (t.lang != "zho")]
        if label != "all":
            items = items[~items.lang.isin(["sin", "si"])]
        pp = items.rho_item.replace([np.inf, -np.inf], np.nan).dropna().mean()
        N["rho"][f"{c}|{label}"] = dict(mean=round(m, 2), lo=round(lo, 2), hi=round(hi, 2), factor=round(float(np.exp(-m)), 2),
                                       lolo=[round(min(lolo), 2), round(max(lolo), 2)],
                                       lomo=[round(min(lomo), 2), round(max(lomo), 2)], per_passage=round(pp, 2),
                                       n=len(df), n_lang=int(df.language.nunique()))
        OUT.append(f"| {c} | {label} | {len(df)} | {df.language.nunique()} | {m:+.2f} [{lo:+.2f}, {hi:+.2f}] | x{np.exp(-m):.2f} | "
                   f"{min(lolo):+.2f}..{max(lolo):+.2f} | {min(lomo):+.2f}..{max(lomo):+.2f} | {pp:+.2f} |")

# R3
OUT.append("\n## R3. Controls (rho per pair, mean over models; FLORES: second script listed in data.py)\n")
fl = g[(g.src == "flores") & g.config.isin(CFG)]
ctrl = fl.groupby(["lang", "config"]).rho.mean().unstack().round(2)
OUT.append("FLORES pairs (native/first script vs second): ace/bjn/min/knc = Arab vs **Latn (standard orthography for ace, bjn, min)**; "
           "kas = Arab vs Deva; taq = Tfng vs Latn; arb = Arab vs Latn (romanized MSA).\n")
OUT.append(ctrl.to_markdown())
N["flores_rho"] = {f"{l}|{c}": float(v) for (l, c), v in fl.groupby(["lang", "config"]).rho.mean().round(2).items()}
zh = g[(g.lang == "zho") & g.config.isin(CFG)].groupby("config").rho.agg(["mean", "min", "max"]).round(2)
OUT.append("\nChinese Simplified vs Traditional (Belebele), rho over models:\n")
OUT.append(zh.to_markdown())
N["zho_rho"] = {c: dict(r) for c, r in zh.iterrows()}

# R4
OUT.append("\n## R4. Competence: corr(full-precision accuracy gap, rho), Belebele, excl. Sinhala/zho, with Fisher 95% CI\n")
N["competence"] = {}
b = g[(g.src == "belebele") & ~g.lang.isin(["sin", "zho"])]
for c in CFG:
    y = b[b.config == c]
    r, p = stats.pearsonr(y.comp_gap, y.rho)
    z, se = np.arctanh(r), 1 / np.sqrt(len(y) - 3)
    lo, hi = np.tanh(z - 1.96 * se), np.tanh(z + 1.96 * se)
    N["competence"][c] = dict(r=round(r, 2), lo=round(lo, 2), hi=round(hi, 2), p=round(p, 2), n=len(y))
    OUT.append(f"- {c}: n={len(y)} r={r:+.2f} [{lo:+.2f}, {hi:+.2f}] p={p:.2f}")

# R5 flips by reference margin
OUT.append("\n## R5. Answer flips, reference correct in both scripts, by reference answer margin (p_top - p_second over the 4 letters)\n")
DIRS = {"llama31-8b": "results/raw/w2-llama31/results/w2main", "qwen35-9b": "results/raw/w2-qwen35/results/w2main",
        "gemma4-12b": "results/raw/w2-gemma4/results/w2main", "gemma3-12b": "results/raw/w2-gemma3/results/w2main"}
margin = {}
for m, d in DIRS.items():
    for f in glob.glob(os.path.join(ROOT, d, f"{m}__Q8_0.jsonl")) + glob.glob(os.path.join(ROOT, d, f"{m}__Q8_0__s*.jsonl")):
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            if r["src"] == "belebele" and r.get("letter_lp"):
                p = np.exp(np.array(r["letter_lp"])); p = np.sort(p / p.sum())
                margin[(m, r["variant"], r["key"])] = p[-1] - p[-2]
bb = t[(t.src == "belebele") & t.ok_ref_nat & t.ok_ref_rom & (t.lang != "zho")].copy()
pair = D.BELEBELE_PAIRS
bb["m_nat"] = [margin.get((m, pair[l][0], k), np.nan) for m, l, k in zip(bb.model, bb.lang, bb.key)]
bb["m_rom"] = [margin.get((m, pair[l][1], k), np.nan) for m, l, k in zip(bb.model, bb.lang, bb.key)]
N["flips"] = {}
for c in ["Q4_K_M", "Q3_K_M", "Q8_0-kvq4_0"]:
    OUT.append(f"\n**{c}** (flip % native vs romanized; ratio; bootstrap CI of the difference over passages)\n")
    OUT.append("| model | items | all: nat / rom (ratio) | margin >= 0.5 in BOTH scripts: n, nat / rom (ratio) | margin < 0.5 in both: n, nat / rom |")
    OUT.append("|---|---|---|---|---|")
    for m in ["llama31-8b", "qwen35-9b", "gemma3-12b", "gemma4-12b"]:
        x = bb[(bb.model == m) & (bb.config == c)]
        if not len(x):
            continue
        fn, fr = x.flip_nat.mean(), x.flip_rom.mean()
        hi_ = x[(x.m_nat >= 0.5) & (x.m_rom >= 0.5)]; lo_ = x[(x.m_nat < 0.5) & (x.m_rom < 0.5)]
        d = (x.flip_rom.astype(float) - x.flip_nat.astype(float)).values
        bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        ci = np.quantile(bs, [0.025, 0.975])
        N["flips"][f"{m}|{c}"] = dict(n=len(x), nat=round(100 * fn, 1), rom=round(100 * fr, 1),
                                      ratio=round(fr / fn, 1) if fn else None,
                                      diff_ci_pts=[round(100 * ci[0], 1), round(100 * ci[1], 1)],
                                      hi_margin=dict(n=len(hi_), nat=round(100 * hi_.flip_nat.mean(), 1), rom=round(100 * hi_.flip_rom.mean(), 1)),
                                      lo_margin=dict(n=len(lo_), nat=round(100 * lo_.flip_nat.mean(), 1) if len(lo_) else None,
                                                     rom=round(100 * lo_.flip_rom.mean(), 1) if len(lo_) else None))
        OUT.append(f"| {m} | {len(x)} | {100*fn:.1f} / {100*fr:.1f} (x{fr/fn:.1f}; diff CI {100*ci[0]:.1f}..{100*ci[1]:.1f} pts) | "
                   f"{len(hi_)}, {100*hi_.flip_nat.mean():.1f} / {100*hi_.flip_rom.mean():.1f} "
                   f"(x{(hi_.flip_rom.mean()/hi_.flip_nat.mean()) if hi_.flip_nat.mean() else float('nan'):.1f}) | "
                   f"{len(lo_)}, {100*lo_.flip_nat.mean() if len(lo_) else float('nan'):.1f} / {100*lo_.flip_rom.mean() if len(lo_) else float('nan'):.1f} |")

open(os.path.join(ROOT, "results", "review_analyses.md"), "w", encoding="utf-8").write("# Review analyses (auto-generated)\n\n" + "\n".join(OUT) + "\n")
json.dump(N, open(os.path.join(ROOT, "results", "review_numbers.json"), "w"), indent=1, default=float)
print("\n".join(OUT))
