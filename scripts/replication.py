"""Extension analyses (EXTENSION-25NOV.md), with the paper's definitions, kept apart from the main analysis.

Groups: ORIG = the four original models (must reproduce review_analyses R1/R2), NEW = models added on 25 Nov
(replication set), ALL = both pooled; IMAT = English-imatrix configs (Q4_K_M-imat, Q3_K_M-imat) of the original
models against their plain quants.
Per group and config: slope of log KL ratio on log token ratio and mean residual rho (Sinhala excluded), both with
language-cluster bootstrap CIs (B = 10000, seed 0 per call; review_analyses.py uses one stream for all calls, so CI
ends can differ from R2 by 0.01); answer flips at Q3_K_M. On the original four models this reproduces R1/R2 point estimates exactly.
Writes results/replication.md and results/replication_numbers.json. Only models whose raw runs exist are used.
With the raw runs present it also writes the per-item file results/replication_items.csv.gz; without them (the released
copy) it reads that file instead and gives the same numbers.
  uv run --with numpy --with pandas --with statsmodels python -I scripts/replication.py
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.stdout.reconfigure(encoding="utf-8")
import analyze_main as A  # noqa: E402  (load, pair_table)

RAW = os.path.join(ROOT, "results", "raw")
ORIG = {"llama31-8b": "w2-llama31", "qwen35-9b": "w2-qwen35", "gemma3-12b": "w2-gemma3", "gemma4-12b": "w2-gemma4"}
NEW = {"qwen3-8b": "w2-qwen3", "nemo-12b": "w2-nemo", "gemma3-4b": "w2-gemma3-4b"}
IMAT = {"llama31-8b": "imat-llama31", "qwen35-9b": "imat-qwen35", "gemma3-12b": "imat-gemma3", "gemma4-12b": "imat-gemma4"}
LANG = {"urd": "urdu", "ur": "urdu", "hin": "hindi", "hi": "hindi", "ben": "bengali", "bn": "bengali", "npi": "nepali",
        "sin": "sinhala", "si": "sinhala", "arb": "arabic", "sd": "sindhi", "pa": "punjabi", "zho": "chinese"}
B = 10000
ITEMS = os.path.join(ROOT, "results", "replication_items.csv.gz")
COLS = ["model", "config", "src", "variant", "key", "answer", "n_tok_text", "nll", "kl_sum", "kl_mean", "pred"]


def run_dirs(m):
    return [d for d in glob.glob(os.path.join(RAW, m, "results", "*")) if os.path.isdir(d) and not d.endswith("w2kv")]


def cluster_boot(df, stat, rng):
    cl = df.language.unique()
    groups = {c: df[df.language == c] for c in cl}
    vals = [stat(pd.concat([groups[c] for c in rng.choice(cl, size=len(cl), replace=True)])) for _ in range(B)]
    return np.quantile(vals, [0.025, 0.975])


def points(t):
    g = t.groupby(["src", "lang", "model", "config"]).agg(tn=("tok_nat", "sum"), tr=("tok_rom", "sum"),
                                                         kn=("kl_nat", "sum"), kr=("kl_rom", "sum")).reset_index()
    g["x"] = np.log(g.tn / g.tr); g["y"] = np.log(g.kn / g.kr); g["rho"] = g.y - g.x
    g["language"] = g.lang.map(LANG).fillna(g.lang)
    return g[g.src.isin(["belebele", "dakshina"]) & (g.lang != "zho")]


def stats(main, cfg):
    y = main[main.config == cfg]
    if y.language.nunique() < 3:
        return None
    rng = np.random.default_rng(0)
    b = float(np.polyfit(y.x, y.y, 1)[0])
    blo, bhi = cluster_boot(y, lambda d: np.polyfit(d.x, d.y, 1)[0], rng)
    e = y[y.language != "sinhala"]
    rng = np.random.default_rng(0)
    lo, hi = cluster_boot(e, lambda d: d.rho.mean(), rng)
    return {"n": len(y), "models": sorted(y.model.unique()), "slope": round(b, 2), "slope_ci": [round(blo, 2), round(bhi, 2)],
            "r_logkl_logtok": round(float(np.corrcoef(y.x, y.y)[0, 1]), 2),
            "rho_excl_sinhala": round(float(e.rho.mean()), 2), "rho_ci": [round(lo, 2), round(hi, 2)],
            "factor": round(float(np.exp(-e.rho.mean())), 2), "n_excl": len(e)}


def flips(t, cfg):
    out = {}
    bb = t[(t.src == "belebele") & (t.config == cfg) & t.ok_ref_nat & t.ok_ref_rom & (t.lang != "zho")]
    for m, x in bb.groupby("model"):
        fn, fr = float(x.flip_nat.mean()), float(x.flip_rom.mean())
        out[m] = {"n": len(x), "nat": round(100 * fn, 1), "rom": round(100 * fr, 1), "ratio": round(fr / fn, 1) if fn else None}
    return out


def main():
    have = {**{m: d for m, d in ORIG.items() if run_dirs(d)}, **{m: d for m, d in NEW.items() if run_dirs(d)}}
    dirs = [x for m, d in have.items() for x in run_dirs(d) if x.endswith("w2main")]
    dirs += [x for m, d in IMAT.items() if run_dirs(d) for x in run_dirs(d)]
    if dirs:
        df = A.load(dirs)
        assert (df.uid == df.src + "|" + df.variant + "|" + df.key).all()
        df[COLS].to_csv(ITEMS, index=False, compression={"method": "gzip", "mtime": 0}, float_format="%.7g")
    else:  # released copy without raw runs
        df = pd.read_csv(ITEMS, dtype={"key": str})
        df["uid"] = df.src + "|" + df.variant + "|" + df.key
        df["letter_lp"] = None
        have = {m: None for m in sorted(df.model.unique()) if m in ORIG or m in NEW}
    im = [m for m in IMAT if ((df.model == m) & df.config.str.endswith("-imat")).any()]
    t = A.pair_table(df)
    P = points(t)
    N, L = {"available": sorted(have), "imat_available": sorted(im)}, []
    L.append("# Extension analyses (auto-generated by scripts/replication.py)\n")
    L.append(f"Models with runs: {N['available']}; imatrix runs: {N['imat_available']}\n")
    groups = {"ORIG": [m for m in ORIG if m in have], "NEW": [m for m in NEW if m in have], "ALL": sorted(have)}
    L.append("| group | config | points | slope [95% CI] | r | mean rho excl. Sinhala [95% CI] | factor |")
    L.append("|---|---|---|---|---|---|---|")
    for gname, ms in groups.items():
        for cfg in ["Q4_K_M", "Q3_K_M", "Q2_K", "Q8_0-kvq4_0"]:
            s = stats(P[P.model.isin(ms)], cfg) if ms else None
            if s is None:
                continue
            N.setdefault(gname, {})[cfg] = s
            L.append(f"| {gname} | {cfg} | {s['n']} | {s['slope']:.2f} [{s['slope_ci'][0]:.2f}, {s['slope_ci'][1]:.2f}] | "
                     f"{s['r_logkl_logtok']:.2f} | {s['rho_excl_sinhala']:+.2f} [{s['rho_ci'][0]:+.2f}, {s['rho_ci'][1]:+.2f}] | x{s['factor']:.2f} |")
    # per new model (rho and slope point estimates; CIs with few languages per model are not informative)
    L.append("\nPer model (Sinhala excluded for rho):\n")
    L.append("| model | config | points | slope | mean rho |")
    L.append("|---|---|---|---|---|")
    for m in sorted(have):
        for cfg in ["Q4_K_M", "Q3_K_M", "Q8_0-kvq4_0"]:
            y = P[(P.model == m) & (P.config == cfg)]
            if len(y) < 3:
                continue
            e = y[y.language != "sinhala"]
            b = float(np.polyfit(y.x, y.y, 1)[0])
            N.setdefault("per_model", {}).setdefault(m, {})[cfg] = {"slope": round(b, 2), "rho": round(float(e.rho.mean()), 2)}
            L.append(f"| {m} | {cfg} | {len(y)} | {b:.2f} | {e.rho.mean():+.2f} |")
    # answer flips at Q3_K_M
    N["flips_Q3_K_M"] = flips(t, "Q3_K_M")
    L.append("\nAnswer flips at Q3_K_M (reference correct in both scripts): " + json.dumps(N["flips_Q3_K_M"]))
    # imatrix vs plain
    if im:
        L.append("\n## English imatrix vs plain quants (same models)\n")
        L.append("| config | models | points | mean rho excl. Sinhala [95% CI] | factor | mean KL ratio imat/plain, native | romanized |")
        L.append("|---|---|---|---|---|---|---|")
        for plain in ["Q4_K_M", "Q3_K_M"]:
            ic = plain + "-imat"
            Pi = P[P.model.isin(im)]
            s = stats(Pi, ic)
            if s is None:
                continue
            both = Pi[Pi.config.isin([plain, ic])].pivot_table(index=["src", "lang", "model"], columns="config", values=["kn", "kr"])
            rn = float(np.exp(np.log(both[("kn", ic)] / both[("kn", plain)]).mean()))
            rr = float(np.exp(np.log(both[("kr", ic)] / both[("kr", plain)]).mean()))
            sp = stats(Pi, plain)
            N.setdefault("IMAT", {})[ic] = {**s, "plain_rho_same_models": sp["rho_excl_sinhala"] if sp else None,
                                            "kl_ratio_imat_over_plain_native": round(rn, 3), "kl_ratio_imat_over_plain_romanized": round(rr, 3)}
            L.append(f"| {ic} | {len(im)} | {s['n']} | {s['rho_excl_sinhala']:+.2f} [{s['rho_ci'][0]:+.2f}, {s['rho_ci'][1]:+.2f}] "
                     f"(plain {sp['rho_excl_sinhala']:+.2f}) | x{s['factor']:.2f} | {rn:.3f} | {rr:.3f} |")
    # per-cell imatrix effect (model x dataset-variant x config) and the new models' token ratios (Belebele)
    if im:
        cells = df[df.config.isin(["Q4_K_M", "Q3_K_M", "Q4_K_M-imat", "Q3_K_M-imat"]) & df.model.isin(im)
                   & df.src.isin(["belebele", "dakshina"])].copy()
        cells["base"] = cells.config.str.replace("-imat", "", regex=False)
        cells["kind"] = np.where(cells.config.str.endswith("-imat"), "imat", "plain")
        c = cells.groupby(["model", "base", "src", "variant", "kind"]).kl_mean.mean().unstack("kind").dropna()
        c["r"] = c.imat / c.plain
        worst = c.r.idxmax()
        med = c.groupby(["model", "base"]).r.median()
        N["IMAT_cells"] = {"n_cells": int(len(c)), "n_lower": int((c.r < 1).sum()), "max_ratio": round(float(c.r.max()), 2),
                           "max_cell": "|".join(worst), "median_by_model_config": {f"{m}|{b}": round(float(v), 2) for (m, b), v in med.items()},
                           "median_min": round(float(med.min()), 2), "median_max": round(float(med.max()), 2),
                           "exceptions": {"|".join(k): round(float(v), 2) for k, v in c.r[c.r >= 1].items()},
                           "exceptions_pct_min": round(float((c.r[c.r >= 1].min() - 1) * 100)) if (c.r >= 1).any() else None,
                           "exceptions_pct_max": round(float((c.r[c.r >= 1].max() - 1) * 100)) if (c.r >= 1).any() else None}
        L.append("\nimatrix per cell: " + json.dumps(N["IMAT_cells"]))
    tr = {}
    for m in [m for m in NEW if m in have]:
        b = df[(df.model == m) & (df.config == "Q8_0") & (df.src == "belebele")].groupby("variant").n_tok_text.sum()
        tr[m] = {a: round(float(b[a] / b[r]), 2) for a, r in [("urd_Arab", "urd_Latn"), ("hin_Deva", "hin_Latn"), ("ben_Beng", "ben_Latn"),
                                                                 ("npi_Deva", "npi_Latn"), ("sin_Sinh", "sin_Latn"), ("arb_Arab", "arb_Latn")]}
    N["tok_ratio_new"] = tr
    L.append("\nToken ratio native/romanized, Belebele (new models): " + json.dumps(tr))
    open(os.path.join(ROOT, "results", "replication.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump(N, open(os.path.join(ROOT, "results", "replication_numbers.json"), "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
