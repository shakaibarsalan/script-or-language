"""Review-3: are romanized answers more fragile at EQUAL reference confidence? (Answer flips vs reference margin.)

Belebele items the Q8_0 reference answers correctly in both scripts (as in the paper). The reference margin of an item
in one script is p(top letter) - p(second letter) over the four answer letters (from the Q8_0 run).
1  Margin-standardised flip rates: per model, items of both scripts are binned by their own margin (deciles of the pooled
   margins); within each bin we take the flip rate of each script and weight the bins by their pooled share. Paired
   item bootstrap (B = 2000, seed 0) for the CI of the romanized/native ratio.
2  Paired (conditional) logistic model on discordant pairs (exactly one script flips): logit P(the romanized one flips)
   = b0 + b1 (m_rom - m_nat). exp(b0) is the odds ratio of a romanized flip at equal margin; Wald 95% CI. The spline
   version (f(m_rom) - f(m_nat), cubic spline) uses standard errors clustered by passage.
3  The same without the two pairs whose romanized reference accuracy is near chance for some models (Sinhala, Arabic).
4  Flip rates in the group with margin >= 0.5 in exactly one script (left out of the paper's margin table).
5  Per model x language: the paired odds ratio at equal margin next to the token ratio (needs robustness_r3_points.csv).
6  Per model: share of the paired log odds ratio (romanized-only over native-only flips) explained by the margin.
7  The paired model with the log-odds margin ln(p1/p2), which does not saturate.
8  Belebele accuracy of the reference and the quantized models, native vs romanized.
Outputs results/flips_margin_r3.{md,json}.
  uv run --with numpy --with pandas --with statsmodels --with tabulate python -I scripts/flips_margin_r3.py
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.stdout.reconfigure(encoding="utf-8")
import analyze_main as A  # noqa: E402
from sol import data as D  # noqa: E402

CFGS = ["Q4_K_M", "Q3_K_M", "Q8_0-kvq4_0"]
MODELS = ["llama31-8b", "qwen35-9b", "gemma3-12b", "gemma4-12b", "qwen3-8b", "nemo-12b", "gemma3-4b"]
RAWDIR = {"llama31-8b": "w2-llama31", "qwen35-9b": "w2-qwen35", "gemma3-12b": "w2-gemma3", "gemma4-12b": "w2-gemma4",
          "qwen3-8b": "w2-qwen3", "nemo-12b": "w2-nemo", "gemma3-4b": "w2-gemma3-4b"}
B = 2000
cols = ["model", "config", "src", "variant", "key", "answer", "n_tok_text", "nll", "kl_sum", "kl_mean", "pred"]
df = pd.read_csv(os.path.join(ROOT, "results", "replication_items.csv.gz"), dtype={"key": str})
df = df[(df.src == "belebele") & df.config.isin(["Q8_0"] + CFGS)][cols].copy()
df["uid"] = df.src + "|" + df.variant + "|" + df.key
df["letter_lp"] = None
T = A.pair_table(df)
T = T[(T.lang != "zho")]

margin, logodds = {}, {}
for m, d in RAWDIR.items():
    for f in sorted(glob.glob(os.path.join(ROOT, "results", "raw", d, "results", "w2main", f"{m}__Q8_0__s*.jsonl"))):
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            if r.get("src") == "belebele" and r.get("letter_lp"):
                p = np.exp(np.array(r["letter_lp"], dtype=float)); p = np.sort(p / p.sum())
                margin[(m, r["variant"], r["key"])] = float(p[-1] - p[-2])
                logodds[(m, r["variant"], r["key"])] = float(np.log(p[-1]) - np.log(max(p[-2], 1e-12)))
pair = D.BELEBELE_PAIRS
T["m_nat"] = [margin.get((m, pair[l][0], k), np.nan) for m, l, k in zip(T.model, T.lang, T.key)]
T["m_rom"] = [margin.get((m, pair[l][1], k), np.nan) for m, l, k in zip(T.model, T.lang, T.key)]
both = T[T.ok_ref_nat & T.ok_ref_rom].dropna(subset=["m_nat", "m_rom"]).copy()
both["flip_nat"] = both.flip_nat.astype(bool); both["flip_rom"] = both.flip_rom.astype(bool)
missing = int(T[T.ok_ref_nat & T.ok_ref_rom][["m_nat", "m_rom"]].isna().any(axis=1).sum())


def standardised(x, nb=10):
    """Margin-standardised flip rates (nat, rom) for one model x config frame (nb quantile bins of the pooled margins)."""
    m = np.concatenate([x.m_nat.values, x.m_rom.values])
    edges = np.unique(np.quantile(m, np.linspace(0, 1, nb + 1)))
    bn = np.clip(np.searchsorted(edges, x.m_nat.values, side="right") - 1, 0, len(edges) - 2)
    br = np.clip(np.searchsorted(edges, x.m_rom.values, side="right") - 1, 0, len(edges) - 2)
    w = np.bincount(np.concatenate([bn, br]), minlength=len(edges) - 1).astype(float); w /= w.sum()
    fn, fr = x.flip_nat.values.astype(float), x.flip_rom.values.astype(float)
    rn = np.array([fn[bn == b].mean() if (bn == b).any() else np.nan for b in range(len(w))])
    rr = np.array([fr[br == b].mean() if (br == b).any() else np.nan for b in range(len(w))])
    ok = ~np.isnan(rn) & ~np.isnan(rr)
    ww = w[ok] / w[ok].sum()
    return float((rn[ok] * ww).sum()), float((rr[ok] * ww).sum())


def condlogit(x):
    d = x[x.flip_nat != x.flip_rom]
    if len(d) < 10 or d.flip_rom.all() or (~d.flip_rom).all():
        return None
    X = sm.add_constant((d.m_rom - d.m_nat).values)
    r = sm.Logit(d.flip_rom.astype(float).values, X).fit(disp=0)
    lo, hi = r.conf_int()[0]
    return {"discordant": int(len(d)), "rom_only": int(d.flip_rom.sum()), "nat_only": int((~d.flip_rom).sum()),
            "or_equal_margin": round(float(np.exp(r.params[0])), 2), "or_ci": [round(float(np.exp(lo)), 2), round(float(np.exp(hi)), 2)],
            "b_margin_diff": round(float(r.params[1]), 2)}


def spline_basis(m, knots):
    """Cubic truncated-power basis in logit-free margin (no intercept): m, m^2, m^3, (m - k)^3_+."""
    cols = [m, m ** 2, m ** 3] + [np.clip(m - k, 0, None) ** 3 for k in knots]
    return np.column_stack(cols)


def condlogit_spline(x):
    """Discordant pairs: logit P(rom flips) = b0 + f(m_rom) - f(m_nat), f a cubic spline (knots at pooled margin quartiles)."""
    d = x[x.flip_nat != x.flip_rom]
    if len(d) < 30:
        return None
    knots = np.quantile(np.concatenate([x.m_nat.values, x.m_rom.values]), [0.25, 0.5, 0.75])
    X = sm.add_constant(spline_basis(d.m_rom.values, knots) - spline_basis(d.m_nat.values, knots))
    try:  # cluster-robust SE by passage: each Belebele passage appears in up to six languages
        grp = pd.factorize(d.key)[0]
        r = sm.Logit(d.flip_rom.astype(float).values, X).fit(disp=0, maxiter=200, cov_type="cluster", cov_kwds={"groups": grp})
    except Exception:  # noqa: BLE001
        return None
    lo, hi = r.conf_int()[0]
    return {"or_equal_margin": round(float(np.exp(r.params[0])), 2), "or_ci": [round(float(np.exp(lo)), 2), round(float(np.exp(hi)), 2)]}


OUT, N = ["# Answer flips at equal reference margin (auto-generated by scripts/flips_margin_r3.py)\n",
          f"Belebele, reference correct in both scripts; items without a stored margin: {missing}.\n"], {}
rng = np.random.default_rng(0)
for label, sub in [("all six pairs", both), ("without Sinhala and Arabic", both[~both.lang.isin(["sin", "arb"])])]:
    OUT.append(f"\n## {label}\n")
    OUT.append("| config | model | items | raw nat / rom % | margin-standardised nat / rom % | ratio [95% CI] | discordant pairs rom-only / nat-only | odds ratio at equal margin, linear [95% CI] | odds ratio, spline [95% CI] | ratio, 20 bins | mixed-margin group n: nat / rom % |")
    OUT.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for c in CFGS:
        for m in MODELS:
            x = sub[(sub.model == m) & (sub.config == c)]
            if len(x) < 50:
                continue
            sn, sr = standardised(x)
            keys = x[["lang", "key"]].drop_duplicates().reset_index(drop=True)
            idx = {k: i for i, k in enumerate(zip(keys.lang, keys.key))}
            gid = np.array([idx[k] for k in zip(x.lang, x.key)])
            rows = [np.where(gid == i)[0] for i in range(len(keys))]
            rat = []
            for _ in range(B):
                pick = np.concatenate([rows[i] for i in rng.integers(0, len(rows), len(rows))])
                a, b = standardised(x.iloc[pick])
                rat.append(b / a if a > 0 else np.nan)
            lo, hi = np.nanquantile(rat, [0.025, 0.975])
            cl = condlogit(x)
            cs = condlogit_spline(x)
            s20 = standardised(x, nb=20)
            mix = x[(x.m_nat >= 0.5) != (x.m_rom >= 0.5)]
            rec = {"n": int(len(x)), "raw": [round(100 * x.flip_nat.mean(), 1), round(100 * x.flip_rom.mean(), 1)],
                   "std": [round(100 * sn, 1), round(100 * sr, 1)], "ratio": round(sr / sn, 1) if sn > 0 else None,
                   "ratio_ci": [round(float(lo), 1), round(float(hi), 1)], "condlogit": cl, "condlogit_spline": cs,
                   "ratio_20bins": round(s20[1] / s20[0], 1) if s20[0] > 0 else None,
                   "mixed": {"n": int(len(mix)), "nat": round(100 * mix.flip_nat.mean(), 1) if len(mix) else None,
                             "rom": round(100 * mix.flip_rom.mean(), 1) if len(mix) else None}}
            N[f"{label}|{c}|{m}"] = rec
            cls = f"{cl['rom_only']} / {cl['nat_only']} | {cl['or_equal_margin']} [{cl['or_ci'][0]}, {cl['or_ci'][1]}]" if cl else "n/a | n/a"
            cls += f" | {cs['or_equal_margin']} [{cs['or_ci'][0]}, {cs['or_ci'][1]}]" if cs else " | n/a"
            cls += f" | {rec['ratio_20bins']}"
            OUT.append(f"| {c} | {m} | {len(x)} | {rec['raw'][0]} / {rec['raw'][1]} | {rec['std'][0]} / {rec['std'][1]} | "
                       f"{rec['ratio']} [{rec['ratio_ci'][0]}, {rec['ratio_ci'][1]}] | {cls} | {rec['mixed']['n']}: {rec['mixed']['nat']} / {rec['mixed']['rom']} |")
# summary counts
for label in ["all six pairs", "without Sinhala and Arabic"]:
    for c in CFGS:
        recs = [v for k, v in N.items() if k.startswith(f"{label}|{c}|")]
        sig = sum(1 for v in recs if v["ratio_ci"][0] > 1)
        orsig = sum(1 for v in recs if v["condlogit"] and v["condlogit"]["or_ci"][0] > 1)
        orrev = sum(1 for v in recs if v["condlogit"] and v["condlogit"]["or_ci"][1] < 1)
        spsig = sum(1 for v in recs if v["condlogit_spline"] and v["condlogit_spline"]["or_ci"][0] > 1)
        sprev = sum(1 for v in recs if v["condlogit_spline"] and v["condlogit_spline"]["or_ci"][1] < 1)
        N[f"summary|{label}|{c}"] = {"models": len(recs), "std_ratio_ci_above_1": sig, "or_ci_above_1": orsig, "or_ci_below_1": orrev,
                                     "std_ratio_range": [min(v["ratio"] for v in recs), max(v["ratio"] for v in recs)],
                                     "spline_or_ci_above_1": spsig, "spline_or_ci_below_1": sprev,
                                     "spline_or_range": [min(v["condlogit_spline"]["or_equal_margin"] for v in recs if v["condlogit_spline"]),
                                                         max(v["condlogit_spline"]["or_equal_margin"] for v in recs if v["condlogit_spline"])],
                                     "ratio20_range": [min(v["ratio_20bins"] for v in recs), max(v["ratio_20bins"] for v in recs)],
                                     "or_range": [min(v["condlogit"]["or_equal_margin"] for v in recs if v["condlogit"]),
                                                  max(v["condlogit"]["or_equal_margin"] for v in recs if v["condlogit"])]}
        OUT.append(f"\n- {label}, {c}: standardised ratio CI above 1 in {sig}/{len(recs)} models "
                   f"(range {N[f'summary|{label}|{c}']['std_ratio_range']}); odds ratio at equal margin CI above 1 in {orsig}, below 1 in {orrev} "
                   f"(range {N[f'summary|{label}|{c}']['or_range']}); spline odds ratio CI above 1 in {spsig}, below 1 in {sprev} "
                   f"(range {N[f'summary|{label}|{c}']['spline_or_range']}); 20-bin ratio range {N[f'summary|{label}|{c}']['ratio20_range']}.")
# 5  per model x language: paired odds ratio at equal margin (linear model) next to the token ratio
OUT.append("\n## Per model x language (Q3_K_M and Q4_K_M): paired odds ratio at equal margin vs token ratio\n")
pts = pd.read_csv(os.path.join(ROOT, "results", "robustness_r3_points.csv"))
pts = pts[(pts.src == "belebele") & (pts.config == "Q8_0-kvq4_0")]  # token counts do not depend on the config
tok = {(r.model, r.lang): float(np.exp(r.x)) for r in pts.itertuples()}
for c in ["Q4_K_M", "Q3_K_M"]:
    cells = []
    for (m, l), x in both[both.config == c].groupby(["model", "lang"]):
        cl = condlogit(x)
        if cl is None:
            continue
        cells.append({"model": m, "lang": l, "tok_ratio": round(tok[(m, l)], 2), "or": cl["or_equal_margin"], "or_ci": cl["or_ci"],
                      "discordant": cl["discordant"]})
    C = pd.DataFrame(cells)
    fin = C[(C["or"] > 0) & np.isfinite(C["or"]) & (C["or"] < 1e3)]
    r = float(np.corrcoef(np.log(fin["or"]), np.log(fin.tok_ratio))[0, 1])
    rom_longer = C[C.tok_ratio < 1]; nat_longer = C[C.tok_ratio > 1]
    N[f"by_language|{c}"] = {"cells": cells, "corr_logOR_logtok": round(r, 2), "n": int(len(C)), "n_finite": int(len(fin)),
                             "rom_longer": {"n": int(len(rom_longer)), "or_gt1": int((rom_longer["or"] > 1).sum()),
                                            "median_or": round(float(rom_longer["or"].median()), 2)},
                             "nat_longer": {"n": int(len(nat_longer)), "or_gt1": int((nat_longer["or"] > 1).sum()),
                                            "median_or": round(float(nat_longer["or"].median()), 2)}}
    OUT.append(f"- {c}: corr(log OR at equal margin, log token ratio) = {r:+.2f} over {len(fin)} cells with a finite OR; where the romanized text "
               f"needs more tokens (ratio < 1) OR > 1 in {int((rom_longer['or'] > 1).sum())}/{len(rom_longer)} cells (median "
               f"{rom_longer['or'].median():.2f}); where the native script needs more, OR > 1 in {int((nat_longer['or'] > 1).sum())}/"
               f"{len(nat_longer)} (median {nat_longer['or'].median():.2f}).")

# 6  share of the paired log odds explained by the reference margin, per model (raw paired OR = rom-only / nat-only)
OUT.append("\n## Share of the paired flip gap explained by reference margin (1 - ln OR_adjusted / ln OR_raw), all six pairs\n")
for c in CFGS:
    for m in MODELS:
        v = N.get(f"all six pairs|{c}|{m}")
        if not v or not v["condlogit"] or not v["condlogit_spline"]:
            continue
        raw = v["condlogit"]["rom_only"] / v["condlogit"]["nat_only"]
        adj = v["condlogit_spline"]["or_equal_margin"]
        share = 1 - np.log(adj) / np.log(raw) if raw > 1 else float("nan")
        N[f"explained|{c}|{m}"] = {"or_raw": round(float(raw), 2), "or_adj": adj, "share": round(float(share), 2)}
        OUT.append(f"- {c} {m}: paired OR raw {raw:.2f} -> at equal margin {adj:.2f}; share explained {share:.2f}")


# 7  robustness to margin saturation: the same paired spline model with the log-odds margin ln(p1/p2) instead of p1 - p2
OUT.append("\n## Paired odds ratio at equal LOG-ODDS margin ln(p1/p2) (does not saturate near 1)\n")
bb2 = both.copy()
bb2["m_nat"] = [logodds.get((m, pair[l][0], k), np.nan) for m, l, k in zip(bb2.model, bb2.lang, bb2.key)]
bb2["m_rom"] = [logodds.get((m, pair[l][1], k), np.nan) for m, l, k in zip(bb2.model, bb2.lang, bb2.key)]
bb2 = bb2.dropna(subset=["m_nat", "m_rom"])
for c in ["Q4_K_M", "Q3_K_M"]:
    for m in MODELS:
        x = bb2[(bb2.model == m) & (bb2.config == c)]
        cs = condlogit_spline(x)
        if cs:
            N[f"logodds|{c}|{m}"] = cs
            OUT.append(f"- {c} {m}: OR at equal log-odds margin {cs['or_equal_margin']:.2f} [{cs['or_ci'][0]:.2f}, {cs['or_ci'][1]:.2f}]")

# 8  accuracy change under quantization per script (all Belebele items, not only both-correct)
OUT.append("\n## Belebele accuracy: reference and quantized, native vs romanized (six pairs pooled)\n")
acc = df[df.src == "belebele"].copy()
acc["lang"] = acc.variant.map({v: l for l, vs in pair.items() if l != "zho" for v in vs})
acc = acc[acc.lang.notna()]
acc["script"] = np.where(acc.variant.isin([vs[0] for vs in pair.values()]), "native", "romanized")
acc["ok"] = acc.pred == acc.answer
for m in MODELS:
    a = acc[acc.model == m].groupby(["config", "script"]).ok.mean().unstack()
    rec = {c: {"native": round(100 * float(a.loc[c, "native"]), 1), "romanized": round(100 * float(a.loc[c, "romanized"]), 1)} for c in a.index}
    for c in ["Q4_K_M", "Q3_K_M"]:
        if c in rec and "Q8_0" in rec:
            rec[f"drop|{c}"] = {s_: round(rec["Q8_0"][s_] - rec[c][s_], 1) for s_ in ("native", "romanized")}
            # share of the above-chance accuracy that is lost (chance = 25% on four options)
            rec[f"drop_rel|{c}"] = {s_: round(100 * (rec["Q8_0"][s_] - rec[c][s_]) / (rec["Q8_0"][s_] - 25), 1) for s_ in ("native", "romanized")}
    N[f"accuracy|{m}"] = rec
    OUT.append(f"- {m}: Q8_0 {rec['Q8_0']}; drop at Q4_K_M {rec.get('drop|Q4_K_M')}; drop at Q3_K_M {rec.get('drop|Q3_K_M')} (points)")

open(os.path.join(ROOT, "results", "flips_margin_r3.md"), "w", encoding="utf-8").write("\n".join(OUT) + "\n")
json.dump(N, open(os.path.join(ROOT, "results", "flips_margin_r3.json"), "w", encoding="utf-8"), indent=1)
print("\n".join(OUT))
