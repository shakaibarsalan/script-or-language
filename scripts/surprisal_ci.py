"""Language-cluster bootstrap CIs for the surprisal-matched per-token log ratio (results/surprisal_matched.csv)."""
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")
LANG = {"urd": "urdu", "ur": "urdu", "hin": "hindi", "hi": "hindi", "ben": "bengali", "bn": "bengali", "npi": "nepali",
        "sin": "sinhala", "si": "sinhala", "arb": "arabic", "sd": "sindhi", "pa": "punjabi"}
df_all = pd.read_csv(os.path.join(ROOT, "results", "surprisal_matched.csv"))
flo = df_all[df_all.src == "flores"]
df = df_all[df_all.src != "flores"].copy()
df["language"] = df.lang.map(LANG)
rng = np.random.default_rng(0)
out = {}
for c in ["Q4_K_M", "Q3_K_M", "Q8_0-kvq4_0"]:
    for lab, x in (("excl. Sinhala", df[(df.config == c) & (df.language != "sinhala")]), ("all", df[df.config == c])):
        cl = x.language.unique()
        grp = {k: x[x.language == k].matched_logratio.values for k in cl}
        bs = [np.concatenate([grp[k] for k in rng.choice(cl, len(cl))]).mean() for _ in range(10000)]
        lo, hi = np.quantile(bs, [0.025, 0.975])
        out[f"{c}|{lab}"] = dict(matched=round(x.matched_logratio.mean(), 2), lo=round(lo, 2), hi=round(hi, 2),
                                 raw=round(x.raw_logratio.mean(), 2), n=len(x),
                                 # share of the raw per-token penalty removed by surprisal matching, in %
                                 share_explained_pct=round(100 * (1 - x.matched_logratio.mean() / x.raw_logratio.mean())))
        print(f"{c:12s} {lab:13s} raw={x.raw_logratio.mean():+.2f} matched={x.matched_logratio.mean():+.2f} [{lo:+.2f}, {hi:+.2f}] n={len(x)}")
print("FLORES (first vs second script), mean over models, raw -> matched:")
for (l, c), r in flo.groupby(["lang", "config"])[["raw_logratio", "matched_logratio"]].mean().round(2).iterrows():
    out[f"flores|{l}|{c}"] = dict(raw=float(r.raw_logratio), matched=float(r.matched_logratio))
    if c == "Q3_K_M":
        print(f"  {l}: {r.raw_logratio:+.2f} -> {r.matched_logratio:+.2f}")
json.dump(out, open(os.path.join(ROOT, "results", "surprisal_matched_ci.json"), "w"), indent=1)
