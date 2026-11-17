"""Robustness check for the kill test: same pair rule on KL (always >= 0) instead of relative bits.
kl_sum = KL summed over passage tokens (content-normalised); kl_mean = per token."""
import glob, json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from sol import data as D
sys.stdout.reconfigure(encoding="utf-8")
d = sys.argv[1]
rows = []
for f in glob.glob(os.path.join(d, "*.jsonl")):
    m, c = os.path.basename(f)[:-6].split("__")
    for l in open(f, encoding="utf-8"):
        r = json.loads(l); r["model"], r["config"] = m, c; rows.append(r)
df = pd.DataFrame(rows); df = df[df.src == "belebele"]
rng = np.random.default_rng(0)
def ci(x):
    idx = rng.integers(0, len(x), (10000, len(x))); mm = x[idx].mean(1)
    return x.mean(), np.quantile(mm, .025), np.quantile(mm, .975)
out = []
for metric in ["kl_sum", "kl_mean"]:
    for (m, c), g in df[df.config != "Q8_0"].groupby(["model", "config"]):
        for lang, (a, b) in D.BELEBELE_PAIRS.items():
            ga = g[g.variant == a].set_index("key")[metric]; gb = g[g.variant == b].set_index("key")[metric]
            k = ga.index.intersection(gb.index); dl = (ga[k] - gb[k]).values
            mu, lo, hi = ci(dl); base = (ga[k].mean() + gb[k].mean()) / 2
            out.append(dict(metric=metric, model=m, config=c, lang=lang, nat=ga[k].mean(), rom=gb[k].mean(),
                            G=mu, lo=lo, hi=hi, pass_=bool((lo > 0 or hi < 0) and abs(mu) >= 0.25 * base)))
o = pd.DataFrame(out)
o.to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "killtest_pair_gaps_kl.csv"), index=False)
kill = ["urd", "hin", "ben", "npi", "sin", "arb"]
for metric in ["kl_sum", "kl_mean"]:
    print(f"== {metric}: pairs passing the pre-registered rule (of 6)")
    for (m, c), g in o[(o.metric == metric) & o.lang.isin(kill)].groupby(["model", "config"]):
        print(f"  {m:11s} {c:12s} {int(g.pass_.sum())}/6  sign(native-rom): " +
              " ".join(f"{r.lang}{'+' if r.G > 0 else '-'}{'*' if r.pass_ else ''}" for r in g.itertuples()))
