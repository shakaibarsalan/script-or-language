"""Week-1 kill test analysis (rules pre-registered in PLAN.md §5).

  uv run --with numpy --with pandas python -I scripts/analyze_killtest.py results/raw/kill/full
Writes results/killtest_summary.md and results/killtest_*.csv
"""
import glob
import json
import math
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
from sol import data as D  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
LN2 = math.log(2)
REF = "Q8_0"
KILL_PAIRS = ["urd", "hin", "ben", "npi", "sin", "arb"]
B = 10000
rng = np.random.default_rng(0)


def load(d):
    rows = []
    for f in sorted(glob.glob(os.path.join(d, "*.jsonl"))):
        model, cfg = os.path.basename(f)[:-6].split("__")[:2]
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            r["model"], r["config"] = model, cfg
            rows.append(r)
    return pd.DataFrame(rows)


def boot_ci(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 5:
        return (float("nan"),) * 3
    idx = rng.integers(0, len(x), size=(B, len(x)))
    m = x[idx].mean(1)
    return float(x.mean()), float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def main(d):
    df = load(d)
    if "skipped" in df:
        sk = df[df["skipped"].notna()]
        print("skipped items:", len(sk), sk.groupby(["model", "variant"]).size().to_dict() if len(sk) else "")
        df = df[df["skipped"].isna()]
    ref = df[df.config == REF].set_index(["model", "uid"])
    out = []
    for (m, c), g in df[df.config != REF].groupby(["model", "config"]):
        g = g.set_index("uid")
        rr = ref.loc[m].reindex(g.index)
        g = g.assign(nll_ref=rr["nll"], pred_ref=rr.get("pred"))
        g["r"] = (g["nll"] - g["nll_ref"]) / g["nll_ref"]
        g["dbits"] = (g["nll"] - g["nll_ref"]) / LN2
        out.append(g.reset_index())
    q = pd.concat(out)
    lines = ["# Kill test summary (auto-generated)", "",
             f"Data dir: `{os.path.relpath(d, ROOT)}`; reference = {REF}; bootstrap B={B}", ""]

    # --- sanity gates ---
    bel = ref.reset_index()
    bel = bel[bel.src == "belebele"]
    acc = bel.assign(ok=(bel["pred"] == bel["answer"])).groupby(["model", "variant"])["ok"].mean().unstack(0)
    lines += ["## Reference (Q8_0) Belebele accuracy", "", acc.round(3).to_markdown(), ""]
    gates = {}
    for m in acc.columns:
        gates[m] = bool(acc.loc["eng_Latn", m] >= 0.70 and acc.loc["urd_Arab", m] >= 0.40)
    lines += [f"Sanity gates (eng>=0.70 and urd_Arab>=0.40): {gates}", ""]

    # --- per variant summary ---
    summ = q.groupby(["model", "config", "src", "variant"]).agg(
        n=("r", "size"), r_mean=("r", "mean"), dbits_mean=("dbits", "mean"),
        kl_tok=("kl_mean", "mean"), top1=("top1_agree", "mean")).reset_index()
    belq = q[q.src == "belebele"].copy()
    belq["acc"] = belq["pred"] == belq["answer"]
    belq["flip"] = belq["pred"] != belq["pred_ref"]
    accq = belq.groupby(["model", "config", "variant"]).agg(acc=("acc", "mean"), flip=("flip", "mean")).reset_index()
    summ = summ.merge(accq, on=["model", "config", "variant"], how="left")
    summ.to_csv(os.path.join(ROOT, "results", "killtest_variant_summary.csv"), index=False)

    # --- paired script gaps ---
    gaps = []
    for src, pairs in (("belebele", D.BELEBELE_PAIRS), ("flores", D.FLORES_PAIRS)):
        for (m, c), g in q[q.src == src].groupby(["model", "config"]):
            for lang, (a, b) in pairs.items():
                ga = g[g.variant == a].set_index("key")["r"]
                gb = g[g.variant == b].set_index("key")["r"]
                k = ga.index.intersection(gb.index)
                if len(k) == 0:
                    continue
                dlt = (ga[k] - gb[k]).values
                mean, lo, hi = boot_ci(dlt)
                base = float(np.nanmean([ga[k].mean(), gb[k].mean()]))
                gaps.append({"src": src, "model": m, "config": c, "lang": lang, "a": a, "b": b, "n": len(k),
                             "r_a": float(ga[k].mean()), "r_b": float(gb[k].mean()), "G": mean, "lo": lo, "hi": hi,
                             "G_rel": abs(mean) / base if base > 0 else float("nan"),
                             "sig": bool(lo > 0 or hi < 0)})
    gaps = pd.DataFrame(gaps)
    gaps.to_csv(os.path.join(ROOT, "results", "killtest_pair_gaps.csv"), index=False)

    # --- decision rules (PLAN.md §5) ---
    lines += ["## Decision rules", ""]
    go_script = False
    for m in sorted(q.model.unique()):
        for c in ["Q3_K_M", "Q2_K"]:
            g = gaps[(gaps.src == "belebele") & (gaps.model == m) & (gaps.config == c) & (gaps.lang.isin(KILL_PAIRS))]
            npass = int(((g.sig) & (g.G_rel >= 0.25)).sum())
            lines.append(f"- {m} {c}: pairs passing (CI excludes 0 and |G| >= 0.25 x mean r): {npass}/6 "
                         f"-> {list(g[(g.sig) & (g.G_rel >= 0.25)].lang)}")
            go_script |= npass >= 3
    spread_ok = False
    for m in sorted(q.model.unique()):
        s = summ[(summ.model == m) & (summ.config == "Q3_K_M") & (summ.src == "belebele") & (summ.variant != "eng_Latn")]
        if len(s):
            ratio = s.r_mean.max() / max(s.r_mean.min(), 1e-12)
            a0 = acc[m].drop("eng_Latn")
            drop = (a0 - s.set_index("variant")["acc"].reindex(a0.index))
            rng_drop = float(drop.max() - drop.min())
            lines.append(f"- {m} Q3_K_M language spread: max/min mean r = {ratio:.2f}; accuracy-drop range = {100*rng_drop:.1f} pts")
            spread_ok |= (ratio >= 1.5) or (rng_drop >= 0.05)
    kv_alive = False
    for m in sorted(q.model.unique()):
        s = summ[(summ.model == m) & (summ.config == "Q8_0-kvq4_0") & (summ.src == "belebele")]
        nv = int(((s.r_mean >= 0.005) | (s.flip >= 0.02)).sum())
        lines.append(f"- {m} KV q4_0: variants with mean r >= 0.5% or flip >= 2%: {nv}")
        kv_alive |= nv >= 3
    have = set(q.config.unique())
    if not {"Q3_K_M", "Q2_K"} <= have:
        verdict = f"INCOMPLETE (weight-quant configs missing: {sorted({'Q3_K_M', 'Q2_K'} - have)})"
    else:
        verdict = "GO (script/fertility framing)" if go_script else ("GO-REPOSITION (it is the language)" if spread_ok else "KILL")
    lines += ["", f"**Verdict: {verdict}.** KV-quant arm headline: {'yes' if kv_alive else 'no (move KV arm to eviction)'}", ""]

    # --- crossover early read ---
    lines += ["## Crossover early read (sign of G = r_native - r_romanized)", ""]
    cx = gaps[(gaps.src == "belebele") & gaps.lang.isin(["urd", "hin", "ben", "npi", "sin", "arb", "zho"])]
    if len(cx):
        piv = cx.pivot_table(index=["config", "lang"], columns="model", values="G")
        lines += [piv.round(4).to_markdown(), ""]
    lines += ["## Pair gaps (Belebele)", "",
              gaps[gaps.src == "belebele"][["model", "config", "lang", "r_a", "r_b", "G", "lo", "hi", "G_rel", "sig"]]
              .round(4).to_markdown(index=False), "",
              "## Pair gaps (FLORES-200)", "",
              gaps[gaps.src == "flores"][["model", "config", "lang", "r_a", "r_b", "G", "lo", "hi", "G_rel", "sig"]]
              .round(4).to_markdown(index=False), "",
              "## Per-variant summary (Belebele)", "",
              summ[summ.src == "belebele"].drop(columns=["src"]).round(4).to_markdown(index=False), ""]
    with open(os.path.join(ROOT, "results", "killtest_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines[:40]))


if __name__ == "__main__":
    main(sys.argv[1])
