"""Main analysis: decomposition of the native-vs-romanized gap.

For every model x config x same-language pair x passage we compute
    log KLsum ratio  = log(KL_native / KL_rom)         (content-normalised divergence gap)
                     = log tok ratio  + log per-token-KL ratio
and ask how much of it is explained by
    fertility   : log(n_tok_native / n_tok_rom)                         (per passage)
    competence  : log(bits_ref_native / bits_ref_rom)                   (how much harder the
                  full-precision model finds the same content in the native script)
plus a per-language residual (candidate script effect).

Also: competence-matched answer flips (Belebele), controlling for the reference margin.

  uv run --with numpy --with pandas --with statsmodels --with tabulate python -I scripts/analyze_main.py DIR [DIR ...]
Each DIR holds <model>__<config>[__sK].jsonl files with a Q8_0 reference.
"""
import glob
import json
import math
import os
import sys

import numpy as np
import pandas as pd
import warnings

import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
from sol import data as D  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
LN2 = math.log(2)
REF = "Q8_0"


def load(dirs):
    rows = []
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "*.jsonl"))):
            model, cfg = os.path.basename(f)[:-6].split("__")[:2]
            for line in open(f, encoding="utf-8"):
                r = json.loads(line)
                if r.get("skipped"):
                    continue
                r["model"], r["config"], r["run"] = model, cfg, os.path.basename(os.path.normpath(d))
                rows.append(r)
    df = pd.DataFrame(rows)
    # if a (model, config, uid) appears in several runs keep the first (runs repeat the reference)
    return df.drop_duplicates(["model", "config", "uid"])


def pairs_for(src):
    return {"belebele": D.BELEBELE_PAIRS, "flores": D.FLORES_PAIRS,
            "dakshina": {k: v for k, v in D.DAKSHINA_LANGS.items()}}[src]


def pair_table(df):
    ref = df[df.config == REF].set_index(["model", "uid"])
    q = df[df.config != REF].copy()
    q = q.join(ref[["nll", "pred", "letter_lp"]].rename(columns={"nll": "nll_ref", "pred": "pred_ref",
                                                                "letter_lp": "letter_lp_ref"}),
               on=["model", "uid"])
    out = []
    for src in q.src.unique():
        for lang, (a, b) in pairs_for(src).items():
            A = q[(q.src == src) & (q.variant == a)].set_index(["model", "config", "key"])
            Bq = q[(q.src == src) & (q.variant == b)].set_index(["model", "config", "key"])
            k = A.index.intersection(Bq.index)
            if not len(k):
                continue
            A, Bq = A.loc[k], Bq.loc[k]
            t = pd.DataFrame({
                "src": src, "lang": lang,
                "kl_nat": A["kl_sum"].values, "kl_rom": Bq["kl_sum"].values,
                "tok_nat": A["n_tok_text"].values, "tok_rom": Bq["n_tok_text"].values,
                "bits_ref_nat": A["nll_ref"].values / LN2, "bits_ref_rom": Bq["nll_ref"].values / LN2,
                "flip_nat": (A["pred"] != A["pred_ref"]).values if "pred" in A else np.nan,
                "flip_rom": (Bq["pred"] != Bq["pred_ref"]).values if "pred" in Bq else np.nan,
                "ok_ref_nat": (A["pred_ref"] == A["answer"]).values, "ok_ref_rom": (Bq["pred_ref"] == Bq["answer"]).values,
            }, index=k).reset_index()
            out.append(t)
    t = pd.concat(out, ignore_index=True)
    eps = 1e-6
    t["y"] = np.log((t.kl_nat + eps) / (t.kl_rom + eps))
    t["x_fert"] = np.log(t.tok_nat / t.tok_rom)
    t["x_comp"] = np.log(t.bits_ref_nat / t.bits_ref_rom)
    t["y_tok"] = t.y - t.x_fert            # log per-token KL ratio
    return t


def decompose(t, lines):
    lines += ["## Decomposition: log(KL_native/KL_rom) ~ fertility + competence; OLS, SEs clustered by passage", ""]
    res = []
    for (m, c, src), g in t.groupby(["model", "config", "src"]):
        g = g[np.isfinite(g.y) & np.isfinite(g.x_comp)]
        if len(g) < 30 or g.lang.nunique() < 2:
            continue
        try:
            codes = pd.factorize(g["key"])[0]
            fit = smf.ols("y ~ x_fert + x_comp", g).fit(cov_type="cluster", cov_kwds={"groups": codes})
            p = fit.params; ci = fit.conf_int()
            res.append({"model": m, "config": c, "src": src, "n": len(g),
                        "b_fert": p["x_fert"], "b_fert_lo": ci.loc["x_fert", 0], "b_fert_hi": ci.loc["x_fert", 1],
                        "b_comp": p["x_comp"], "b_comp_lo": ci.loc["x_comp", 0], "b_comp_hi": ci.loc["x_comp", 1],
                        "intercept": p["Intercept"], "r2": fit.rsquared})
        except Exception as e:  # pragma: no cover
            res.append({"model": m, "config": c, "src": src, "n": len(g), "error": str(e)[:80]})
    r = pd.DataFrame(res)
    lines += [r.round(3).to_markdown(index=False), "",
              "Reading: b_fert = 1 means divergence grows in proportion to tokens; b_comp > 0 means the variant the "
              "full-precision model finds harder (more bits for the same content) diverges more.", ""]
    # per-language residual after fertility (per-token KL ratio), pooled over items
    lines += ["## Per-token KL ratio native/romanized (geometric mean; 1 = equal per token)", ""]
    pt = t.groupby(["src", "lang", "model", "config"]).y_tok.mean().apply(np.exp).unstack(["model", "config"])
    lines += [pt.round(2).to_markdown(), ""]
    return r


def flips(t, lines):
    b = t[t.src == "belebele"].copy()
    lines += ["## Answer flips, competence-matched (Belebele; only passages where the reference is correct in BOTH scripts)", ""]
    m = b[b.ok_ref_nat & b.ok_ref_rom]
    f = m.groupby(["model", "config", "lang"]).agg(n=("flip_nat", "size"), flip_nat=("flip_nat", "mean"),
                                                    flip_rom=("flip_rom", "mean")).reset_index()
    f["diff_pts"] = 100 * (f.flip_nat - f.flip_rom)
    lines += [f.round(3).to_markdown(index=False), ""]
    return f


def main(dirs):
    df = load(dirs)
    t = pair_table(df)
    t.to_csv(os.path.join(ROOT, "results", "pairs_itemlevel.csv"), index=False)
    lines = ["# Main analysis (auto-generated)", "", f"Inputs: {', '.join(os.path.relpath(d, ROOT) for d in dirs)}", "",
             f"Models: {sorted(df.model.unique())}; configs: {sorted(df.config.unique())}; "
             f"items: {len(df)}", ""]
    decompose(t, lines)
    flips(t, lines)
    path = os.path.join(ROOT, "results", "main_analysis.md")
    open(path, "w", encoding="utf-8").write("\n".join(lines))
    print("\n".join(lines[:60]))


if __name__ == "__main__":
    main(sys.argv[1:])
