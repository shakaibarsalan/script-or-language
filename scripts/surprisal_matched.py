"""R6 (review): is the romanized per-token penalty explained by the reference model's uncertainty at each token?

For each model x config and each Belebele/Dakshina pair, tokens are binned by reference surprisal (-log p_ref of the
actual next token, from the Q8_0 run). Within each bin we compare mean per-token KL (native vs romanized), then
combine the bins with weights = pooled token share per bin (a surprisal-standardised per-token ratio).
  matched log-ratio ~ 0  -> the per-token penalty is explained by reference uncertainty
  matched log-ratio < 0  -> romanized tokens diverge more even at equal reference surprisal
  uv run --with numpy --with pandas --with tabulate python -I scripts/surprisal_matched.py
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from sol import data as D  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
DIRS = {"llama31-8b": "results/raw/w2-llama31/results/w2main", "qwen35-9b": "results/raw/w2-qwen35/results/w2main",
        "gemma4-12b": "results/raw/w2-gemma4/results/w2main", "gemma3-12b": "results/raw/w2-gemma3/results/w2main"}
CFG = ["Q4_K_M", "Q3_K_M", "Q8_0-kvq4_0"]
EDGES = np.array([0, 0.25, 0.5, 1, 2, 4, 8, 1e9])
PAIRS = {"belebele": {k: v for k, v in D.BELEBELE_PAIRS.items() if k not in ("zho",)}, "dakshina": D.DAKSHINA_LANGS,
         "flores": D.FLORES_PAIRS}


def load_tok(model, cfg):
    out = {}
    for f in glob.glob(os.path.join(ROOT, DIRS[model], f"{model}__{cfg}_tok.npz")) + \
             glob.glob(os.path.join(ROOT, DIRS[model], f"{model}__{cfg}__s*_tok.npz")):
        z = np.load(f, allow_pickle=True)
        for u, lp, kl in zip(z["uids"], z["lp"], z["kl"]):
            out[str(u)] = (np.asarray(lp, np.float32), np.asarray(kl, np.float32))
    return out


rows = []
for m in DIRS:
    ref = load_tok(m, "Q8_0")
    if not ref:
        continue
    for c in CFG:
        q = load_tok(m, c)
        if not q:
            continue
        for src, pairs in PAIRS.items():
            for lang, (a, b) in pairs.items():
                acc = {}
                for v, side in ((a, "nat"), (b, "rom")):
                    s_all, k_all = [], []
                    for u, (lp_r, _) in ref.items():
                        if not u.startswith(f"{src}|{v}|") or u not in q:
                            continue
                        kl = q[u][1]
                        if len(kl) != len(lp_r) or not len(kl):
                            continue
                        s_all.append(-lp_r); k_all.append(kl)
                    if s_all:
                        acc[side] = (np.concatenate(s_all), np.concatenate(k_all))
                if len(acc) < 2:
                    continue
                (sn, kn), (sr, kr) = acc["nat"], acc["rom"]
                bn = np.digitize(sn, EDGES) - 1; br = np.digitize(sr, EDGES) - 1
                w = np.bincount(np.concatenate([bn, br]), minlength=len(EDGES) - 1).astype(float)
                mn = np.array([kn[bn == i].mean() if (bn == i).sum() >= 20 else np.nan for i in range(len(EDGES) - 1)])
                mr = np.array([kr[br == i].mean() if (br == i).sum() >= 20 else np.nan for i in range(len(EDGES) - 1)])
                ok = ~np.isnan(mn) & ~np.isnan(mr)
                if ok.sum() < 3:
                    continue
                matched = np.log((w[ok] * mn[ok]).sum() / (w[ok] * mr[ok]).sum())
                raw = np.log(kn.mean() / kr.mean())
                rows.append(dict(model=m, config=c, src=src, lang=lang, raw_logratio=raw, matched_logratio=matched,
                                 surpr_nat=float(np.mean(sn)), surpr_rom=float(np.mean(sr))))
if not rows:  # the public release has no per-token arrays (*_tok.npz); keep the shipped CSV instead of overwriting it
    print("per-token arrays (*_tok.npz) not found: kept results/surprisal_matched.csv as shipped; "
          "scripts/surprisal_ci.py works from it")
    sys.exit(0)
df = pd.DataFrame(rows)
df.to_csv(os.path.join(ROOT, "results", "surprisal_matched.csv"), index=False)
lines = ["# R6. Per-token KL ratio native/romanized, raw vs reference-surprisal matched (log scale; <0 = romanized worse)\n"]
summ = []
for c in CFG:
    for excl, lab in ((["sin", "si"], "excl. Sinhala"), ([], "all")):
        x = df[(df.config == c) & ~df.lang.isin(excl) & (df.src != "flores")]
        summ.append(dict(config=c, sample=lab, n=len(x), raw=round(x.raw_logratio.mean(), 2), matched=round(x.matched_logratio.mean(), 2),
                         share_matched_neg=f"{int((x.matched_logratio < 0).sum())}/{len(x)}",
                         mean_surprisal_nat=round(x.surpr_nat.mean(), 2), mean_surprisal_rom=round(x.surpr_rom.mean(), 2)))
s = pd.DataFrame(summ)
lines.append(s.to_markdown(index=False))
lines.append("\nPer pair at Q3_K_M:\n")
lines.append(df[df.config == "Q3_K_M"].round(2).to_markdown(index=False))
open(os.path.join(ROOT, "results", "surprisal_matched.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\n".join(lines[:3]))
