"""K-only / V-only / K+V q8_0 KV-cache arm: mean per-token KL and top-1 agreement on the 200 kill-test Belebele passages.
Writes results/w2_kv_split.txt (per variant, then per model x config). Every model with a w2kv run is included.
  uv run --with pandas --with tabulate python -I scripts/kv_split.py
"""
import glob
import json
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")
CFGS = ["Q8_0-kq4_0", "Q8_0-kvq8_0", "Q8_0-vq4_0"]
kill = set(json.load(open(os.path.join(ROOT, "data", "evalsets", "killtest_v1_selection.json")))["belebele_keys"])
rows = []
for f in sorted(glob.glob(os.path.join(ROOT, "results", "raw", "w2-*", "results", "w2kv", "*.jsonl"))):
    model, cfg = os.path.basename(f)[:-6].split("__")[:2]
    if cfg not in CFGS:
        continue
    for line in open(f, encoding="utf-8"):
        r = json.loads(line)
        if r.get("skipped") or r["src"] != "belebele" or r["key"] not in kill:
            continue
        rows.append({"model": model, "config": cfg, "uid": r["uid"], "variant": r["variant"],
                     "kl": r["kl_mean"], "top1": r["top1_agree"]})
df = pd.DataFrame(rows).drop_duplicates(["model", "config", "uid"])
per_var = df.groupby(["variant", "model", "config"]).kl.mean().unstack(["model", "config"]).sort_index(axis=1).round(4)
per_cfg = df.groupby(["model", "config"])[["kl", "top1"]].mean().round(4)
txt = per_var.to_markdown() + "\n" + per_cfg.to_markdown() + "\n"
open(os.path.join(ROOT, "results", "w2_kv_split.txt"), "w", encoding="utf-8").write(txt)
print(txt)
