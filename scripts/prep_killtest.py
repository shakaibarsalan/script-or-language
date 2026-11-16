"""Select the week-1 kill-test subset and check prompt lengths per tokenizer.

Usage: uv run --with tokenizers python -I scripts/prep_killtest.py
Writes data/evalsets/killtest_v1_selection.json (committed) and prints the
longest prompt per model family, used to set n_ctx in the Kaggle kernel.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
from sol import data as D  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
raw = os.path.join(ROOT, "data", "raw")
bele = D.load_belebele(raw)
flores = D.load_flores200(raw)
sel = D.select_killtest(bele, flores)
os.makedirs(os.path.join(ROOT, "data", "evalsets"), exist_ok=True)
with open(os.path.join(ROOT, "data", "evalsets", "killtest_v1_selection.json"), "w") as f:
    json.dump(sel, f, indent=0)
print("belebele keys", len(sel["belebele_keys"]), "flores idx", len(sel["flores_idx"]))

from tokenizers import Tokenizer  # noqa: E402
fam_tok = {"llama3": "llama31", "gemma3": "gemma3", "qwen3": "qwen3"}
for fam, tf in fam_tok.items():
    tok = Tokenizer.from_file(os.path.join(ROOT, "data", "tok", tf + ".json"))
    items = D.build_items(bele, flores, sel, fam)
    lens = {}
    tot = 0
    for it in items:
        n = (len(tok.encode(it["prefix"], add_special_tokens=False).ids)
             + len(tok.encode(it["text"], add_special_tokens=False).ids)
             + (len(tok.encode(it["suffix"], add_special_tokens=False).ids) if it["suffix"] else 0))
        v = it["variant"] + ("" if it["src"] == "belebele" else "/fl")
        lens.setdefault(v, []).append(n)
        tot += n
    worst = sorted(((max(l), v) for v, l in lens.items()), reverse=True)[:4]
    print(f"{fam}: items={len(items)} total_tokens={tot} max={worst}")
