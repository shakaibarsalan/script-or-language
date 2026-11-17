"""Week-2 selection (all 488 passages) + longest prompt per tokenizer (sets n_ctx)."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
from sol import data as D
from tokenizers import Tokenizer
sys.stdout.reconfigure(encoding="utf-8")
raw = os.path.join(ROOT, "data", "raw")
bele = D.load_belebele(raw, download=False); flores = D.load_flores200(raw, download=False)
old = json.load(open(os.path.join(ROOT, "data", "evalsets", "killtest_v1_selection.json")))
keys = D.select_all_passages(bele)
sel = {"belebele_keys": keys, "flores_idx": old["flores_idx"],
       "belebele_new_keys": [k for k in keys if k not in set(old["belebele_keys"])]}
json.dump(sel, open(os.path.join(ROOT, "data", "evalsets", "week2_selection.json"), "w"), indent=0)
print("passages", len(keys), "new vs kill test", len(sel["belebele_new_keys"]))
for fam, tf in {"llama3": "llama31", "gemma3": "gemma3", "qwen35": "qwen35", "gemma4": "gemma4", "qwen3": "qwen3"}.items():
    tok = Tokenizer.from_file(os.path.join(ROOT, "data", "tok", tf + ".json"))
    items = D.build_items(bele, flores, {"belebele_keys": keys, "flores_idx": old["flores_idx"]}, fam)
    tot, mx = 0, (0, "")
    for it in items:
        n = sum(len(tok.encode(x, add_special_tokens=False).ids) for x in (it["prefix"], it["text"], it["suffix"]) if x)
        tot += n; mx = max(mx, (n, it["variant"]))
    print(f"{fam}: items={len(items)} tokens/config={tot} longest={mx}")
