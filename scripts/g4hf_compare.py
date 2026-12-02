"""Review round 9: Gemma-4 reference NLL in Hugging Face transformers (BF16, CPU) vs llama.cpp Q8_0, same items.

Input: results/raw/g4hf/g4hf.json (Kaggle CPU kernel kaggle/acct2/sol-g4hf-check: google/gemma-4-12B-it, 40 Dakshina
items, Urdu and Hindi, native and romanized, "<bos>" + text) and the llama.cpp Q8_0 records in results/raw/w2-gemma4.
Output: results/g4hf_check.json
  python3 -I scripts/g4hf_compare.py
"""
import glob
import json
import os
import statistics as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
hf = json.load(open(os.path.join(ROOT, "results", "raw", "g4hf", "g4hf.json"), encoding="utf-8"))
ref = {}
for f in glob.glob(os.path.join(ROOT, "results", "raw", "w2-gemma4", "results", "w2main", "gemma4-12b__Q8_0__s*.jsonl")):
    for line in open(f, encoding="utf-8"):
        r = json.loads(line)
        if r["src"] == "dakshina":
            ref[(r["variant"], r["key"])] = r
rows = [(h, ref[(h["variant"], h["key"])]) for h in hf if (h["variant"], h["key"]) in ref]
assert len(rows) == len(hf) == 40 and all(h["bos_ok"] and h["n_tok"] == r["n_tok_text"] for h, r in rows)
out = {"n_items": len(rows), "by_variant": {}}
for v in ["urd_Arab", "urd_Latn", "hin_Deva", "hin_Latn"]:
    x = [(h, r) for h, r in rows if h["variant"] == v]
    hn = sum(h["nll"] for h, _ in x) / sum(h["n_tok"] for h, _ in x)
    ln = sum(r["nll"] for _, r in x) / sum(r["n_tok_text"] for _, r in x)
    out["by_variant"][v] = {"hf_bf16_nll_per_tok": round(hn, 2), "llamacpp_q8_nll_per_tok": round(ln, 2),
                            "hf_entropy_per_tok": round(st.mean(h["entropy_per_tok"] for h, _ in x), 2),
                            "hf_top1_acc": round(st.mean(h["top1_acc"] for h, _ in x), 2)}
d = [abs(h["nll_per_tok"] - r["nll"] / r["n_tok_text"]) for h, r in rows]
out["max_abs_item_diff"] = round(max(d), 2)
out["mean_abs_item_diff"] = round(st.mean(d), 2)
V = out["by_variant"].values()
out["hf_nll_range"] = [round(min(v["hf_bf16_nll_per_tok"] for v in V), 1), round(max(v["hf_bf16_nll_per_tok"] for v in V), 1)]
out["hf_entropy_range"] = [round(min(v["hf_entropy_per_tok"] for v in V), 1), round(max(v["hf_entropy_per_tok"] for v in V), 1)]
out["hf_top1_range"] = [round(min(v["hf_top1_acc"] for v in V), 2), round(max(v["hf_top1_acc"] for v in V), 2)]
json.dump(out, open(os.path.join(ROOT, "results", "g4hf_check.json"), "w", encoding="utf-8"), indent=1)
print(json.dumps(out, indent=1))
