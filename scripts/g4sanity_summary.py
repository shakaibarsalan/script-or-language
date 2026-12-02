"""Diagnostic run 12a (EXTENSION-25NOV.md D12a-c): summarise results/raw/g4sanity/g4sanity.json (kernel
kaggle/acct2/sol-g4hf-sanity: google/gemma-4-12B-it, HF transformers BF16 on CPU) into results/g4sanity.json.
  python3 -I scripts/g4sanity_summary.py
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
d = json.load(open(os.path.join(ROOT, "results", "raw", "g4sanity", "g4sanity.json"), encoding="utf-8"))
r2 = lambda x: round(float(x), 2)  # noqa: E731
N = {"transformers": d["transformers"], "class": d["class"], "bos_id": d["bos_id"],
     "eng_n_passages": len(d["eng"]), "dak_urd_n_items": len(d["dak_urd"]),
     "eng_mean": {k: r2(v) for k, v in d["eng_mean"].items()}, "dak_urd_mean": {k: r2(v) for k, v in d["dak_urd_mean"].items()},
     "eng_top1_pct": round(100 * d["eng_mean"]["top1"]), "dak_top1_pct": round(100 * d["dak_urd_mean"]["top1"]),
     "generate": d["generate"]}
N["D12b_holds"] = N["eng_mean"]["nll_shift1"] <= 3.5
N["D12c_holds"] = all(d[p]["nll_shift1"] < min(d[p]["nll_shift2"], d[p]["nll_shift3"]) for p in ["eng_mean", "dak_urd_mean"])
N["D12a_note"] = ("chat prompt: coherent answer; plain-text prompts: 'Paris.' then the model's own '<|channel>thought' / '<turn|>' "
                  "markers, a degenerate repetition, or a chat-style reply, i.e. it does not continue plain text")
json.dump(N, open(os.path.join(ROOT, "results", "g4sanity.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print({k: N[k] for k in ["eng_mean", "dak_urd_mean", "D12b_holds", "D12c_holds", "eng_top1_pct", "dak_top1_pct"]})
