"""Is Q8_0 an adequate reference? Score BF16 (reference), Q8_0, Q4_K_M and Q3_K_M with the same llama.cpp scorer
(src/sol/score.py, llama-cpp-python 0.3.37, Metal on the Mac) on the 200 kill-test Belebele passages x 15 variants.

From the output: KL(BF16 -> Q8_0) per script, and the per-pair residual rho of Q4_K_M / Q3_K_M with a BF16 reference,
to compare with the Q8_0-reference numbers from the Kaggle runs (scripts/summarize_bf16ref.py).
  .venv-lcp/bin/python -I scripts/mac_bf16_ref.py --model llama31-8b --dir ~/models/gguf/llama31-8b
"""
import argparse
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from sol import data as D  # noqa: E402
from sol import score as S  # noqa: E402

FILES = {  # model -> (family, BF16 file, Q8_0 file, n_ctx); the K-quants are our plain quants from Kaggle
    "llama31-8b": ("llama3", "Llama-3.1-8B-Instruct-BF16.gguf", "Meta-Llama-3.1-8B-Instruct-Q8_0.gguf", 3328),
    "qwen35-9b": ("qwen35", "Qwen3.5-9B-BF16.gguf", "Qwen3.5-9B-Q8_0.gguf", 1536),
}

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, choices=list(FILES))
ap.add_argument("--dir", required=True)
ap.add_argument("--n", type=int, default=200)
a = ap.parse_args()
fam, bf16, q8, n_ctx = FILES[a.model]
d = os.path.expanduser(a.dir)


def find(name):
    hits = glob.glob(os.path.join(d, "**", name), recursive=True)
    assert hits, f"missing {name} under {d}"
    return hits[0]


configs = [{"name": "BF16", "path": find(bf16), "kv": "f16", "threads": 8},
           {"name": "Q8_0", "path": find(q8), "kv": "f16", "threads": 8},
           {"name": "Q4_K_M", "path": find(f"{a.model}-Q4_K_M.gguf"), "kv": "f16", "threads": 8},
           {"name": "Q3_K_M", "path": find(f"{a.model}-Q3_K_M.gguf"), "kv": "f16", "threads": 8}]
keys = json.load(open(os.path.join(ROOT, "data", "evalsets", "killtest_v1_selection.json")))["belebele_keys"][:a.n]
bele = D.load_belebele(os.path.join(ROOT, "data", "raw"))
items = D.build_items(bele, {}, {"belebele_keys": keys, "flores_idx": []}, fam)
print(a.model, len(items), "items", [c["name"] for c in configs], flush=True)
S.run_configs(a.model, fam, configs, items, os.path.join(ROOT, "results", "raw", "mac-bf16ref"), n_ctx,
              log=lambda *x: print(*x, flush=True))
print("done", flush=True)
