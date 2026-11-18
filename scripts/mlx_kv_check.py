"""MLX cross-check of KV-cache quantization sensitivity (run on the Mac; independent of llama.cpp).

Question: is Gemma-4's large KV-quant KL (llama.cpp, CUDA and CPU backends) a property of the model, or of
llama.cpp's Gemma-4 implementation?
Here mlx-lm's own model code and its own quantized KV cache (affine, group 64) are used instead.

Same 25 items as the sol-kv-diag kernel: 5 kill-test passages x {eng_Latn, urd_Arab, urd_Latn, hin_Deva, hin_Latn}.
Reference = same MLX weights with an unquantized KV cache. Metric = the same coarse KL as the Kaggle pipeline
(top-32 of the reference + one rest bucket), plus the full-vocab KL (exact, cheap here).
Modes: kv8 / kv4 for ALL layers; kv4 for GLOBAL (non-sliding) layers only, where the cache types allow it.

  pip install -U mlx-lm numpy
  python scripts/mlx_kv_check.py --model <mlx repo or local path> --family gemma4 --out results/mlx_kv_gemma4.json
Status: written on 18 Nov on Windows, NOT yet run (needs the Mac). Fix small API drifts if mlx-lm changed.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
from sol import data as D  # noqa: E402

VARIANTS = ["eng_Latn", "urd_Arab", "urd_Latn", "hin_Deva", "hin_Latn"]
TOPK = 32


def build_cache(model, mode):
    """mode: None | ('all', bits) | ('global', bits)"""
    from mlx_lm.models.cache import make_prompt_cache, QuantizedKVCache, KVCache
    base = make_prompt_cache(model)
    if mode is None:
        return base, []
    scope, bits = mode
    out, quantized = [], []
    for i, c in enumerate(base):
        name = type(c).__name__
        is_global = isinstance(c, KVCache) and name == "KVCache"
        if scope == "global" and not is_global:
            out.append(c)
            continue
        try:
            out.append(c.to_quantized(group_size=64, bits=bits))
        except Exception:
            # sliding-window caches may not support quantization; our prompts are shorter than the window,
            # so a plain quantized cache is equivalent for them
            out.append(QuantizedKVCache(group_size=64, bits=bits))
        quantized.append(f"{i}:{name}")
    return out, quantized


def logprobs(model, ids, mode):
    import mlx.core as mx
    cache, q = build_cache(model, mode)
    logits = model(mx.array(ids)[None], cache=cache)[0].astype(mx.float32)
    lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    mx.eval(lp)
    return np.array(lp), q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--family", required=True, choices=list(D.CHAT))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from mlx_lm import load
    model, tok = load(a.model)
    raw = os.path.join(ROOT, "data", "raw")
    bele = D.load_belebele(raw); flores = D.load_flores200(raw)
    keys = json.load(open(os.path.join(ROOT, "data", "evalsets", "killtest_v1_selection.json")))["belebele_keys"][:5]
    items = [it for it in D.build_items(bele, flores, {"belebele_keys": keys, "flores_idx": []}, a.family)
             if it["variant"] in VARIANTS]
    enc = lambda s: tok.encode(s, add_special_tokens=False) if s else []
    modes = {"kv8_all": ("all", 8), "kv4_all": ("all", 4), "kv4_global": ("global", 4)}
    res = {m: {v: {"kl_top": [], "kl_full": [], "top1": []} for v in VARIANTS} for m in modes}
    qinfo = {}
    t0 = time.time()
    for it in items:
        pre, txt, suf = enc(it["prefix"]), enc(it["text"]), enc(it["suffix"])
        ids = pre + txt + suf
        p0, p1 = len(pre), len(pre) + len(txt)
        ref, _ = logprobs(model, ids, None)
        R = ref[p0 - 1:p1 - 1]
        tk = np.argpartition(R, -TOPK, axis=1)[:, -TOPK:]
        ar = np.arange(R.shape[0])[:, None]
        for m, mode in modes.items():
            q, ql = logprobs(model, ids, mode)
            qinfo[m] = ql
            Q = q[p0 - 1:p1 - 1]
            P = np.exp(R[ar, tk]); Qk = np.exp(Q[ar, tk])
            Pt = np.clip(1 - P.sum(1), 1e-12, None); Qt = np.clip(1 - Qk.sum(1), 1e-12, None)
            kl_top = (P * (R[ar, tk] - Q[ar, tk])).sum(1) + Pt * (np.log(Pt) - np.log(Qt))
            kl_full = (np.exp(R) * (R - Q)).sum(1)
            r = res[m][it["variant"]]
            r["kl_top"].append(float(np.clip(kl_top, 0, None).mean()))
            r["kl_full"].append(float(np.clip(kl_full, 0, None).mean()))
            r["top1"].append(float((R.argmax(1) == Q.argmax(1)).mean()))
        print(f"{it['variant']} {len(ids)} tok, {time.time() - t0:.0f}s", flush=True)
    summary = {m: {v: {k: round(float(np.mean(x)), 5) for k, x in d.items()} for v, d in vv.items()}
               for m, vv in res.items()}
    out = {"model": a.model, "family": a.family, "quantized_layers": qinfo, "summary": summary}
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
