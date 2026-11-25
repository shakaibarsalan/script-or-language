"""MLX cross-check of KV-cache quantization sensitivity (run on the Mac; independent of llama.cpp).

Question: is Gemma-4's large KV-quant KL (llama.cpp, CUDA and CPU backends) a property of the model, or of
llama.cpp's Gemma-4 implementation? Here mlx-lm's own model code and its own quantized KV cache are used instead.

Items: the first N kill-test Belebele passages (default 5, as in the sol-kv-diag kernel) x
{eng_Latn, urd_Arab, urd_Latn, hin_Deva, hin_Latn}, in the same chat framing as the Kaggle runs.
Reference = the same MLX weights with an unquantized (bf16) KV cache. Metrics on the passage tokens: the same
coarse KL as the Kaggle pipeline (top-32 of the reference + one rest bucket, a lower bound), the exact full-vocab
KL, and top-1 agreement.

Modes (MLX affine quantization; llama.cpp q4_0/q8_0 are symmetric blocks of 32 with a Hadamard rotation, so absolute
values are not comparable to llama.cpp, only the ranking of models is):
  kv8_all, kv4_all     mlx-lm QuantizedKVCache (group 64) on every attention layer
  kv4_all_g32          same with group 32 (the q4_0 block size)
  kv4_global           only full-attention (global) layers quantized
  kv4_sliding          only sliding-window layers quantized
  k4_all, v4_all       only keys / only values quantized (simulated: quantize + dequantize, group 64)
  kv4_all_sim          keys and values simulated the same way (sanity check against kv4_all)
Linear-attention state (Qwen3.5's Gated DeltaNet layers) is never quantized, as in llama.cpp.
Sliding-window layers get a plain QuantizedKVCache in the native modes (mlx-lm cannot quantize its rotating cache);
this is exact because every prompt is shorter than the window (asserted).

Resumable: per-item rows go to <out>_items.jsonl and finished (item, mode) pairs are skipped on restart.

  python scripts/mlx_kv_check.py --model ~/models/gemma4-12b-mlx8 --family gemma4 --out results/mlx_kv_gemma4.json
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
# name: (kind, scope, bits, group, quantize_keys, quantize_values)
MODES = {
    "kv8_all": ("native", "all", 8, 64, True, True),
    "kv4_all": ("native", "all", 4, 64, True, True),
    "kv4_all_g32": ("native", "all", 4, 32, True, True),
    "kv4_global": ("native", "global", 4, 64, True, True),
    "kv4_sliding": ("native", "sliding", 4, 64, True, True),
    "k4_all": ("sim", "all", 4, 64, True, False),
    "v4_all": ("sim", "all", 4, 64, False, True),
    "kv4_all_sim": ("sim", "all", 4, 64, True, True),
}


def fake_quant(x, bits, group):
    import mlx.core as mx
    w, s, b = mx.quantize(x, group_size=group, bits=bits)
    return mx.dequantize(w, s, b, group_size=group, bits=bits).astype(x.dtype)


def sim_cache(base_cls, qk, qv, bits, group, **kw):
    class Sim(base_cls):
        def update_and_fetch(self, keys, values):
            if qk:
                keys = fake_quant(keys, bits, group)
            if qv:
                values = fake_quant(values, bits, group)
            return super().update_and_fetch(keys, values)
    return Sim(**kw)


def build_cache(model, mode):
    """Returns (cache list, list of 'index:type' quantized, window of sliding layers or None)."""
    from mlx_lm.models.cache import make_prompt_cache, QuantizedKVCache, KVCache, RotatingKVCache
    base = make_prompt_cache(model)
    window = next((c.max_size for c in base if isinstance(c, RotatingKVCache)), None)
    if mode is None:
        return base, [], window
    kind, scope, bits, group, qk, qv = MODES[mode]
    out, quantized = [], []
    for i, c in enumerate(base):
        is_sliding = isinstance(c, RotatingKVCache)
        is_global = type(c) is KVCache
        if not (is_sliding or is_global) or (scope == "global" and not is_global) or (scope == "sliding" and not is_sliding):
            out.append(c)
            continue
        if kind == "native":
            out.append(QuantizedKVCache(group_size=group, bits=bits))
        elif is_sliding:
            out.append(sim_cache(RotatingKVCache, qk, qv, bits, group, max_size=c.max_size, keep=c.keep))
        else:
            out.append(sim_cache(KVCache, qk, qv, bits, group))
        quantized.append(f"{i}:{'sliding' if is_sliding else 'global'}")
    return out, quantized, window


def passage_logprobs(model, ids, p0, p1, mode):
    import mlx.core as mx
    cache, q, window = build_cache(model, mode)
    logits = model(mx.array(ids)[None], cache=cache)[0, p0 - 1:p1 - 1].astype(mx.float32)
    lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    mx.eval(lp)
    return np.array(lp), q, window


def summarize(rows):
    summ = {}
    for m in MODES:
        rm = [r for r in rows if r["mode"] == m]
        if not rm:
            continue
        per_var = {v: {k: round(float(np.mean([r[k] for r in rm if r["variant"] == v])), 5)
                       for k in ("kl_top", "kl_full", "top1")} for v in VARIANTS if any(r["variant"] == v for r in rm)}
        per_var["all"] = {k: round(float(np.mean([r[k] for r in rm])), 5) for k in ("kl_top", "kl_full", "top1")}
        summ[m] = per_var
    return summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--family", required=True, choices=list(D.CHAT))
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-passages", type=int, default=5)
    ap.add_argument("--modes", default=",".join(MODES))
    a = ap.parse_args()
    modes = a.modes.split(",")
    import mlx.core as mx
    import mlx_lm
    from mlx_lm import load
    model, tok = load(os.path.expanduser(a.model))
    raw = os.path.join(ROOT, "data", "raw")
    bele = D.load_belebele(raw)
    keys = json.load(open(os.path.join(ROOT, "data", "evalsets", "killtest_v1_selection.json")))["belebele_keys"][:a.n_passages]
    items = [it for it in D.build_items(bele, {}, {"belebele_keys": keys, "flores_idx": []}, a.family)
             if it["variant"] in VARIANTS]
    enc = lambda s: tok.encode(s, add_special_tokens=False) if s else []
    items_path = os.path.splitext(a.out)[0] + "_items.jsonl"
    rows = [json.loads(l) for l in open(items_path)] if os.path.exists(items_path) else []
    done = {(r["variant"], r["key"], r["mode"]) for r in rows}
    qinfo, window, max_len, first_ids = {}, None, 0, None
    t0 = time.time()
    with open(items_path, "a") as fo:
        for it in items:
            todo = [m for m in modes if (it["variant"], it["key"], m) not in done]
            pre, txt, suf = enc(it["prefix"]), enc(it["text"]), enc(it["suffix"])
            ids = pre + txt + suf
            p0, p1 = len(pre), len(pre) + len(txt)
            max_len = max(max_len, len(ids))
            first_ids = first_ids or ids[:3]
            if not todo:
                continue
            R, _, window = passage_logprobs(model, ids, p0, p1, None)
            assert window is None or len(ids) <= window, f"prompt {len(ids)} > sliding window {window}"
            tk = np.argpartition(R, -TOPK, axis=1)[:, -TOPK:]
            ar = np.arange(R.shape[0])[:, None]
            for m in todo:
                Q, ql, _ = passage_logprobs(model, ids, p0, p1, m)
                qinfo[m] = ql
                P = np.exp(R[ar, tk]); Qk = np.exp(Q[ar, tk])
                Pt = np.clip(1 - P.sum(1), 1e-12, None); Qt = np.clip(1 - Qk.sum(1), 1e-12, None)
                kl_top = (P * (R[ar, tk] - Q[ar, tk])).sum(1) + Pt * (np.log(Pt) - np.log(Qt))
                kl_full = (np.exp(R) * (R - Q)).sum(1)
                row = {"variant": it["variant"], "key": it["key"], "mode": m, "n_tok": int(p1 - p0), "n_ids": len(ids),
                       "kl_top": float(np.clip(kl_top, 0, None).mean()), "kl_full": float(np.clip(kl_full, 0, None).mean()),
                       "top1": float((R.argmax(1) == Q.argmax(1)).mean()), "n_quantized_layers": len(ql)}
                fo.write(json.dumps(row) + "\n"); fo.flush()
                rows.append(row)
            print(f"{it['variant']} {len(ids)} tok, {time.time() - t0:.0f}s", flush=True)
    # only the model folder name: a local path would put the user's home directory into the released results
    out = {"model": os.path.basename(os.path.normpath(a.model)), "family": a.family, "mlx_lm": mlx_lm.__version__, "mlx": mx.__version__,
           "n_passages": a.n_passages, "n_items": len(items), "sliding_window": window, "max_prompt_tokens": max_len,
           "first_ids": first_ids, "bos_token_id": getattr(tok, "bos_token_id", None),
           "quantized_layers": qinfo, "modes": {m: MODES[m] for m in modes}, "summary": summarize(rows)}
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out["summary"], indent=1))


if __name__ == "__main__":
    main()
