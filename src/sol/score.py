"""Score items with llama.cpp (llama-cpp-python) and collect per-item metrics.

For every item we run one forward pass over prefix + text + suffix and read:
  * NLL of every text token (nats), so text bits are comparable across scripts
    because the content is identical (parallel data);
  * for the reference config: top-K log-probs per text position, kept so that
    quantized configs can be compared by a coarse-grained KL (a lower bound on
    the full-vocabulary KL: top-K tokens + one 'rest' bucket);
  * for Belebele items: log-probs of the answer letters at the last position.
Only numpy + llama_cpp are needed (runs inside Kaggle).
"""
import gc
import json
import math
import os
import time

import numpy as np

GGML_TYPE = {"f16": 1, "q8_0": 8, "q4_0": 2}
TOPK = 32


def kv_types(kv):
    """'f16' | 'q8_0' | 'q4_0' (K and V) | 'k_q4_0' (K only) | 'v_q4_0' (V only)."""
    if kv.startswith("k_"):
        return GGML_TYPE[kv[2:]], GGML_TYPE["f16"]
    if kv.startswith("v_"):
        return GGML_TYPE["f16"], GGML_TYPE[kv[2:]]
    return GGML_TYPE[kv], GGML_TYPE[kv]


def open_model(path, kv="f16", n_ctx=3072, n_ubatch=512, threads=2, n_gpu_layers=-1):
    from llama_cpp import Llama
    tk, tv = kv_types(kv)
    kw = dict(model_path=path, n_gpu_layers=n_gpu_layers, n_ctx=n_ctx, n_batch=n_ctx, n_ubatch=n_ubatch,
              logits_all=True, verbose=False, seed=0, n_threads=threads, n_threads_batch=threads,
              type_k=tk, type_v=tv)
    # Flash attention is on for every config (needed for a quantized V cache),
    # so configs differ only in weights / KV dtype.
    try:
        return Llama(flash_attn=True, **kw)
    except TypeError:
        return Llama(flash_attn_type=1, **kw)


def letter_ids(llm):
    ids = []
    for L in "ABCD":
        alts = []
        for s in (L, " " + L):
            t = llm.tokenize(s.encode("utf-8"), add_bos=False, special=False)
            if len(t) == 1:
                alts.append(t[0])
        assert alts, f"no single-token form for {L}"
        ids.append(sorted(set(alts)))
    return ids


try:  # torch CPU kernels are multi-threaded and much faster than numpy on (tokens x 262k) logits
    import torch as _torch
    _torch.set_num_threads(int(os.environ.get("SOL_TORCH_THREADS", "2")))
except Exception:  # pragma: no cover
    _torch = None


def _row_stats(rows):
    """argmax and log-sum-exp per row (float32)."""
    if _torch is not None:
        t = _torch.from_numpy(rows)
        return t.argmax(dim=1).numpy(), _torch.logsumexp(t, dim=1).numpy()
    m = rows.shape[0]
    am = rows.argmax(axis=1)
    mx = rows[np.arange(m), am]
    tmp = rows - mx[:, None]
    np.exp(tmp, out=tmp)
    lse = mx + np.log(tmp.sum(axis=1))
    del tmp
    return am, lse


def score_items(llm, items, lids, ref=None, keep_ref=False, log=print, tag=""):
    """Return (records, per_token, ref_store).

    ref: dict uid -> (topk_ids int32 [m,K], topk_lp float32 [m,K], ref_argmax int32 [m])
    """
    n_ctx = llm.n_ctx()
    recs, per_tok, ref_store = [], {}, {}
    t0 = time.time(); ntok_total = 0
    for n, it in enumerate(items):
        uid = f"{it['src']}|{it['variant']}|{it['key']}"
        pre = llm.tokenize(it["prefix"].encode("utf-8"), add_bos=False, special=True)
        txt = llm.tokenize(it["text"].encode("utf-8"), add_bos=False, special=False)
        suf = llm.tokenize(it["suffix"].encode("utf-8"), add_bos=False, special=True) if it["suffix"] else []
        toks = pre + txt + suf
        rec = {"uid": uid, "src": it["src"], "variant": it["variant"], "key": it["key"],
               "n_chars": len(it["text"]), "n_tok_text": len(txt), "n_tok_total": len(toks),
               "answer": it["answer"]}
        if len(pre) < 1 or len(toks) > n_ctx:
            rec["skipped"] = "too_long" if len(toks) > n_ctx else "no_prefix"
            recs.append(rec)
            continue
        llm.reset()
        llm.eval(toks)
        S = llm.scores
        p0, p1 = len(pre), len(pre) + len(txt)
        rows = np.ascontiguousarray(S[p0 - 1:p1 - 1], dtype=np.float32)
        m = rows.shape[0]
        ar = np.arange(m)
        ids = np.asarray(txt, dtype=np.int64)
        am, lse = _row_stats(rows)
        lp = rows[ar, ids] - lse
        rec["nll"] = float(-lp.sum())
        tok_kl = None
        if keep_ref:
            tk = np.argpartition(rows, -TOPK, axis=1)[:, -TOPK:].astype(np.int32)
            tlp = (rows[ar[:, None], tk] - lse[:, None]).astype(np.float32)
            ref_store[uid] = (tk, tlp, am.astype(np.int32))
        if ref is not None and uid in ref:
            tk, tlp, ram = ref[uid]
            qlp = rows[ar[:, None], tk] - lse[:, None]
            P = np.exp(tlp.astype(np.float64)); Q = np.exp(qlp.astype(np.float64))
            Pt = np.clip(1.0 - P.sum(1), 1e-12, None); Qt = np.clip(1.0 - Q.sum(1), 1e-12, None)
            tok_kl = (P * (tlp - qlp)).sum(1) + Pt * (np.log(Pt) - np.log(Qt))
            tok_kl = np.clip(tok_kl, 0.0, None)
            rec["kl_sum"] = float(tok_kl.sum())
            rec["kl_mean"] = float(tok_kl.mean()) if m else 0.0
            rec["top1_agree"] = float((am == ram).mean()) if m else 1.0
        if it["src"] == "belebele":
            last = np.asarray(S[len(toks) - 1], dtype=np.float64)
            mxl = last.max(); lsel = mxl + math.log(np.exp(last - mxl).sum())
            llp = []
            for alts in lids:
                v = last[alts]; mv = v.max()
                llp.append(float(mv + math.log(np.exp(v - mv).sum()) - lsel))
            rec["letter_lp"] = llp
            rec["pred"] = int(np.argmax(llp)) + 1
        per_tok[uid] = (lp.astype(np.float16), None if tok_kl is None else tok_kl.astype(np.float16))
        recs.append(rec)
        ntok_total += len(toks)
        del rows
        if (n + 1) % 250 == 0:
            el = time.time() - t0
            log(f"[{tag}] {n+1}/{len(items)} items, {ntok_total/el:.0f} tok/s, {el/60:.1f} min")
    el = time.time() - t0
    log(f"[{tag}] done {len(items)} items, {ntok_total} tokens, {el/60:.1f} min, {ntok_total/max(el,1e-9):.0f} tok/s")
    return recs, per_tok, ref_store, {"seconds": el, "tokens": ntok_total}


def save_results(outdir, name, recs, per_tok, meta):
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, f"{name}.jsonl"), "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    uids = sorted(per_tok)
    np.savez_compressed(os.path.join(outdir, f"{name}_tok.npz"),
                        uids=np.array(uids),
                        lp=np.array([per_tok[u][0] for u in uids], dtype=object),
                        kl=np.array([per_tok[u][1] if per_tok[u][1] is not None else np.zeros(0, np.float16)
                                     for u in uids], dtype=object))
    with open(os.path.join(outdir, f"{name}_meta.json"), "w") as f:
        json.dump(meta, f, indent=1)


def run_configs(model_key, family, configs, items, outdir, n_ctx, log=print, suffix=""):
    """configs: list of dicts {name, path, kv}; the first one is the reference."""
    ref = None
    for i, c in enumerate(configs):
        t = time.time()
        saved_env = {k: os.environ.get(k) for k in c.get("env", {})}
        os.environ.update(c.get("env", {}))  # e.g. LLAMA_ATTN_ROT_DISABLE=1 (read when the KV cache is created)
        llm = open_model(c["path"], kv=c["kv"], n_ctx=n_ctx, n_gpu_layers=c.get("n_gpu_layers", -1),
                         threads=c.get("threads", 2))
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        lids = letter_ids(llm)
        log(f"[{model_key}/{c['name']}] loaded in {time.time()-t:.0f}s; letter ids {lids}")
        recs, per_tok, ref_store, stats = score_items(llm, items, lids, ref=ref, keep_ref=(i == 0),
                                                       log=log, tag=f"{model_key}/{c['name']}")
        if i == 0:
            ref = ref_store
        meta = {"model": model_key, "family": family, "config": c, "n_ctx": n_ctx, **stats}
        save_results(outdir, f"{model_key}__{c['name']}{suffix}", recs, per_tok, meta)
        del llm
        gc.collect()
    return True
