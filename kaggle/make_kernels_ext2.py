"""Kaggle kernels for the second extension (28 Nov; runs 6-8 in EXTENSION-25NOV.md).

Writes only the new kernel folders, so the existing ones (kaggle/make_kernels.py) stay byte-identical.
  python3 -I kaggle/make_kernels_ext2.py
acct 1 (KAGGLE_USER_1), folders kaggle/<slug>:
  sol-dakshina-prep2 (CPU)            run 6: six more Dakshina languages, same selection rule as sol-dakshina-prep
  sol-dak2 (GPU T4 x2)                run 6: all 7 models on those sentences, week-2 configs; one model at a time per GPU
  sol-fullkl-<model> (GPU T4 x2)      run 7: full-vocabulary KL next to the paper's top-32 + rest KL, same logits
acct 2 (KAGGLE_USER_2), folders kaggle/acct2/<slug>:
  sol-imatx-<model> (CPU)             run 8: script-matched importance matrix (Dakshina dev + FLORES-200 dev) and quants
  sol-imatx-score-<model> (GPU T4 x2) run 8: Q8_0 + the two script-matched quants on 488 passages + Dakshina
Push with: KAGGLE_API_TOKEN=... uv run --with kaggle --with six kaggle kernels push -p <folder> [--accelerator NvidiaTeslaT4]
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import make_kernels as K  # noqa: E402  (templates, MODELS, cfg_list; importing writes nothing)

A1, A2 = "KAGGLE_USER_1", "KAGGLE_USER_2"
# accounts 5 and 6 rebuild their own inputs with CPU kernels (their outputs are private)
A5, A6 = "KAGGLE_USER_5", "KAGGLE_USER_6"


def wheel(user):
    return f"{user}/sol-llama-cpp-python-cu13-sm75"


def write(user, sub, slug, code, gpu, kernel_sources=(), dataset_sources=()):
    d = os.path.join(HERE, sub, slug) if sub else os.path.join(HERE, slug)
    os.makedirs(d, exist_ok=True)
    meta = {
        "id": f"{user}/{slug}", "title": slug.replace("-", " "), "code_file": f"{slug}.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": gpu, "enable_tpu": False,
        "enable_internet": True, "dataset_sources": list(dataset_sources), "competition_sources": [],
        "kernel_sources": list(kernel_sources), "model_sources": [],
    }
    with open(os.path.join(d, "kernel-metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)
    with open(os.path.join(d, f"{slug}.py"), "w", encoding="utf-8") as f:
        f.write(code)
    print("wrote", d)


# ---------------------------------------------------------------- run 6: Dakshina prep for six more languages
NEW_LANGS = ["gu", "kn", "ml", "mr", "ta", "te"]
DAKSHINA2 = (K.DAKSHINA_TEMPLATE
             .replace('"""sol-dakshina-prep: pull', '"""sol-dakshina-prep2 (run 6, six more languages): pull')
             .replace('LANGS = ["ur", "sd", "pa", "hi", "bn", "si"]', f"LANGS = {NEW_LANGS!r}")
             .replace("dakshina_sel.json", "dakshina_sel_ext.json")
             .replace("dakshina_stats.json", "dakshina_stats_ext.json"))
assert f"LANGS = {NEW_LANGS!r}" in DAKSHINA2 and "dakshina_sel_ext.json" in DAKSHINA2

# ---------------------------------------------------------------- worker for runs 6 and 8
WORKER_MAIN2 = r'''

# ---------------- worker entry point (second extension; runs 6 and 8) ----------------
def _one_job(job, mode, log):
    sel_all = json.load(open("/tmp/sol/selection.json"))
    raw = "/tmp/sol/data"
    bele = load_belebele(raw)
    flores = load_flores200(raw)
    si, sn = job.get("shard", [0, 1])
    suffix = f"__s{si}" if sn > 1 else ""
    from huggingface_hub import hf_hub_download
    fetched = []
    def resolve(c):
        src = c["src"]
        if src.startswith("hf:"):
            repo, fn = src[3:].split("::")
            p = hf_hub_download(repo, fn, local_dir="/tmp/sol/models")
            fetched.append(p)
            return p
        hits = glob.glob(src, recursive=True)
        return hits[0] if hits else None
    for run in job["runs"]:
        sel = {"belebele_keys": sel_all[run["belebele"]] if run.get("belebele") else [],
               "flores_idx": sel_all["flores_idx"] if run.get("flores") else []}
        items = build_items(bele, flores, sel, job["family"])
        if run.get("dakshina"):
            fn = run.get("dakshina_file", "dakshina_sel.json")
            hits = sorted(glob.glob(f"/kaggle/input/**/{fn}", recursive=True))
            if not hits:
                raise SystemExit(f"missing {fn}")
            dak = json.load(open(hits[0], encoding="utf-8"))
            log("dakshina file", hits[0], {k: len(v) for k, v in dak.items()})
            ditems = build_dakshina_items(dak, job["family"])
            items += ditems[:24] if mode == "smoke" else ditems
        if mode == "smoke":
            items = items[:24]
        items = [it for k, it in enumerate(items) if k % sn == si]
        configs = []
        for c in run["configs"]:
            path = resolve(c)
            if path is None:
                raise SystemExit(f"MISSING {c['src']}")
            configs.append({"name": c["name"], "path": path, "kv": c["kv"]})
            log("config", c["name"], path, c["kv"])
        log(f"{job['model']} run={run['tag']} shard={si}/{sn}: {len(items)} items, {len(configs)} configs")
        run_configs(job["model"], job["family"], configs, items, f"/kaggle/working/results/{run['tag']}",
                    job["n_ctx"], log=log, suffix=suffix)
    if job.get("cleanup"):  # sequential jobs on one GPU: free the disk for the next model
        for p in sorted(set(fetched)):
            if os.path.exists(p):
                os.remove(p)
                log("removed", p)


if __name__ == "__main__":
    import sys
    job = json.load(open(sys.argv[1])); mode = sys.argv[2]
    def log(*a):
        print(time.strftime("%H:%M:%S"), *a, flush=True)
    for j in job.get("seq", [job]):
        log("job", j["model"])
        _one_job(j, mode, log)
        log("job done", j["model"])
    log("worker done")
'''
WS2 = K.read_src("data.py") + "\n\n" + K.read_src("score.py") + "\nimport glob, json, time\n" + WORKER_MAIN2

DAK2_GPU = {0: ["nemo-12b", "llama31-8b", "qwen35-9b"], 1: ["gemma4-12b", "gemma3-12b", "qwen3-8b", "gemma3-4b"]}


def dak2_job(mk):
    fam, _, _, _, _, n_ctx = K.MODELS[mk]
    return {"model": mk, "family": fam, "n_ctx": n_ctx, "shard": [0, 1], "cleanup": True,
            "runs": [{"tag": "dak2", "belebele": None, "flores": False, "dakshina": True,
                      "dakshina_file": "dakshina_sel_ext.json", "configs": K.cfg_list(mk, K.W2_MAIN)}]}


def quant_sources(user, models):
    out = []
    for mk in models:
        out += [f"{user}/sol-quant2-nemo-12b-q8", f"{user}/sol-quant2-nemo-12b-kq"] if mk == "nemo-12b" else [f"{user}/sol-quant-{mk}"]
    return out


# ---------------------------------------------------------------- run 7: full-vocabulary KL
FULLKL_MAIN = r'''

# ---------------- full-vocabulary KL worker (run 7) ----------------
# The Q8_0 reference sits on GPU 0 and the quantized models on GPU 1 (split_mode none), in one process, so the full
# KL and the paper's top-32 + rest KL (same code as score.py) come from the same logits for every item.
def open_on(path, gpu, n_ctx):
    from llama_cpp import Llama
    kw = dict(model_path=path, n_gpu_layers=-1, split_mode=0, main_gpu=gpu, n_ctx=n_ctx, n_batch=n_ctx, n_ubatch=512,
              logits_all=True, verbose=False, seed=0, n_threads=2, n_threads_batch=2,
              type_k=GGML_TYPE["f16"], type_v=GGML_TYPE["f16"])
    try:
        return Llama(flash_attn=True, **kw)
    except TypeError:
        return Llama(flash_attn_type=1, **kw)


def text_rows(llm, toks, p0, p1):
    llm.reset()
    llm.eval(toks)
    return np.ascontiguousarray(llm.scores[p0 - 1:p1 - 1], dtype=np.float32)


def kl_top32(R, Q, lse_r, lse_q):
    """Exactly the paper's metric (score.py): reference top-32 tokens + one rest bucket."""
    m = R.shape[0]; ar = np.arange(m)
    tk = np.argpartition(R, -TOPK, axis=1)[:, -TOPK:].astype(np.int32)
    tlp = (R[ar[:, None], tk] - lse_r[:, None]).astype(np.float32)
    qlp = Q[ar[:, None], tk] - lse_q[:, None]
    P = np.exp(tlp.astype(np.float64)); Qp = np.exp(qlp.astype(np.float64))
    Pt = np.clip(1.0 - P.sum(1), 1e-12, None); Qt = np.clip(1.0 - Qp.sum(1), 1e-12, None)
    kl = (P * (tlp - qlp)).sum(1) + Pt * (np.log(Pt) - np.log(Qt))
    return np.clip(kl, 0.0, None), Pt


def kl_full(R, Q, block=256):
    out = []
    for b in range(0, R.shape[0], block):
        r = _torch.from_numpy(R[b:b + block]).double(); q = _torch.from_numpy(Q[b:b + block]).double()
        lr = r - _torch.logsumexp(r, dim=1, keepdim=True); lq = q - _torch.logsumexp(q, dim=1, keepdim=True)
        out.append((_torch.exp(lr) * (lr - lq)).sum(1).numpy())
    return np.clip(np.concatenate(out), 0.0, None) if out else np.zeros(0)


if __name__ == "__main__":
    import sys
    job = json.load(open(sys.argv[1])); mode = sys.argv[2]
    def log(*a):
        print(time.strftime("%H:%M:%S"), *a, flush=True)
    if _torch is not None:
        _torch.set_num_threads(4)  # one process uses all 4 CPU cores for the full-vocabulary sums
    from huggingface_hub import hf_hub_download
    def resolve(src):
        if src.startswith("hf:"):
            repo, fn = src[3:].split("::")
            return hf_hub_download(repo, fn, local_dir="/tmp/sol/models")
        hits = glob.glob(src, recursive=True)
        if not hits:
            raise SystemExit(f"MISSING {src}")
        return hits[0]
    sel_all = json.load(open("/tmp/sol/selection.json"))
    bele = load_belebele("/tmp/sol/data"); flores = load_flores200("/tmp/sol/data")
    items = build_items(bele, flores, {"belebele_keys": sel_all["kill_keys"], "flores_idx": []}, job["family"])
    if mode == "smoke":
        items = items[:30]
    mk, n_ctx = job["model"], job["n_ctx"]
    ref = open_on(resolve(job["ref"]), 0, n_ctx)
    log(f"{mk}: reference loaded on GPU 0; {len(items)} items")
    quants = [(c["name"], resolve(c["src"])) for c in job["quants"]]
    total = sum(os.path.getsize(p) for _, p in quants)
    groups = [quants] if total < job.get("gpu1_budget", 11e9) else [[q] for q in quants]  # all quants on GPU 1 at once if they fit
    out = f"/kaggle/working/results/fullkl"; os.makedirs(out, exist_ok=True)
    EXPECT = job.get("expect", {})
    for grp in groups:
        llms = [(n, open_on(p, 1, n_ctx)) for n, p in grp]
        log("on GPU 1:", [n for n, _ in grp])
        files = {n: open(f"{out}/{mk}__{n}.jsonl", "w", encoding="utf-8") for n, _ in grp}
        t0 = time.time(); ntok = 0; checked = {n: [] for n, _ in grp}
        for i, it in enumerate(items):
            uid = f"{it['src']}|{it['variant']}|{it['key']}"
            pre = ref.tokenize(it["prefix"].encode("utf-8"), add_bos=False, special=True)
            txt = ref.tokenize(it["text"].encode("utf-8"), add_bos=False, special=False)
            suf = ref.tokenize(it["suffix"].encode("utf-8"), add_bos=False, special=True) if it["suffix"] else []
            toks = pre + txt + suf
            p0, p1 = len(pre), len(pre) + len(txt)
            R = text_rows(ref, toks, p0, p1)
            am_r, lse_r = _row_stats(R)
            ar = np.arange(R.shape[0]); ids = np.asarray(txt, dtype=np.int64)
            nll_ref = float(-(R[ar, ids] - lse_r).sum())
            for n, llm in llms:
                Q = text_rows(llm, toks, p0, p1)
                am_q, lse_q = _row_stats(Q)
                k32, tail = kl_top32(R, Q, lse_r, lse_q)
                kf = kl_full(R, Q)
                rec = {"uid": uid, "src": it["src"], "variant": it["variant"], "key": it["key"], "n_tok_text": len(txt),
                       "nll_ref": nll_ref, "nll": float(-(Q[ar, ids] - lse_q).sum()),
                       "kl_top32_sum": float(k32.sum()), "kl_full_sum": float(kf.sum()),
                       "ref_tail_mass_sum": float(tail.sum()), "top1_agree": float((am_r == am_q).mean()) if len(ar) else 1.0}
                files[n].write(json.dumps(rec) + "\n")
                if i < 30:
                    # merging tokens cannot raise KL: a full KL below the top-32 KL means a bug, so stop early
                    if rec["kl_full_sum"] < rec["kl_top32_sum"] * (1 - 1e-3) - 1e-6:
                        raise SystemExit(f"full KL < top-32 KL on {uid} {n}: {rec}")
                    e = EXPECT.get(n, {}).get(uid)
                    if e:
                        checked[n].append(abs(rec["kl_top32_sum"] - e) / e)
                if i == 29:
                    for nn, v in checked.items():
                        v = sorted(v)
                        log(f"check vs week-2 top-32 KL ({nn}): {len(v)} items, median rel diff "
                            f"{v[len(v)//2] if v else None}, max {v[-1] if v else None}")
                        if v and v[len(v) // 2] > 1e-3:
                            raise SystemExit(f"top-32 KL does not reproduce the week-2 values for {nn}")
                del Q
            ntok += len(toks)
            del R
            if (i + 1) % 250 == 0:
                el = time.time() - t0
                log(f"[{mk} {[n for n, _ in grp]}] {i+1}/{len(items)} items, {ntok/el:.0f} tok/s, {el/60:.1f} min")
        for f in files.values():
            f.close()
        meta = {"model": mk, "quants": [n for n, _ in grp], "items": len(items), "seconds": time.time() - t0, "tokens": ntok}
        json.dump(meta, open(f"{out}/{mk}__{'+'.join(n for n, _ in grp)}_meta.json", "w"), indent=1)
        log("group done", meta)
        del llms
        gc.collect()
    log("worker done")
'''
WS_FULLKL = K.read_src("data.py") + "\n\n" + K.read_src("score.py") + "\nimport glob, json, time\n" + FULLKL_MAIN
FULLKL_MODELS = ["llama31-8b", "gemma3-12b"]


def fullkl_expect(mk):
    """Week-2 top-32 KL (Q4_K_M, Q3_K_M) for the first 30 kill-test items, so the kernel can check that it reproduces them."""
    import gzip, csv
    kill = json.load(open(os.path.join(ROOT, "data", "evalsets", "killtest_v1_selection.json")))["belebele_keys"]
    want = {f"belebele|eng_Latn|{k}" for k in kill[:30]}
    exp = {"Q4_K_M": {}, "Q3_K_M": {}}
    with gzip.open(os.path.join(ROOT, "results", "replication_items.csv.gz"), "rt", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["model"] == mk and r["config"] in exp and r["src"] == "belebele" and r["variant"] == "eng_Latn":
                u = f"belebele|eng_Latn|{r['key']}"
                if u in want:
                    exp[r["config"]][u] = float(r["kl_sum"])
    assert all(len(v) == 30 for v in exp.values()), {k: len(v) for k, v in exp.items()}
    return exp


def fullkl_job(mk):
    fam, _, _, _, _, n_ctx = K.MODELS[mk]
    cf = {c["name"]: c for c in K.cfg_list(mk, ["Q8_0", "Q4_K_M", "Q3_K_M"])}
    return {"model": mk, "family": fam, "n_ctx": n_ctx, "ref": cf["Q8_0"]["src"],
            "quants": [{"name": n, "src": cf[n]["src"]} for n in ["Q4_K_M", "Q3_K_M"]],
            "runs": [{"configs": [cf["Q8_0"]]}],  # lets the driver pre-download the Q8_0 once
            "expect": fullkl_expect(mk)}


# ---------------------------------------------------------------- run 8: script-matched importance matrix
IMATX_TEMPLATE = r'''"""sol-imatx (run 8, EXTENSION-25NOV.md): script-matched importance-matrix K-quants (CPU only, no GPU quota).
Calibration: equal numbers of sentences from the Dakshina v1.0 dev split (native and romanized, the same sentence
indices in both scripts; ur, hi, bn, si, sd, pa) and the FLORES-200 dev split (native script; npi_Deva, arb_Arab), with the
selection rule of the evaluation sentences (8-40 romanized words for Dakshina), shuffled with seed 0. Sentences that occur
verbatim in an evaluation text (FLORES-200 devtest lines, which make up the Belebele passages; the selected Dakshina test
sentences) are dropped. Then the same procedure as sol-imat (English): imatrix from the model's own Q8_0,
{chunks} chunks x 512 tokens, and the BF16 source quantized to Q4_K_M and Q3_K_M.
"""
import glob, json, os, random, subprocess, tarfile, time, urllib.request
MODEL = {model!r}
SRC_REPO, SRC_FILE = {repo!r}, {file!r}
Q8_REPO, Q8_FILE = {q8repo!r}, {q8file!r}
COMMIT = {commit!r}
CHUNKS = {chunks!r}
PER_BUCKET = {per_bucket!r}
DAK_LANGS = ["ur", "hi", "bn", "si", "sd", "pa"]
FLORES_NATIVE = ["npi_Deva", "arb_Arab"]
EVAL_FLORES = {eval_flores!r}
DAK_URL = "https://storage.googleapis.com/gresearch/dakshina/dakshina_dataset_v1.0.tar"
FLORES_URL = "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz"
W = "/kaggle/working"
def sh(cmd):
    print("$", cmd, flush=True)
    r = subprocess.run(cmd, shell=True)
    if r.returncode != 0:
        raise SystemExit(f"failed: {{cmd}}")
t0 = time.time()
sh("nproc; free -g; df -h /tmp /kaggle/working")
sh("git clone --filter=blob:none https://github.com/ggml-org/llama.cpp /tmp/llama.cpp && git -C /tmp/llama.cpp checkout -q " + COMMIT)
sh("cmake -S /tmp/llama.cpp -B /tmp/build -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DGGML_NATIVE=ON")
sh("cmake --build /tmp/build --target llama-quantize llama-imatrix -j 4")

# 1) calibration text
dev = {{}}
with urllib.request.urlopen(DAK_URL) as resp:
    with tarfile.open(fileobj=resp, mode="r|") as t:
        for m in t:
            for lang in DAK_LANGS:
                for kind in ("native", "roman"):
                    if m.isfile() and m.name.endswith(f"/{{lang}}/romanized/{{lang}}.romanized.rejoined.dev.{{kind}}.txt"):
                        dev[(lang, kind)] = t.extractfile(m).read().decode("utf-8").splitlines()
assert len(dev) == 2 * len(DAK_LANGS), sorted(dev)
os.makedirs("/tmp/flores", exist_ok=True)
urllib.request.urlretrieve(FLORES_URL, "/tmp/flores/f.tgz")
with tarfile.open("/tmp/flores/f.tgz") as t:
    t.extractall("/tmp/flores")
def flores(v, split):
    p = f"/tmp/flores/flores200_dataset/{{split}}/{{v}}.{{split}}"
    return [l.rstrip("\n") for l in open(p, encoding="utf-8")] if os.path.exists(p) else None
excl = set()
for v in EVAL_FLORES:
    lines = flores(v, "devtest")
    if lines:
        excl.update(l.strip() for l in lines)
hits = glob.glob("/kaggle/input/**/dakshina_sel.json", recursive=True)
assert hits, "dakshina_sel.json (evaluation sentences) not attached"
for rows in json.load(open(hits[0], encoding="utf-8")).values():
    for r in rows:
        excl.update([r["native"].strip(), r["roman"].strip()])
print("excluded evaluation texts:", len(excl), flush=True)
buckets, stats = {{}}, {{}}
for lang in DAK_LANGS:
    nat, rom = dev[(lang, "native")], dev[(lang, "roman")]
    assert len(nat) == len(rom), (lang, len(nat), len(rom))
    ok = [i for i in range(len(nat)) if 8 <= len(rom[i].split()) <= 40 and nat[i].strip() and rom[i].strip()]
    idx = [i for i in ok if nat[i].strip() not in excl and rom[i].strip() not in excl]
    pick = sorted(random.Random(0).sample(idx, PER_BUCKET))
    buckets[(lang, "native")] = [nat[i].strip() for i in pick]
    buckets[(lang, "roman")] = [rom[i].strip() for i in pick]
    stats[lang] = {{"dev_lines": len(nat), "eligible": len(ok), "dropped_verbatim": len(ok) - len(idx), "picked": len(pick)}}
for v in FLORES_NATIVE:
    lines = flores(v, "dev")
    ok = [l.strip() for l in lines if l.strip()]
    idx = [l for l in ok if l not in excl]
    buckets[(v, "native")] = random.Random(0).sample(idx, PER_BUCKET)
    stats[v] = {{"dev_lines": len(lines), "dropped_verbatim": len(ok) - len(idx), "picked": PER_BUCKET}}
sents = [s for k in sorted(buckets) for s in buckets[k]]
random.Random(0).shuffle(sents)
text = "\n".join(sents) + "\n"
open("/tmp/calib.txt", "w", encoding="utf-8").write(text)
open(f"{{W}}/calib_{{MODEL}}.txt", "w", encoding="utf-8").write(text)
stats["_total"] = {{"sentences": len(sents), "chars": len(text), "buckets": len(buckets)}}
json.dump(stats, open(f"{{W}}/calib_stats_{{MODEL}}.json", "w"), indent=1)
print(json.dumps(stats), f"{{time.time()-t0:.0f}}s", flush=True)

# 2) imatrix from the model's own Q8_0, then quantize BF16 (as sol-imat)
from huggingface_hub import hf_hub_download
q8 = hf_hub_download(Q8_REPO, Q8_FILE, local_dir="/tmp/q8")
imat = f"{{W}}/{{MODEL}}-imatrix-scripts.dat"
sh(f"/tmp/build/bin/llama-imatrix -m {{q8}} -f /tmp/calib.txt -o {{imat}} -c 512 --chunks {{CHUNKS}} -t 4 -ngl 0 2>&1 | tail -25")
print("imatrix done", f"{{time.time()-t0:.0f}}s", flush=True)
os.remove(q8)
src = hf_hub_download(SRC_REPO, SRC_FILE, local_dir="/tmp/src")
for t in ["Q4_K_M", "Q3_K_M"]:
    out = f"{{W}}/{{MODEL}}-{{t}}-imatx.gguf"
    sh(f"/tmp/build/bin/llama-quantize --imatrix {{imat}} {{src}} {{out}} {{t}} 4 2>&1 | tail -5")
    print(t, os.path.getsize(out) / 1e9, "GB", f"{{time.time()-t0:.0f}}s", flush=True)
with open(f"{{W}}/QUANT_INFO.txt", "w") as f:
    f.write(f"model={{MODEL}} source={{SRC_REPO}}/{{SRC_FILE}} llama.cpp={{COMMIT}} types=Q4_K_M,Q3_K_M "
            f"imatrix=script-matched (Dakshina dev ur/hi/bn/si/sd/pa native+roman, FLORES-200 dev npi_Deva/arb_Arab; "
            f"{{PER_BUCKET}} sentences per bucket, seed 0), {{CHUNKS}} x 512 tokens, computed from {{Q8_REPO}}/{{Q8_FILE}}\n")
os.remove(src)
sh("ls -la /kaggle/working")
'''
IMATX_MODELS = ["llama31-8b", "gemma3-12b"]


def imatx_jobs(mk):
    fam, _, _, q8r, q8f, n_ctx = K.MODELS[mk]
    cfgs = [{"name": "Q8_0", "src": f"hf:{q8r}::{q8f}", "kv": "f16"},
            {"name": "Q4_K_M-imatx", "src": f"/kaggle/input/**/{mk}-Q4_K_M-imatx.gguf", "kv": "f16"},
            {"name": "Q3_K_M-imatx", "src": f"/kaggle/input/**/{mk}-Q3_K_M-imatx.gguf", "kv": "f16"}]
    runs = [{"tag": "w2imatx", "belebele": "belebele_keys", "flores": False, "dakshina": True, "configs": cfgs}]
    return {g: {"model": mk, "family": fam, "n_ctx": n_ctx, "shard": [g, 2], "runs": runs} for g in range(2)}


if __name__ == "__main__":
    sys.path.insert(0, os.path.join(ROOT, "src"))
    from sol import data as D
    sel2 = json.load(open(os.path.join(ROOT, "data", "evalsets", "week2_selection.json")))
    sel2["kill_keys"] = json.load(open(os.path.join(ROOT, "data", "evalsets", "killtest_v1_selection.json")))["belebele_keys"]

    # run 6 (acct 1)
    write(A1, "", "sol-dakshina-prep2", DAKSHINA2, gpu=False)
    jobs = {g: {"model": "+".join(ms), "seq": [dak2_job(m) for m in ms]} for g, ms in DAK2_GPU.items()}
    models6 = [m for ms in DAK2_GPU.values() for m in ms]
    assert sorted(models6) == sorted(K.MODELS), models6
    write(A1, "", "sol-dak2", K.KILL_TEMPLATE.format(mode="full", jobs=jobs, selection=sel2, worker_src=WS2), gpu=True,
          kernel_sources=[f"{A1}/sol-dakshina-prep2"] + quant_sources(A1, models6), dataset_sources=[wheel(A1)])
    # run 7 (acct 1): one worker that sees both GPUs
    for mk in FULLKL_MODELS:
        write(A1, "", f"sol-fullkl-{mk}",
              K.KILL_TEMPLATE.format(mode="full", jobs={"0,1": fullkl_job(mk)}, selection=sel2, worker_src=WS_FULLKL),
              gpu=True, kernel_sources=quant_sources(A1, [mk]), dataset_sources=[wheel(A1)])
    # run 7 first copy (acct 6): plain quants rebuilt on CPU, then the same GPU kernel
    for mk in FULLKL_MODELS:
        fam, r, f, _, _, _ = K.MODELS[mk]
        write(A6, "acct6", f"sol-quant-{mk}",
              K.QUANT_TEMPLATE.format(model=mk, repo=r, file=f, types=["Q4_K_M", "Q3_K_M"], commit=K.QUANT_COMMIT[mk]), gpu=False)
        write(A6, "acct6", f"sol-fullkl-{mk}",
              K.KILL_TEMPLATE.format(mode="full", jobs={"0,1": fullkl_job(mk)}, selection=sel2, worker_src=WS_FULLKL),
              gpu=True, kernel_sources=[f"{A6}/sol-quant-{mk}"], dataset_sources=[wheel(A6)])
    # run 8 (acct 2, and the first copy on acct 5, whose wheel dataset also holds dakshina_sel.json)
    eval_flores = sorted(set(D.BELEBELE_VARIANTS) | set(D.FLORES_VARIANTS))
    for mk in IMATX_MODELS:
        fam, r, f, q8r, q8f, _ = K.MODELS[mk]
        write(A2, "acct2", f"sol-imatx-{mk}",
              IMATX_TEMPLATE.format(model=mk, repo=r, file=f, q8repo=q8r, q8file=q8f, commit=K.QUANT_COMMIT[mk],
                                    chunks=K.IMAT_CHUNKS, per_bucket=200, eval_flores=eval_flores),
              gpu=False, kernel_sources=[f"{A2}/sol-dakshina-prep"])
        write(A2, "acct2", f"sol-imatx-score-{mk}",
              K.KILL_TEMPLATE.format(mode="full", jobs=imatx_jobs(mk), selection=sel2, worker_src=WS2), gpu=True,
              kernel_sources=[f"{A2}/sol-imatx-{mk}", f"{A2}/sol-dakshina-prep"], dataset_sources=[wheel(A2)])
        write(A5, "acct5", f"sol-imatx-{mk}",
              IMATX_TEMPLATE.format(model=mk, repo=r, file=f, q8repo=q8r, q8file=q8f, commit=K.QUANT_COMMIT[mk],
                                    chunks=K.IMAT_CHUNKS, per_bucket=200, eval_flores=eval_flores),
              gpu=False, dataset_sources=[wheel(A5)])
        write(A5, "acct5", f"sol-imatx-score-{mk}",
              K.KILL_TEMPLATE.format(mode="full", jobs=imatx_jobs(mk), selection=sel2, worker_src=WS2), gpu=True,
              kernel_sources=[f"{A5}/sol-imatx-{mk}"], dataset_sources=[wheel(A5)])
