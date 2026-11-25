"""Generate self-contained Kaggle kernel folders from src/sol/*.py.

  python kaggle/make_kernels.py            -> writes kaggle/<slug>/ folders
Push with:
  uv run --with kaggle --with six kaggle kernels push -p kaggle/<slug> [--accelerator NvidiaTeslaT4] [-t SECONDS]
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
USER = os.environ.get("SOL_KAGGLE_USER", "YOUR_KAGGLE_USER")  # 17 Nov: week-2 GPU runs moved to account 1
WHEEL_DATASET = f"{USER}/sol-llama-cpp-python-cu13-sm75"   # private; built wheel (+ dakshina_sel.json on acct 1)
LLAMA_CPP_COMMIT = "c0159f9c1f874da15e94f371d136f5920b4b5335"  # vendored by llama-cpp-python 0.3.19

MODELS = {
    # key: (family, bf16 repo, bf16 file, q8 repo, q8 file, n_ctx)
    "llama31-8b": ("llama3", "unsloth/Llama-3.1-8B-Instruct-GGUF", "Llama-3.1-8B-Instruct-BF16.gguf",
                   "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF", "Meta-Llama-3.1-8B-Instruct-Q8_0.gguf", 3328),
    "gemma3-12b": ("gemma3", "unsloth/gemma-3-12b-it-GGUF", "gemma-3-12b-it-BF16.gguf",
                   "unsloth/gemma-3-12b-it-GGUF", "gemma-3-12b-it-Q8_0.gguf", 1024),
    "qwen3-8b": ("qwen3", "unsloth/Qwen3-8B-GGUF", "Qwen3-8B-BF16.gguf",
                 "Qwen/Qwen3-8B-GGUF", "Qwen3-8B-Q8_0.gguf", 2688),
    "qwen35-9b": ("qwen35", "unsloth/Qwen3.5-9B-GGUF", "Qwen3.5-9B-BF16.gguf",
                  "unsloth/Qwen3.5-9B-GGUF", "Qwen3.5-9B-Q8_0.gguf", 1536),
    "gemma4-12b": ("gemma4", "ggml-org/gemma-4-12B-it-GGUF", "gemma-4-12B-it-BF16.gguf",
                   "ggml-org/gemma-4-12B-it-GGUF", "gemma-4-12B-it-Q8_0.gguf", 1024),
    # 25 Nov extension (acct 1 quota): a new tokenizer family (Mistral Tekken; unsloth ships f16, not BF16)
    # and a smaller model with the Gemma-3 tokenizer.
    # Q8_0 "local" and all K-quants come from our own conversion of the HF safetensors (kernels sol-quant2-nemo-12b-q8
    # and -kq, 26 Nov): unsloth's July-2024 f16 GGUF lacks the head-dim metadata, so quants made from it do not load.
    # n_ctx 4864: native Sinhala needs up to 4,643 Tekken tokens.
    "nemo-12b": ("mistral", "unsloth/Mistral-Nemo-Instruct-2407-GGUF", "Mistral-Nemo-Instruct-2407.f16.gguf",
                 "local", "nemo-12b-Q8_0.gguf", 4864),
    "gemma3-4b": ("gemma3", "unsloth/gemma-3-4b-it-GGUF", "gemma-3-4b-it-BF16.gguf",
                  "unsloth/gemma-3-4b-it-GGUF", "gemma-3-4b-it-Q8_0.gguf", 1024),
}
# llama.cpp commit used by llama-quantize per model. Kill-test models used the 0.3.19 vendor commit;
# 2026 models need a newer llama.cpp (gemma4/qwen35), so they use the commit vendored by
# llama-cpp-python 0.3.37 (the scorer). sol-quant-versioncheck tests whether the two commits
# produce identical K-quants.
LLAMA_CPP_COMMIT_NEW = "a956a852c9c8bc1fb07206364838ddef299178c0"
QUANT_COMMIT = {"llama31-8b": LLAMA_CPP_COMMIT, "gemma3-12b": LLAMA_CPP_COMMIT, "qwen3-8b": LLAMA_CPP_COMMIT,
                "qwen35-9b": LLAMA_CPP_COMMIT_NEW, "gemma4-12b": LLAMA_CPP_COMMIT_NEW,
                "nemo-12b": LLAMA_CPP_COMMIT_NEW, "gemma3-4b": LLAMA_CPP_COMMIT}
QUANT_TYPES = ["Q4_K_M", "Q3_K_M", "Q2_K"]


def write_kernel(slug, title, code, gpu, kernel_sources=(), dataset_sources=()):
    d = os.path.join(HERE, slug)
    os.makedirs(d, exist_ok=True)
    meta = {
        "id": f"{USER}/{slug}", "title": title, "code_file": f"{slug}.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": gpu, "enable_tpu": False,
        "enable_internet": True, "dataset_sources": list(dataset_sources), "competition_sources": [],
        "kernel_sources": list(kernel_sources), "model_sources": [],
    }
    with open(os.path.join(d, "kernel-metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)
    with open(os.path.join(d, f"{slug}.py"), "w", encoding="utf-8") as f:
        f.write(code)
    print("wrote", d)


QUANT_TEMPLATE = r'''"""sol-quant: make plain (no imatrix) GGUF K-quants from BF16. CPU only, no GPU quota."""
import os, subprocess, sys, time
MODEL = {model!r}
REPO, FILE = {repo!r}, {file!r}
TYPES = {types!r}
COMMIT = {commit!r}
def sh(cmd):
    print("$", cmd, flush=True)
    r = subprocess.run(cmd, shell=True)
    if r.returncode != 0:
        raise SystemExit(f"failed: {{cmd}}")
t0 = time.time()
sh("nproc; free -g; df -h /tmp /kaggle/working")
sh("git clone --filter=blob:none https://github.com/ggml-org/llama.cpp /tmp/llama.cpp && git -C /tmp/llama.cpp checkout -q " + COMMIT)
sh("cmake -S /tmp/llama.cpp -B /tmp/build -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DGGML_NATIVE=ON")
sh("cmake --build /tmp/build --target llama-quantize -j 4")
from huggingface_hub import hf_hub_download
src = hf_hub_download(REPO, FILE, local_dir="/tmp/src")
print("downloaded", src, os.path.getsize(src) / 1e9, "GB", f"{{time.time()-t0:.0f}}s", flush=True)
for t in TYPES:
    out = f"/kaggle/working/{{MODEL}}-{{t}}.gguf"
    sh(f"/tmp/build/bin/llama-quantize {{src}} {{out}} {{t}} 4 2>&1 | tail -5")
    print(t, os.path.getsize(out) / 1e9, "GB", f"{{time.time()-t0:.0f}}s", flush=True)
with open("/kaggle/working/QUANT_INFO.txt", "w") as f:
    f.write(f"model={{MODEL}} source={{REPO}}/{{FILE}} llama.cpp={{COMMIT}} types={{TYPES}} imatrix=none\n")
os.remove(src)
sh("ls -la /kaggle/working")
'''


IMAT_TEMPLATE = r'''"""sol-imat: English-calibrated importance-matrix K-quants (CPU only, no GPU quota).
Most GGUF files people download are imatrix quants calibrated mostly on English. This builds the same llama.cpp
commit as the plain quants, computes an imatrix from the model's own Q8_0 on English Wikipedia text
(wikitext-2-raw-v1 train, {chunks} chunks x 512 tokens), and quantizes the BF16 source to Q4_K_M and Q3_K_M with it.
"""
import os, subprocess, time
MODEL = {model!r}
SRC_REPO, SRC_FILE = {repo!r}, {file!r}
Q8_REPO, Q8_FILE = {q8repo!r}, {q8file!r}
COMMIT = {commit!r}
CHUNKS = {chunks!r}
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
from huggingface_hub import hf_hub_download
import pandas as pd
pq = hf_hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/train-00000-of-00001.parquet", repo_type="dataset", local_dir="/tmp/calib")
text = "".join(t for t in pd.read_parquet(pq)["text"].tolist() if t.strip())
open("/tmp/calib/en.txt", "w", encoding="utf-8").write(text[:1_500_000])
print("calibration chars", min(len(text), 1_500_000), f"{{time.time()-t0:.0f}}s", flush=True)
q8 = hf_hub_download(Q8_REPO, Q8_FILE, local_dir="/tmp/q8")
imat = f"/kaggle/working/{{MODEL}}-imatrix-en.dat"
sh(f"/tmp/build/bin/llama-imatrix -m {{q8}} -f /tmp/calib/en.txt -o {{imat}} -c 512 --chunks {{CHUNKS}} -t 4 -ngl 0 2>&1 | tail -25")
print("imatrix done", f"{{time.time()-t0:.0f}}s", flush=True)
os.remove(q8)
src = hf_hub_download(SRC_REPO, SRC_FILE, local_dir="/tmp/src")
for t in ["Q4_K_M", "Q3_K_M"]:
    out = f"/kaggle/working/{{MODEL}}-{{t}}-imat.gguf"
    sh(f"/tmp/build/bin/llama-quantize --imatrix {{imat}} {{src}} {{out}} {{t}} 4 2>&1 | tail -5")
    print(t, os.path.getsize(out) / 1e9, "GB", f"{{time.time()-t0:.0f}}s", flush=True)
with open("/kaggle/working/QUANT_INFO.txt", "w") as f:
    f.write(f"model={{MODEL}} source={{SRC_REPO}}/{{SRC_FILE}} llama.cpp={{COMMIT}} types=Q4_K_M,Q3_K_M "
            f"imatrix=wikitext-2-raw-v1 train, {{CHUNKS}} x 512 tokens, computed from {{Q8_REPO}}/{{Q8_FILE}}\n")
os.remove(src)
sh("ls -la /kaggle/working")
'''
IMAT_MODELS = ["llama31-8b", "gemma3-12b", "qwen35-9b", "gemma4-12b"]
IMAT_CHUNKS = 80


def imat_jobs(mk):
    """Q8_0 reference and the two English-imatrix quants, on all 488 passages + Dakshina (both GPUs, sharded)."""
    fam, _, _, _, _, n_ctx = MODELS[mk]
    runs = [{"tag": "w2imat", "belebele": "belebele_keys", "flores": False, "dakshina": True,
             "configs": cfg_list(mk, ["Q8_0", "Q4_K_M-imat", "Q3_K_M-imat"])}]
    return {g: {"model": mk, "family": fam, "n_ctx": n_ctx, "shard": [g, 2], "runs": runs} for g in range(2)}


CONVERT_TEMPLATE = r'''"""sol-quant2: convert HF safetensors to GGUF with the llama.cpp converter at COMMIT, then quantize (CPU only).
Needed for Mistral-Nemo: the July-2024 f16 GGUF lacks its head-dim metadata (head_dim 128 != 5120/32), so current
llama.cpp rejects quants made from it ("attn_q.weight has wrong shape"). Each output is load-tested with llama-simple.
Mode {mode!r}: "q8" writes the Q8_0 reference straight from the converter; "kq" converts to BF16 in /tmp and writes the
K-quants with llama-quantize (Kaggle keeps at most 20 GB of output, so the two halves run as separate kernels).
"""
import glob, os, shutil, subprocess, time
MODEL, HF_REPO, COMMIT, MODE, TYPES = {model!r}, {hf_repo!r}, {commit!r}, {mode!r}, {types!r}
def sh(cmd):
    print("$", cmd, flush=True)
    r = subprocess.run(cmd, shell=True)
    if r.returncode != 0:
        raise SystemExit(f"failed: {{cmd}}")
t0 = time.time()
sh("nproc; free -g; df -h /tmp /kaggle/working")
sh("git clone --filter=blob:none https://github.com/ggml-org/llama.cpp /tmp/llama.cpp && git -C /tmp/llama.cpp checkout -q " + COMMIT)
sh("cmake -S /tmp/llama.cpp -B /tmp/build -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DGGML_NATIVE=ON")
sh("cmake --build /tmp/build --target llama-quantize llama-simple -j 4")
sh("pip install -q /tmp/llama.cpp/gguf-py transformers sentencepiece safetensors protobuf")
from huggingface_hub import snapshot_download
src = snapshot_download(HF_REPO, local_dir="/tmp/hf", allow_patterns=["*.safetensors", "*.json", "*.txt", "tokenizer*"])
print("downloaded", f"{{time.time()-t0:.0f}}s", flush=True)
def load_test(path):
    sh(f"/tmp/build/bin/llama-simple -m {{path}} -n 2 'Hello' 2>&1 | grep -v '^llama_model_loader: - kv' | tail -12")
if MODE == "q8":
    out = f"/kaggle/working/{{MODEL}}-Q8_0.gguf"
    sh(f"python /tmp/llama.cpp/convert_hf_to_gguf.py {{src}} --outtype q8_0 --outfile {{out}} 2>&1 | tail -15")
    shutil.rmtree("/tmp/hf")
    load_test(out)
else:
    bf16 = "/tmp/model-bf16.gguf"
    sh(f"python /tmp/llama.cpp/convert_hf_to_gguf.py {{src}} --outtype bf16 --outfile {{bf16}} 2>&1 | tail -15")
    shutil.rmtree("/tmp/hf")
    for t in TYPES:
        out = f"/kaggle/working/{{MODEL}}-{{t}}.gguf"
        sh(f"/tmp/build/bin/llama-quantize {{bf16}} {{out}} {{t}} 4 2>&1 | tail -5")
        print(t, os.path.getsize(out) / 1e9, "GB", f"{{time.time()-t0:.0f}}s", flush=True)
    load_test(f"/kaggle/working/{{MODEL}}-{{TYPES[-1]}}.gguf")
    os.remove(bf16)
with open(f"/kaggle/working/QUANT_INFO_{{MODE}}.txt", "w") as f:
    f.write(f"model={{MODEL}} source=HF {{HF_REPO}} (safetensors) converter+llama.cpp={{COMMIT}} mode={{MODE}} types={{TYPES}} imatrix=none\n")
sh("ls -la /kaggle/working")
print(f"total {{time.time()-t0:.0f}}s", flush=True)
'''


def read_src(name):
    with open(os.path.join(ROOT, "src", "sol", name), encoding="utf-8") as f:
        return f.read()


KILL_TEMPLATE = r'''"""sol-kill: week-1 kill test for 'Script or Language?' (GPU T4 x2).

Two worker processes, one per GPU, each scoring one model over all configs.
Mode {mode!r}: smoke = few items + throughput check; full = whole kill-test subset.
"""
import glob, json, os, subprocess, sys, time
MODE = {mode!r}
JOBS = {jobs!r}          # gpu -> {{model, family, n_ctx, configs:[{{name, src, kv}}]}}
SELECTION = {selection!r}
WORKER_SRC = {worker_src!r}
WORK = "/kaggle/working"; TMP = "/tmp/sol"
os.makedirs(TMP, exist_ok=True)
t0 = time.time()
def sh(cmd, check=True):
    print("$", cmd, flush=True)
    r = subprocess.run(cmd, shell=True)
    if check and r.returncode != 0:
        raise SystemExit(f"failed: {{cmd}}")
    return r.returncode
sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv; nproc; free -g; python --version", check=False)
sh("ls /usr/local/ | grep -i cuda; nvcc --version | tail -1", check=False)

# 1) llama-cpp-python with CUDA: prebuilt cu124 wheel first, source build as fallback.
def gpu_ok():
    code = "import llama_cpp; print('llama_cpp', llama_cpp.__version__, 'gpu', llama_cpp.llama_supports_gpu_offload())"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=worker_env())
    print(r.stdout, r.stderr[-2000:], flush=True)
    return r.returncode == 0 and "gpu True" in r.stdout
def worker_env():
    env = dict(os.environ)
    libdirs = set()
    for pat in ["/usr/local/lib/python3*/dist-packages/nvidia/*/lib", "/usr/local/cuda*/lib64", "/usr/local/cuda*/targets/x86_64-linux/lib"]:
        for d in glob.glob(pat):
            if glob.glob(os.path.join(d, "libcudart.so*")) or glob.glob(os.path.join(d, "libcublas*.so*")):
                libdirs.add(d)
    env["LD_LIBRARY_PATH"] = ":".join(sorted(libdirs) + [env.get("LD_LIBRARY_PATH", "")])
    return env
LCP = "0.3.37"   # Nov 2026; vendors a llama.cpp with gemma3/gemma4/qwen3/qwen35 support
whl = glob.glob(f"/kaggle/input/**/llama_cpp_python-{{LCP}}-*.whl", recursive=True)
if whl:
    sh(f"pip install -q {{whl[0]}}")
if not gpu_ok():
    print("no usable wheel -> building llama-cpp-python from source (CUDA, sm_75 only)", flush=True)
    sh("ls -la /usr/local/cuda/lib64/stubs/ 2>/dev/null | head; ldconfig -p | grep -i libcuda | head -3", check=False)
    sh("for d in /usr/local/cuda/lib64 /usr/local/cuda/targets/x86_64-linux/lib; do "
       "[ -e $d/stubs/libcuda.so ] && [ ! -e $d/libcuda.so ] && ln -sf $d/stubs/libcuda.so $d/libcuda.so; done; true", check=False)
    sh("pip uninstall -y -q llama-cpp-python", check=False)
    os.makedirs(f"{{WORK}}/wheels", exist_ok=True)
    # The Kaggle image has no libcuda stub; point CMake at the real driver library
    # (mounted by the GPU runtime), and drop the VMM pool if it still is not found.
    libcuda = subprocess.run("find / -xdev -name 'libcuda.so*' 2>/dev/null | grep -v stubs | sort | head -5",
                             shell=True, capture_output=True, text=True).stdout.split()
    libcuda += subprocess.run("find /usr/local/nvidia /usr/lib64-nvidia /usr/lib/x86_64-linux-gnu -name 'libcuda.so*' 2>/dev/null | head -5",
                              shell=True, capture_output=True, text=True).stdout.split()
    print("libcuda candidates:", libcuda, flush=True)
    extra = f"-DCUDA_cuda_driver_LIBRARY={{libcuda[0]}}" if libcuda else "-DGGML_CUDA_NO_VMM=ON"
    rc = sh("CMAKE_BUILD_PARALLEL_LEVEL=4 CMAKE_ARGS='-DGGML_CUDA=on -DCMAKE_CUDA_ARCHITECTURES=75 -DGGML_NATIVE=OFF "
            "-DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF "
            f"{{extra}}' pip wheel -v --no-deps -w {{WORK}}/wheels llama-cpp-python=={{LCP}} > {{WORK}}/wheels/build.log 2>&1", check=False)
    if rc != 0 and libcuda:
        print("retry with GGML_CUDA_NO_VMM=ON", flush=True)
        rc = sh("CMAKE_BUILD_PARALLEL_LEVEL=4 CMAKE_ARGS='-DGGML_CUDA=on -DCMAKE_CUDA_ARCHITECTURES=75 -DGGML_NATIVE=OFF "
                "-DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF "
                f"-DGGML_CUDA_NO_VMM=ON -DCUDA_cuda_driver_LIBRARY={{libcuda[0]}}' "
                f"pip wheel -v --no-deps -w {{WORK}}/wheels llama-cpp-python=={{LCP}} > {{WORK}}/wheels/build2.log 2>&1", check=False)
    if rc != 0:
        sh(f"grep -n -i -E 'error|fatal|not found' {{WORK}}/wheels/build.log | head -40; tail -60 {{WORK}}/wheels/build.log", check=False)
        raise SystemExit("wheel build failed")
    sh(f"pip install -q {{WORK}}/wheels/llama_cpp_python-*.whl")
    if not gpu_ok():
        raise SystemExit("llama-cpp-python has no GPU offload")
print(f"setup done {{time.time()-t0:.0f}}s", flush=True)

# 2) worker module + selection
os.makedirs(f"{{TMP}}/code", exist_ok=True)
with open(f"{{TMP}}/code/worker.py", "w", encoding="utf-8") as f:
    f.write(WORKER_SRC)
with open(f"{{TMP}}/selection.json", "w") as f:
    json.dump(SELECTION, f)

sh(f"cd {{TMP}}/code && {{sys.executable}} -c \"import worker; worker.load_belebele('{{TMP}}/data'); worker.load_flores200('{{TMP}}/data'); print('data ready')\"")

# 3) pre-download shared HF files once (both shards use the same Q8_0), then one worker per GPU
from huggingface_hub import hf_hub_download
_hf = sorted({{c["src"] for job in JOBS.values() for r in (job.get("runs") or [{{"configs": job.get("configs", [])}}])
               for c in r["configs"] if c["src"].startswith("hf:")}})
for _src in _hf:
    _repo, _fn = _src[3:].split("::")
    print("predownload", _fn, hf_hub_download(_repo, _fn, local_dir="/tmp/sol/models"), f"{{time.time()-t0:.0f}}s", flush=True)
procs = []
for gpu, job in JOBS.items():
    with open(f"{{TMP}}/job{{gpu}}.json", "w") as f:
        json.dump(job, f)
    env = worker_env(); env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    logf = open(f"{{WORK}}/worker{{gpu}}_{{job['model']}}.log", "w")
    p = subprocess.Popen([sys.executable, f"{{TMP}}/code/worker.py", f"{{TMP}}/job{{gpu}}.json", MODE],
                         env=env, stdout=logf, stderr=subprocess.STDOUT)
    procs.append((gpu, job["model"], p, logf))
    time.sleep(20)
while any(p.poll() is None for _, _, p, _ in procs):
    time.sleep(60)
    for gpu, m, p, _ in procs:
        lf = f"{{WORK}}/worker{{gpu}}_{{m}}.log"
        tail = open(lf, encoding="utf-8", errors="ignore").read().strip().splitlines()[-1:] if os.path.exists(lf) else []
        print(f"{{time.time()-t0:.0f}}s gpu{{gpu}} {{m}}: {{tail}}", flush=True)
for gpu, m, p, logf in procs:
    logf.close()
    print("worker", gpu, m, "exit", p.returncode, flush=True)
sh(f"ls -la {{WORK}}/results || true", check=False)
print(f"total {{time.time()-t0:.0f}}s", flush=True)
'''

WORKER_MAIN = r'''

# ---------------- worker entry point ----------------
if __name__ == "__main__":
    import sys, json, time, os
    job = json.load(open(sys.argv[1])); mode = sys.argv[2]
    def log(*a):
        print(time.strftime("%H:%M:%S"), *a, flush=True)
    sel_all = json.load(open("/tmp/sol/selection.json"))
    raw = "/tmp/sol/data"
    bele = load_belebele(raw)
    flores = load_flores200(raw)
    dak = None
    runs = job.get("runs") or [{"tag": mode, "belebele": "belebele_keys", "flores": True, "dakshina": False,
                                "configs": job["configs"]}]
    si, sn = job.get("shard", [0, 1])
    suffix = f"__s{si}" if sn > 1 else ""
    from huggingface_hub import hf_hub_download
    def resolve(c):
        src = c["src"]
        if src.startswith("hf:"):
            repo, fn = src[3:].split("::")
            return hf_hub_download(repo, fn, local_dir="/tmp/sol/models")
        hits = glob.glob(src, recursive=True)
        return hits[0] if hits else None
    for run in runs:
        sel = {"belebele_keys": sel_all[run["belebele"]] if run.get("belebele") else [],
               "flores_idx": sel_all["flores_idx"] if run.get("flores") else []}
        if mode == "smoke":
            sel = {"belebele_keys": sel["belebele_keys"][:6], "flores_idx": sel["flores_idx"][:6]}
        items = build_items(bele, flores, sel, job["family"])
        if run.get("dakshina"):
            if dak is None:
                hits = glob.glob("/kaggle/input/**/dakshina_sel.json", recursive=True)
                dak = json.load(open(hits[0], encoding="utf-8")) if hits else {}
                log("dakshina file", hits[:1], {k: len(v) for k, v in dak.items()})
            ditems = build_dakshina_items(dak, job["family"])
            items += ditems[:24] if mode == "smoke" else ditems
        items = [it for k, it in enumerate(items) if k % sn == si]
        configs = []
        for c in run["configs"]:
            path = resolve(c)
            if path is None:
                log("MISSING", c["src"]); continue
            configs.append({"name": c["name"], "path": path, "kv": c["kv"]})
            log("config", c["name"], path, c["kv"])
        log(f"{job['model']} run={run['tag']} shard={si}/{sn}: {len(items)} items, {len(configs)} configs")
        run_configs(job["model"], job["family"], configs, items, f"/kaggle/working/results/{run['tag']}",
                    job["n_ctx"], log=log, suffix=suffix)
    log("worker done")
'''


def worker_source():
    src = read_src("data.py") + "\n\n" + read_src("score.py") + "\nimport glob\n" + WORKER_MAIN
    return src


def kill_jobs(models, with_quants):
    jobs = {}
    for gpu, mk in enumerate(models):
        fam, _, _, q8r, q8f, n_ctx = MODELS[mk]
        cfgs = [{"name": "Q8_0", "src": f"hf:{q8r}::{q8f}", "kv": "f16"}]
        if with_quants:
            for t in QUANT_TYPES:
                cfgs.append({"name": t, "src": f"/kaggle/input/**/{mk}-{t}.gguf", "kv": "f16"})
        cfgs.append({"name": "Q8_0-kvq8_0", "src": f"hf:{q8r}::{q8f}", "kv": "q8_0"})
        cfgs.append({"name": "Q8_0-kvq4_0", "src": f"hf:{q8r}::{q8f}", "kv": "q4_0"})
        jobs[gpu] = {"model": mk, "family": fam, "n_ctx": n_ctx, "configs": cfgs}
    return jobs


def cfg_list(mk, names):
    _, _, _, q8r, q8f, _ = MODELS[mk]
    q8 = f"/kaggle/input/**/{mk}-Q8_0.gguf" if q8r == "local" else f"hf:{q8r}::{q8f}"
    table = {"Q8_0": (q8, "f16"), "Q4_K_M": (f"/kaggle/input/**/{mk}-Q4_K_M.gguf", "f16"),
             "Q3_K_M": (f"/kaggle/input/**/{mk}-Q3_K_M.gguf", "f16"), "Q2_K": (f"/kaggle/input/**/{mk}-Q2_K.gguf", "f16"),
             "Q8_0-kvq8_0": (q8, "q8_0"), "Q8_0-kvq4_0": (q8, "q4_0"),
             "Q8_0-kq4_0": (q8, "k_q4_0"), "Q8_0-vq4_0": (q8, "v_q4_0"),
             "Q4_K_M-imat": (f"/kaggle/input/**/{mk}-Q4_K_M-imat.gguf", "f16"),
             "Q3_K_M-imat": (f"/kaggle/input/**/{mk}-Q3_K_M-imat.gguf", "f16")}
    return [{"name": n, "src": table[n][0], "kv": table[n][1]} for n in names]


W2_MAIN = ["Q8_0", "Q4_K_M", "Q3_K_M", "Q2_K", "Q8_0-kvq4_0"]
W2_KVSPLIT = ["Q8_0", "Q8_0-kq4_0", "Q8_0-vq4_0", "Q8_0-kvq8_0"]


def week2_jobs(mk, sharded=True):
    """Both GPUs run the same model on disjoint shards.
    Run 'w2main': all 488 passages + FLORES + Dakshina on the main configs.
    Run 'w2kv': the 200 kill-test passages on K-only / V-only / q8_0 KV (fresh reference)."""
    fam, _, _, _, _, n_ctx = MODELS[mk]
    runs = [{"tag": "w2main", "belebele": "belebele_keys", "flores": True, "dakshina": True,
             "configs": cfg_list(mk, W2_MAIN)},
            {"tag": "w2kv", "belebele": "kill_keys", "flores": False, "dakshina": False,
             "configs": cfg_list(mk, W2_KVSPLIT)}]
    n = 2 if sharded else 1
    return {g: {"model": mk, "family": fam, "n_ctx": n_ctx, "shard": [g, n], "runs": runs} for g in range(n)}


DAKSHINA_TEMPLATE = r'''"""sol-dakshina-prep: pull human-romanized parallel sentences from Dakshina v1.0 (CPU only)."""
import json, os, random, re, tarfile, urllib.request
URL = "https://storage.googleapis.com/gresearch/dakshina/dakshina_dataset_v1.0.tar"
LANGS = ["ur", "sd", "pa", "hi", "bn", "si"]
N = 300
pat = re.compile(r"/(" + "|".join(LANGS) + r")/romanized/.*\.txt$")
got, names = {}, []
with urllib.request.urlopen(URL) as resp:
    with tarfile.open(fileobj=resp, mode="r|") as t:
        for m in t:
            if "/romanized/" in m.name:
                names.append(m.name)
            if m.isfile() and pat.search(m.name):
                got[m.name] = t.extractfile(m).read().decode("utf-8").splitlines()
print("romanized members:", len(names)); print("\n".join(sorted(names)[:80]))
out, stats = {}, {}
for lang in LANGS:
    nat = next((v for k, v in got.items() if f"/{lang}/" in k and k.endswith(".test.native.txt")), None)
    rom = next((v for k, v in got.items() if f"/{lang}/" in k and k.endswith(".test.roman.txt")), None)
    if nat is None or rom is None or len(nat) != len(rom):
        print("SKIP", lang, None if nat is None else len(nat), None if rom is None else len(rom)); continue
    idx = [i for i in range(len(nat)) if 8 <= len(rom[i].split()) <= 40 and nat[i].strip() and rom[i].strip()]
    pick = sorted(random.Random(0).sample(idx, min(N, len(idx))))
    out[lang] = [{"idx": i, "native": nat[i].strip(), "roman": rom[i].strip()} for i in pick]
    stats[lang] = {"test_lines": len(nat), "eligible": len(idx), "picked": len(pick)}
os.makedirs("/kaggle/working", exist_ok=True)
json.dump(out, open("/kaggle/working/dakshina_sel.json", "w", encoding="utf-8"), ensure_ascii=False)
json.dump(stats, open("/kaggle/working/dakshina_stats.json", "w"), indent=1)
print(stats)
for lang in out:
    print(lang, "|", out[lang][0]["native"][:80], "||", out[lang][0]["roman"][:80])
'''

VERSIONCHECK_TEMPLATE = r'''"""sol-quant-versioncheck: do two llama.cpp commits make identical K-quants? (CPU only)"""
import hashlib, os, subprocess
OLD, NEW = {old!r}, {new!r}
def sh(c):
    print("$", c, flush=True); r = subprocess.run(c, shell=True)
    if r.returncode: raise SystemExit("failed: " + c)
for tag, commit in [("old", OLD), ("new", NEW)]:
    sh(f"git clone -q --filter=blob:none https://github.com/ggml-org/llama.cpp /tmp/l-{{tag}} && git -C /tmp/l-{{tag}} checkout -q {{commit}}")
    sh(f"cmake -S /tmp/l-{{tag}} -B /tmp/b-{{tag}} -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DGGML_NATIVE=ON > /dev/null")
    sh(f"cmake --build /tmp/b-{{tag}} --target llama-quantize -j 4 > /dev/null")
from huggingface_hub import hf_hub_download
src = hf_hub_download("unsloth/Llama-3.1-8B-Instruct-GGUF", "Llama-3.1-8B-Instruct-BF16.gguf", local_dir="/tmp/src")
res = {{}}
for t in ["Q4_K_M", "Q2_K"]:
    for tag in ["old", "new"]:
        out = f"/tmp/{{tag}}-{{t}}.gguf"
        sh(f"/tmp/b-{{tag}}/bin/llama-quantize {{src}} {{out}} {{t}} 4 > /tmp/{{tag}}-{{t}}.log 2>&1")
        # hash tensor data only (skip the header/metadata, which carries version strings)
        subprocess.run("pip install -q /tmp/l-new/gguf-py", shell=True)
        import gguf
        r = gguf.GGUFReader(out)
        h = hashlib.sha256()
        for ten in r.tensors:
            h.update(ten.name.encode()); h.update(str(ten.tensor_type).encode()); h.update(bytes(ten.data.tobytes()))
        res[(tag, t)] = (os.path.getsize(out), h.hexdigest())
        os.remove(out)
lines = [f"{{k}}: size={{v[0]}} tensors_sha256={{v[1]}}" for k, v in sorted(res.items())]
for t in ["Q4_K_M", "Q2_K"]:
    lines.append(f"{{t}} identical tensors old vs new: {{res[('old', t)][1] == res[('new', t)][1]}}")
open("/kaggle/working/versioncheck.txt", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
'''


if __name__ == "__main__":
    for mk in MODELS:
        fam, r, f, _, _, _ = MODELS[mk]
        write_kernel(f"sol-quant-{mk}", f"sol quant {mk}",
                     QUANT_TEMPLATE.format(model=mk, repo=r, file=f, types=QUANT_TYPES, commit=QUANT_COMMIT[mk]),
                     gpu=False)
    write_kernel("sol-dakshina-prep", "sol dakshina prep", DAKSHINA_TEMPLATE, gpu=False)
    write_kernel("sol-quant-versioncheck", "sol quant versioncheck",
                 VERSIONCHECK_TEMPLATE.format(old=LLAMA_CPP_COMMIT, new=LLAMA_CPP_COMMIT_NEW), gpu=False)
    sel2 = json.load(open(os.path.join(ROOT, "data", "evalsets", "week2_selection.json")))
    kill_sel = json.load(open(os.path.join(ROOT, "data", "evalsets", "killtest_v1_selection.json")))
    sel2["kill_keys"] = kill_sel["belebele_keys"]
    ws0 = read_src("data.py") + "\n\n" + read_src("score.py") + "\nimport glob\n" + WORKER_MAIN
    for mk in IMAT_MODELS:
        fam, r, f, q8r, q8f, _ = MODELS[mk]
        write_kernel(f"sol-imat-{mk}", f"sol imat {mk}",
                     IMAT_TEMPLATE.format(model=mk, repo=r, file=f, q8repo=q8r, q8file=q8f, commit=QUANT_COMMIT[mk],
                                          chunks=IMAT_CHUNKS), gpu=False)
        write_kernel(f"sol-imat-score-{mk}", f"sol imat score {mk}",
                     KILL_TEMPLATE.format(mode="full", jobs=imat_jobs(mk), selection=sel2, worker_src=ws0),
                     gpu=True, kernel_sources=[f"{USER}/sol-imat-{mk}"], dataset_sources=[WHEEL_DATASET])
    for _mode, _types in [("q8", ["Q8_0"]), ("kq", ["Q4_K_M", "Q3_K_M", "Q2_K"])]:
        write_kernel(f"sol-quant2-nemo-12b-{_mode}", f"sol quant2 nemo-12b {_mode}",
                     CONVERT_TEMPLATE.format(model="nemo-12b", hf_repo="unsloth/Mistral-Nemo-Instruct-2407",
                                             commit=QUANT_COMMIT["nemo-12b"], mode=_mode, types=_types), gpu=False)
    _f, _r, _fn, _, _, _ = MODELS["nemo-12b"]
    write_kernel("sol-quant-nemo-12b-q8", "sol quant nemo-12b q8",
                 QUANT_TEMPLATE.format(model="nemo-12b", repo=_r, file=_fn, types=["Q8_0"], commit=QUANT_COMMIT["nemo-12b"]),
                 gpu=False)
    for mk in ["qwen35-9b", "gemma4-12b", "llama31-8b", "gemma3-12b", "qwen3-8b", "nemo-12b", "gemma3-4b"]:
        for mode in ["smoke", "full"]:
            slug = f"sol-w2-{mk}" + ("-smoke" if mode == "smoke" else "")
            write_kernel(slug, slug.replace("-", " "),
                         KILL_TEMPLATE.format(mode=mode, jobs=week2_jobs(mk), selection=sel2, worker_src=ws0),
                         gpu=True, kernel_sources=([f"{USER}/sol-quant2-{mk}-q8", f"{USER}/sol-quant2-{mk}-kq"] if mk == "nemo-12b"
                                                   else [f"{USER}/sol-quant-{mk}"])
                         + ([f"{USER}/sol-dakshina-prep"] if os.environ.get("SOL_USE_DAKSHINA_KERNEL") == "1" else []),
                         dataset_sources=[WHEEL_DATASET])

    sel = json.load(open(os.path.join(ROOT, "data", "evalsets", "killtest_v1_selection.json")))
    ws = worker_source()
    kill_models = ["llama31-8b", "gemma3-12b"]
    write_kernel("sol-kill-smoke", "sol kill smoke",
                 KILL_TEMPLATE.format(mode="smoke", jobs=kill_jobs(kill_models, False), selection=sel, worker_src=ws),
                 gpu=True)
    write_kernel("sol-kill-full", "sol kill full",
                 KILL_TEMPLATE.format(mode="full", jobs=kill_jobs(kill_models, True), selection=sel, worker_src=ws),
                 gpu=True, kernel_sources=[f"{USER}/sol-quant-{m}" for m in kill_models], dataset_sources=[WHEEL_DATASET])


if __name__ == "__main__":
    # combined week-2 smoke: one session, Qwen3.5 on GPU0 and Gemma-4 on GPU1 (unsharded)
    j0 = week2_jobs("qwen35-9b", sharded=False)[0]
    j1 = week2_jobs("gemma4-12b", sharded=False)[0]
    write_kernel("sol-w2-smoke", "sol w2 smoke",
                 KILL_TEMPLATE.format(mode="smoke", jobs={0: j0, 1: j1}, selection=sel2, worker_src=ws0),
                 gpu=True, kernel_sources=[],
                 dataset_sources=[WHEEL_DATASET])


DIAG_TEMPLATE = r'''"""sol-kv-diag (CPU only, free): is Gemma-4's KV-quant fragility a llama.cpp artefact?
1) For each model, load Q8_0 with a q4_0 KV cache (verbose) and record attention-rotation / KV-cache log lines.
2) Gemma-4 and Gemma-3: KL of q4_0 and q8_0 KV vs f16 KV, with and without the Hadamard rotation
   (LLAMA_ATTN_ROT_DISABLE=1), on the CPU backend (independent of the CUDA kernels).
"""
import glob, json, os, re, subprocess, sys, time
WORKER_SRC = {worker_src!r}
MODELS = {models!r}      # key -> (family, q8 repo, q8 file)
KEYS = {keys!r}
VARIANTS = ["eng_Latn", "urd_Arab", "urd_Latn", "hin_Deva", "hin_Latn"]
T = "/tmp/sol"; W = "/kaggle/working"
os.makedirs(T + "/code", exist_ok=True); os.makedirs(W + "/diag", exist_ok=True)
t0 = time.time()
def sh(c, check=True):
    print("$", c, flush=True); r = subprocess.run(c, shell=True)
    if check and r.returncode: raise SystemExit("failed: " + c)
sh("nproc; free -g; df -h /tmp | tail -1")
sh("CMAKE_BUILD_PARALLEL_LEVEL=4 CMAKE_ARGS='-DGGML_NATIVE=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF "
   "-DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF' pip install -q llama-cpp-python==0.3.37 > /tmp/build.log 2>&1 || (tail -30 /tmp/build.log; false)")
print(f"built {{time.time()-t0:.0f}}s", flush=True)
open(T + "/code/worker.py", "w", encoding="utf-8").write(WORKER_SRC)
sys.path.insert(0, T + "/code")
import worker as Wk
bele = Wk.load_belebele(T + "/data"); flores = Wk.load_flores200(T + "/data")
from huggingface_hub import hf_hub_download
summary = {{}}
for mk, (fam, repo, fn) in MODELS.items():
    path = hf_hub_download(repo, fn, local_dir=T + "/models")
    probe = ("from llama_cpp import Llama; Llama(model_path=%r, n_gpu_layers=0, n_ctx=512, type_k=2, type_v=2, "
             "flash_attn=True, verbose=True)" % path)
    r = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)
    lines = [l for l in (r.stdout + r.stderr).splitlines()
             if re.search(r"rot|kv_cache|n_embd_head|n_head_kv|swa|head_dim|n_rot", l, re.I)]
    open(f"{{W}}/diag/{{mk}}_kvlog.txt", "w").write("\n".join(lines))
    print(f"== {{mk}} KV log:\n" + "\n".join(lines[:40]), flush=True)
    summary[mk] = {{"rot_lines": [l for l in lines if "rot" in l.lower()][:12]}}
    if mk in ("gemma4-12b", "gemma3-12b"):
        items = [it for it in Wk.build_items(bele, flores, {{"belebele_keys": KEYS, "flores_idx": []}}, fam)
                 if it["variant"] in VARIANTS]
        base = dict(path=path, n_gpu_layers=0, threads=4)
        cfgs = [dict(base, name="f16", kv="f16"),
                dict(base, name="q4_0-rot", kv="q4_0"), dict(base, name="q4_0-norot", kv="q4_0", env={{"LLAMA_ATTN_ROT_DISABLE": "1"}}),
                dict(base, name="q8_0-rot", kv="q8_0"), dict(base, name="q8_0-norot", kv="q8_0", env={{"LLAMA_ATTN_ROT_DISABLE": "1"}})]
        Wk.run_configs(mk, fam, cfgs, items, W + "/diag/cpu", 1024, log=lambda *a: print(*a, flush=True))
        res = {{}}
        for c in cfgs[1:]:
            rs = [json.loads(l) for l in open(f"{{W}}/diag/cpu/{{mk}}__{{c['name']}}.jsonl", encoding="utf-8")]
            res[c["name"]] = {{v: round(sum(r["kl_mean"] for r in rs if r["variant"] == v) / max(1, sum(r["variant"] == v for r in rs)), 4)
                             for v in VARIANTS}}
        summary[mk]["cpu_kl_mean"] = res
        print(mk, json.dumps(res), flush=True)
    os.remove(path)
json.dump(summary, open(W + "/diag/summary.json", "w"), indent=1)
print(f"done {{time.time()-t0:.0f}}s")
'''


if __name__ == "__main__":
    _diag_models = {m: (MODELS[m][0], MODELS[m][3], MODELS[m][4]) for m in ["gemma4-12b", "gemma3-12b", "qwen35-9b", "llama31-8b"]}
    _kill = json.load(open(os.path.join(ROOT, "data", "evalsets", "killtest_v1_selection.json")))["belebele_keys"][:5]
    _ws = read_src("data.py") + "\n\n" + read_src("score.py") + "\nimport glob\n"
    write_kernel("sol-kv-diag", "sol kv diag", DIAG_TEMPLATE.format(worker_src=_ws, models=_diag_models, keys=_kill), gpu=False)
