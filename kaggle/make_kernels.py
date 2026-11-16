"""Generate self-contained Kaggle kernel folders from src/sol/*.py.

  python kaggle/make_kernels.py            -> writes kaggle/<slug>/ folders
Push with:
  uv run --with kaggle --with six kaggle kernels push -p kaggle/<slug> [--accelerator NvidiaTeslaT4] [-t SECONDS]
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
USER = os.environ.get("SOL_KAGGLE_USER", "YOUR_KAGGLE_USER")
WHEEL_DATASET = f"{USER}/sol-llama-cpp-python-cu13-sm75"   # private; holds the built wheel
LLAMA_CPP_COMMIT = "c0159f9c1f874da15e94f371d136f5920b4b5335"  # vendored by llama-cpp-python 0.3.19

MODELS = {
    # key: (family, bf16 repo, bf16 file, q8 repo, q8 file, n_ctx)
    "llama31-8b": ("llama3", "unsloth/Llama-3.1-8B-Instruct-GGUF", "Llama-3.1-8B-Instruct-BF16.gguf",
                   "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF", "Meta-Llama-3.1-8B-Instruct-Q8_0.gguf", 2816),
    "gemma3-12b": ("gemma3", "unsloth/gemma-3-12b-it-GGUF", "gemma-3-12b-it-BF16.gguf",
                   "unsloth/gemma-3-12b-it-GGUF", "gemma-3-12b-it-Q8_0.gguf", 1024),
    "qwen3-8b": ("qwen3", "unsloth/Qwen3-8B-GGUF", "Qwen3-8B-BF16.gguf",
                 "Qwen/Qwen3-8B-GGUF", "Qwen3-8B-Q8_0.gguf", 2304),
}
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

# 3) one worker per GPU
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
    sel = json.load(open("/tmp/sol/selection.json"))
    if mode == "smoke":
        sel = {"belebele_keys": sel["belebele_keys"][:6], "flores_idx": sel["flores_idx"][:6]}
    raw = "/tmp/sol/data"
    bele = load_belebele(raw)
    flores = load_flores200(raw)
    items = build_items(bele, flores, sel, job["family"])
    log(f"{job['model']}: {len(items)} items, mode={mode}")
    from huggingface_hub import hf_hub_download
    configs = []
    for c in job["configs"]:
        src = c["src"]
        if src.startswith("hf:"):
            repo, fn = src[3:].split("::")
            path = hf_hub_download(repo, fn, local_dir="/tmp/sol/models")
        else:
            hits = glob.glob(src, recursive=True)
            if not hits:
                log("MISSING", src); continue
            path = hits[0]
        configs.append({"name": c["name"], "path": path, "kv": c["kv"]})
        log("config", c["name"], path)
    run_configs(job["model"], job["family"], configs, items, f"/kaggle/working/results/{mode}", job["n_ctx"], log=log)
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


if __name__ == "__main__":
    for mk in MODELS:
        fam, r, f, _, _, _ = MODELS[mk]
        write_kernel(f"sol-quant-{mk}", f"sol quant {mk}",
                     QUANT_TEMPLATE.format(model=mk, repo=r, file=f, types=QUANT_TYPES, commit=LLAMA_CPP_COMMIT),
                     gpu=False)
    sel = json.load(open(os.path.join(ROOT, "data", "evalsets", "killtest_v1_selection.json")))
    ws = worker_source()
    kill_models = ["llama31-8b", "gemma3-12b"]
    write_kernel("sol-kill-smoke", "sol kill smoke",
                 KILL_TEMPLATE.format(mode="smoke", jobs=kill_jobs(kill_models, False), selection=sel, worker_src=ws),
                 gpu=True)
    write_kernel("sol-kill-full", "sol kill full",
                 KILL_TEMPLATE.format(mode="full", jobs=kill_jobs(kill_models, True), selection=sel, worker_src=ws),
                 gpu=True, kernel_sources=[f"{USER}/sol-quant-{m}" for m in kill_models], dataset_sources=[WHEEL_DATASET])
