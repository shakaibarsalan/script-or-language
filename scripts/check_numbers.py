"""Trace every number in the paper versions (ICLR full, ICLR short, arXiv; \\input files expanded) to a result file.

Sources: results/paper_numbers.json, results/mlx_kv_summary.json, results/w2_summary.md, results/killtest_summary.md, results/kvdiag_summary.json,
results/w2_kv_split.txt, results/quant_versioncheck.txt, results/fertility_belebele.json (as ratios), results/bf16ref_summary.json, results/ext2_numbers.json,
results/robustness_r3.json, results/robustness_r3b.json, results/flips_margin_r3.json, results/within_model_r3.json, results/token_types_r3.json, paper/tables/*.tex.
A number counts as traced if it (or its value x100 / /100, sign dropped, rounded to the shown precision) occurs in a
source. Untraced numbers are printed with context for a manual check; design constants (sizes, counts) are listed in
DESIGN and only need to match the setup.
  python -I scripts/check_numbers.py
"""
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")
PAPER = os.path.join(ROOT, "paper")
VERSIONS = [v for v in ["iclr_main.tex", "iclr_short.tex", "arxiv_main.tex", "iclr_scieval.tex"] if os.path.exists(os.path.join(PAPER, v))]  # arxiv_main.tex is not in the public release


def flatten(path):
    """Read a .tex file, drop comment lines, and expand \\input{...} (relative to paper/) recursively."""
    lines = [l for l in open(path, encoding="utf-8").read().splitlines() if not l.lstrip().startswith("%")]
    txt = "\n".join(lines)
    return re.sub(r"\\input\{([^}]+)\}",
                  lambda m: flatten(os.path.join(PAPER, m.group(1) if m.group(1).endswith(".tex") else m.group(1) + ".tex")),
                  txt)


bodies = {}
for v in VERSIONS:
    t = flatten(os.path.join(PAPER, v))
    bodies[v] = t[t.find(r"\begin{document}"):]

raw = []


def add(x):
    try:
        f = float(x)
    except (TypeError, ValueError):
        return
    raw.extend([f, abs(f), f * 100, abs(f) * 100])


def walk(o):
    if isinstance(o, dict):
        for k, v in o.items():
            walk(k); walk(v)
    elif isinstance(o, (list, tuple)):
        for v in o:
            walk(v)
    else:
        add(o)


for f in ["paper_numbers.json", "kvdiag_summary.json", "review_numbers.json", "surprisal_matched_ci.json", "mlx_kv_summary.json", "appendix_numbers.json", "compute_paper_a.json", "replication_numbers.json", "bf16ref_summary.json", "ext2_numbers.json",
          "robustness_r3.json", "robustness_r3b.json", "flips_margin_r3.json", "within_model_r3.json", "token_types_r3.json", "estimand_r3.json", "fullkl_impute_r3.json", "round16.json", "fig_crossover_r11.json", "run9.json", "fullkl_impute_boot.json", "position_r3.json", "fullkl_matched.json", "run10.json", "round8.json", "gemma4_check.json", "g4hf_check.json", "run11.json", "round11.json", "round12.json", "g4sanity.json", "round13.json", "round14.json", "round15.json", "run11b.json", "run11b_paper.json", "run9b.json"]:
    walk(json.load(open(os.path.join(ROOT, "results", f), encoding="utf-8")))
fert = json.load(open(os.path.join(ROOT, "results", "fertility_belebele.json"), encoding="utf-8"))
for v in fert:
    for t in fert[v]:
        if t != "chars":
            add(fert[v][t] / fert["eng_Latn"][t])
for a in fert:
    for b in fert:
        for t in fert[a]:
            if t != "chars" and t in fert[b]:
                add(fert[a][t] / fert[b][t])
for f in ["w2_summary.md", "killtest_summary.md", "w2_kv_split.txt", "quant_versioncheck.txt", "review_analyses.md", "surprisal_matched.md"]:
    p = os.path.join(ROOT, "results", f)
    if os.path.exists(p):
        for x in re.findall(r"-?\d+\.?\d*(?:e-?\d+)?", open(p, encoding="utf-8").read()):
            add(x)
for p in os.listdir(os.path.join(ROOT, "paper", "tables")):
    for x in re.findall(r"-?\d+\.\d+", open(os.path.join(ROOT, "paper", "tables", p), encoding="utf-8").read()):
        add(x)

DESIGN = {"8", "12", "9", "4", "3", "2", "1", "0", "5", "6", "7", "10", "13", "14", "15", "16", "20", "25", "32", "35",
          "40", "42", "55", "64", "122", "200", "300", "488", "900", "2024", "2025", "2026", "2027", "3.5", "3.1", "0.3.37",
          "3000", "3,000", "21394", "4.0", "100", "50", "512", "43"}
total = 0
for v, body in bodies.items():
    untraced = []
    n_checked = 0
    for m in re.finditer(r"(?<![\w.\\{])[-+]?\d+(?:\.\d+)?(?:,\d{3})*", body):
        s = m.group(0).lstrip("+")
        if s.replace("-", "") in DESIGN:
            continue
        try:
            f = float(s.replace(",", ""))
        except ValueError:
            continue
        n_checked += 1
        d = len(s.split(".")[1]) if "." in s else 0
        if d == 0 and abs(f) <= 100:
            hit = any(abs(x - abs(f)) < 1e-9 for x in raw) or any(round(x, 0) == abs(f) and abs(x - round(x)) > 1e-9 for x in raw)
        else:
            hit = any(round(x, d) == round(abs(f), d) for x in raw)
        if hit:
            continue
        ctx = body[max(0, m.start() - 50):m.end() + 30].replace("\n", " ")
        untraced.append((s, ctx))
    print(f"{v}: {n_checked} numbers checked, {len(untraced)} untraced")
    for s, c in untraced:
        print(f"  {s:>8} | ...{c}...")
    total += len(untraced)
print(f"numbers not traced automatically: {total}")
