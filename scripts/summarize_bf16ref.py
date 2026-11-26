"""Is Q8_0 an adequate reference? (Prediction P5, EXTENSION-25NOV.md.) Summarizes the Mac BF16 runs of
scripts/mac_bf16_ref.py (200 kill-test Belebele passages x 15 variants, KL from a BF16 reference) against the
Kaggle week-2 runs (KL from the Q8_0 reference) on the same passages.

P5a: KL(BF16 -> Q8_0) < 10% of KL(BF16 -> Q4_K_M) for every variant (sums over passages).
P5b: per-pair rho of Q4_K_M and Q3_K_M with the BF16 reference is within 0.05 of rho with the Q8_0 reference.
rho = ln(sum KL native / sum KL second) - ln(sum tokens native / sum tokens second), as in review_analyses.py.
Writes results/bf16ref_summary.{json,md} and, from the raw Mac runs, the per-item file results/bf16ref_items.csv.gz.
Without the raw runs (the released copy) it reads that file and results/replication_items.csv.gz (Kaggle side).
  python3 -I scripts/summarize_bf16ref.py
"""
import csv
import glob
import gzip
import io
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from sol import data as D  # noqa: E402

MAC = os.path.join(ROOT, "results", "raw", "mac-bf16ref")
KAGGLE = {"llama31-8b": "w2-llama31", "qwen35-9b": "w2-qwen35"}
QUANTS = ["Q4_K_M", "Q3_K_M"]
ITEMS = os.path.join(ROOT, "results", "bf16ref_items.csv.gz")
REPL_ITEMS = os.path.join(ROOT, "results", "replication_items.csv.gz")
COLS = ["model", "config", "src", "variant", "key", "n_tok_text", "nll", "kl_sum", "pred"]
RAW_MAC = bool(glob.glob(os.path.join(MAC, "*__BF16.jsonl")))
MAIN_EXCL_SIN = ["urd", "hin", "ben", "npi", "arb"]  # native/romanized pairs without Sinhala, as in the paper


def load(paths):
    d = {}
    for p in paths:
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            d[r["uid"]] = r
    return d


def from_csv(path, model, cfg):
    d = {}
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["model"] == model and r["config"] == cfg:
                r = {k: r[k] for k in COLS}
                r["uid"] = f"{r['src']}|{r['variant']}|{r['key']}"
                r["n_tok_text"] = int(r["n_tok_text"])
                for k in ("nll", "kl_sum"):
                    r[k] = float(r[k]) if r[k] != "" else None
                r["pred"] = int(float(r["pred"])) if r["pred"] != "" else None
                d[r["uid"]] = r
    return d


def mac(model, cfg):
    if not RAW_MAC:
        return from_csv(ITEMS, model, cfg) or None
    p = os.path.join(MAC, f"{model}__{cfg}.jsonl")
    return load([p]) if os.path.exists(p) else None


def kaggle(model, cfg):
    paths = sorted(glob.glob(os.path.join(ROOT, "results", "raw", KAGGLE[model], "results", "w2main", f"{model}__{cfg}__s*.jsonl")))
    return load(paths) if paths else from_csv(REPL_ITEMS, model, cfg)


ITEM_ROWS = []


def rho(rows, uids, a, b):
    ka = sum(rows[u]["kl_sum"] for u in uids[a]); kb = sum(rows[u]["kl_sum"] for u in uids[b])
    ta = sum(rows[u]["n_tok_text"] for u in uids[a]); tb = sum(rows[u]["n_tok_text"] for u in uids[b])
    return math.log(ka / kb) - math.log(ta / tb)


N, L = {}, ["# BF16 reference check (P5)\n"]
for model in KAGGLE:
    R = {c: mac(model, c) for c in ["BF16", "Q8_0"] + QUANTS}
    if any(v is None or len(v) == 0 for v in R.values()):
        L.append(f"{model}: Mac runs incomplete ({ {c: (len(v) if v else 0) for c, v in R.items()} }), skipped\n")
        continue
    uid_all = sorted(R["BF16"])
    if RAW_MAC:
        ITEM_ROWS += [[model, c, R[c][u]] for c in R for u in uid_all]
    assert all(sorted(v) == uid_all for v in R.values()), f"{model}: uid sets differ between Mac configs"
    by_var = {}
    for u in uid_all:
        by_var.setdefault(R["BF16"][u]["variant"], []).append(u)
    M = {"n_items": len(uid_all), "n_passages": len(by_var["eng_Latn"])}
    # P5a: Q8_0 vs Q4_K_M / Q3_K_M divergence from BF16, per variant
    ratio = {}
    for v, us in by_var.items():
        k8 = sum(R["Q8_0"][u]["kl_sum"] for u in us)
        ratio[v] = {q: k8 / sum(R[q][u]["kl_sum"] for u in us) for q in QUANTS}
    M["q8_over_q4_by_variant"] = {v: round(r["Q4_K_M"], 4) for v, r in ratio.items()}
    M["q8_over_q4_max"] = round(max(r["Q4_K_M"] for r in ratio.values()), 4)
    M["q8_over_q4_max_variant"] = max(ratio, key=lambda v: ratio[v]["Q4_K_M"])
    M["q8_over_q3_max"] = round(max(r["Q3_K_M"] for r in ratio.values()), 4)
    M["q8_over_q4_max_pct"] = round(100 * M["q8_over_q4_max"], 1)
    M["q8_over_q3_max_pct"] = round(100 * M["q8_over_q3_max"], 1)
    M["q8_kl_mean_per_token"] = round(sum(R["Q8_0"][u]["kl_sum"] for u in uid_all)
                                      / sum(R["Q8_0"][u]["n_tok_text"] for u in uid_all), 5)
    M["P5a_holds"] = bool(M["q8_over_q4_max"] < 0.10)
    # backend check: Mac (Metal) Q8_0 vs Kaggle (CUDA) Q8_0 on the same items
    K8 = kaggle(model, "Q8_0")
    common = [u for u in uid_all if u in K8]
    M["backend_q8"] = {"n_common": len(common),
                       "max_abs_dnll": round(max(abs(R["Q8_0"][u]["nll"] - K8[u]["nll"]) for u in common), 4),
                       "median_rel_dnll": round(sorted(abs(R["Q8_0"][u]["nll"] - K8[u]["nll"]) / K8[u]["nll"]
                                                       for u in common)[len(common) // 2], 6),
                       "pred_agree": round(sum(R["Q8_0"][u]["pred"] == K8[u]["pred"] for u in common) / len(common), 4)}
    # P5b: per-pair rho, BF16 reference (Mac) vs Q8_0 reference (Kaggle), same passages
    M["rho"] = {}
    worst = 0.0
    for q in QUANTS:
        KQ = kaggle(model, q)
        assert all(u in KQ for u in uid_all), f"{model} {q}: Kaggle runs miss some Mac items"
        rows = {}
        for lang, (a, b) in D.BELEBELE_PAIRS.items():
            rb, rq = rho(R[q], by_var, a, b), rho(KQ, by_var, a, b)
            rows[lang] = {"bf16_ref": round(rb, 3), "q8_ref": round(rq, 3), "diff": round(rb - rq, 3)}
            worst = max(worst, abs(rb - rq))
        mb = sum(rows[x]["bf16_ref"] for x in MAIN_EXCL_SIN) / len(MAIN_EXCL_SIN)
        mq = sum(rows[x]["q8_ref"] for x in MAIN_EXCL_SIN) / len(MAIN_EXCL_SIN)
        M["rho"][q] = {"pairs": rows, "mean_excl_sin_bf16_ref": round(mb, 3), "mean_excl_sin_q8_ref": round(mq, 3)}
    M["rho_max_abs_diff"] = round(worst, 3)
    M["P5b_holds"] = bool(worst <= 0.05)
    N[model] = M

    L.append(f"\n## {model} ({M['n_passages']} passages, {M['n_items']} items)\n")
    L.append(f"P5a: max over variants of KL(BF16->Q8_0)/KL(BF16->Q4_K_M) = {M['q8_over_q4_max']:.4f} "
             f"({M['q8_over_q4_max_variant']}); vs Q3_K_M max {M['q8_over_q3_max']:.4f}. Holds: {M['P5a_holds']}\n")
    L.append("| variant | Q8_0/Q4_K_M | Q8_0/Q3_K_M |\n|---|---|---|")
    for v in sorted(ratio):
        L.append(f"| {v} | {ratio[v]['Q4_K_M']:.4f} | {ratio[v]['Q3_K_M']:.4f} |")
    L.append(f"\nBackend (Mac Metal vs Kaggle CUDA, Q8_0): {json.dumps(M['backend_q8'])}\n")
    L.append(f"P5b: max |rho(BF16 ref) - rho(Q8_0 ref)| = {M['rho_max_abs_diff']:.3f}. Holds: {M['P5b_holds']}\n")
    L.append("| config | pair | rho, BF16 ref | rho, Q8_0 ref | diff |\n|---|---|---|---|---|")
    for q in QUANTS:
        for lang, r in M["rho"][q]["pairs"].items():
            L.append(f"| {q} | {lang} | {r['bf16_ref']:+.3f} | {r['q8_ref']:+.3f} | {r['diff']:+.3f} |")
        L.append(f"| {q} | mean excl. sin, zho | {M['rho'][q]['mean_excl_sin_bf16_ref']:+.3f} | "
                 f"{M['rho'][q]['mean_excl_sin_q8_ref']:+.3f} | |")

if N:
    N["models"] = sorted(m for m in N if m in KAGGLE)
    N["P5a_holds_all"] = all(N[m]["P5a_holds"] for m in N["models"])
    N["P5b_holds_all"] = all(N[m]["P5b_holds"] for m in N["models"])
    N["q8_over_q4_max_pct_all"] = max(N[m]["q8_over_q4_max_pct"] for m in N["models"])
    N["rho_max_abs_diff_all"] = max(N[m]["rho_max_abs_diff"] for m in N["models"])
    L.append(f"\n**Overall ({', '.join(N['models'])}):** P5a {N['P5a_holds_all']} (max {N['q8_over_q4_max_pct_all']}%), "
             f"P5b {N['P5b_holds_all']} (max |diff| {N['rho_max_abs_diff_all']}).")
if RAW_MAC and ITEM_ROWS:
    with io.TextIOWrapper(gzip.GzipFile(ITEMS, "wb", mtime=0), encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        for model, c, r in ITEM_ROWS:
            w.writerow([model, c] + [r.get(k) for k in COLS[2:]])
json.dump(N, open(os.path.join(ROOT, "results", "bf16ref_summary.json"), "w"), indent=1)
open(os.path.join(ROOT, "results", "bf16ref_summary.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
