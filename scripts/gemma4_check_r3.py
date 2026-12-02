"""Review 8: is Gemma-4's very large passage KL real, and does passage KL track answer damage?

For each of the seven models (Belebele, chat-framed runs in results/raw/w2-*/results/w2main) this reports
- reference (Q8_0) NLL per passage token by script (English / native / romanized), and for Dakshina (plain text);
- mean per-token passage KL (top-32) and mean answer-letter KL (KL between the reference's and the quantized
  model's distributions over the four answer letters, renormalized) at Q4_K_M and Q3_K_M;
- the item-level Spearman correlation between per-token passage KL and answer-letter KL, per script.
Output: results/gemma4_check.json, results/gemma4_check.md
  python3 -I scripts/gemma4_check_r3.py
"""
import collections
import glob
import json
import math
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = {"llama31-8b": "w2-llama31", "qwen35-9b": "w2-qwen35", "gemma3-12b": "w2-gemma3", "gemma4-12b": "w2-gemma4",
     "qwen3-8b": "w2-qwen3", "nemo-12b": "w2-nemo", "gemma3-4b": "w2-gemma3-4b"}
CFGS = ["Q4_K_M", "Q3_K_M"]


def load(m, cfg):
    out = {}
    for f in sorted(glob.glob(os.path.join(ROOT, "results", "raw", D[m], "results", "w2main", f"{m}__{cfg}__s*.jsonl"))):
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            out[r["uid"]] = r
    return out


def script(v):
    return "eng" if v == "eng_Latn" else ("rom" if v.endswith("_Latn") else "nat")


def softmax(lp):
    mx = max(lp)
    e = [math.exp(x - mx) for x in lp]
    s = sum(e)
    return [x / s for x in e]


def kl(p, q):
    return sum(a * (math.log(a) - math.log(max(b, 1e-30))) for a, b in zip(p, q) if a > 0)


def rank(v):
    o = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    i = 0
    while i < len(o):
        j = i
        while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]:
            j += 1
        for k in range(i, j + 1):
            r[o[k]] = (i + j) / 2
        i = j + 1
    return r


def spearman(x, y):
    rx, ry = rank(x), rank(y)
    n = len(x)
    mx, my = sum(rx) / n, sum(ry) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    sxx = sum((a - mx) ** 2 for a in rx)
    syy = sum((b - my) ** 2 for b in ry)
    return sxy / math.sqrt(sxx * syy)


res = {}
for m in D:
    ref = load(m, "Q8_0")
    nll = collections.defaultdict(lambda: [0.0, 0])
    for r in ref.values():
        k = (r["src"], script(r["variant"]))
        nll[k][0] += r["nll"]
        nll[k][1] += r["n_tok_text"]
    res[f"{m}|nll_ref"] = {f"{s}|{sc}": v[0] / v[1] for (s, sc), v in nll.items()}
    for cfg in CFGS:
        q = load(m, cfg)
        acc = collections.defaultdict(lambda: {"pkl": [], "akl": [], "tok": 0, "kls": 0.0})
        for uid, rq in q.items():
            if rq["src"] != "belebele" or uid not in ref:
                continue
            rr = ref[uid]
            a = acc[script(rq["variant"])]
            a["pkl"].append(rq["kl_sum"] / rq["n_tok_text"])
            a["akl"].append(kl(softmax(rr["letter_lp"]), softmax(rq["letter_lp"])))
            a["tok"] += rq["n_tok_text"]
            a["kls"] += rq["kl_sum"]
        for sc, a in acc.items():
            res[f"{m}|{cfg}|{sc}"] = {"n": len(a["pkl"]), "passage_kl_per_token": a["kls"] / a["tok"],
                                      "answer_kl_mean": sum(a["akl"]) / len(a["akl"]),
                                      "spearman_passage_vs_answer": spearman(a["pkl"], a["akl"])}
res["uniform_nll_gemma_vocab"] = round(math.log(262144), 2)  # Gemma-3/4 tokenizer vocabulary (262,144 entries)
json.dump(res, open(os.path.join(ROOT, "results", "gemma4_check.json"), "w"), indent=1)

L = ["# Gemma-4 check (review 8)", "",
     "Reference NLL per passage token (Q8_0; Belebele chat-framed, Dakshina plain text):", "",
     "| Model | Bel. eng | Bel. native | Bel. romanized | Dak. native | Dak. romanized |", "|---|---|---|---|---|---|"]
for m in D:
    n = res[f"{m}|nll_ref"]
    L.append(f"| {m} | " + " | ".join(f"{n.get(k, float('nan')):.2f}" for k in
                                      ["belebele|eng", "belebele|nat", "belebele|rom", "dakshina|nat", "dakshina|rom"]) + " |")
L += ["", "Passage KL per token vs answer-letter KL (Belebele):", "",
      "| Model | Config | Script | passage KL/token | answer KL (mean) | Spearman (items) |", "|---|---|---|---|---|---|"]
for m in D:
    for cfg in CFGS:
        for sc in ["eng", "nat", "rom"]:
            v = res[f"{m}|{cfg}|{sc}"]
            L.append(f"| {m} | {cfg} | {sc} | {v['passage_kl_per_token']:.3f} | {v['answer_kl_mean']:.4f} | {v['spearman_passage_vs_answer']:.2f} |")
open(os.path.join(ROOT, "results", "gemma4_check.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
