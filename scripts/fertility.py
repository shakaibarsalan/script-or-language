"""Tokens per Belebele passage, per variant and tokenizer (unique passages, aligned by link)."""
import json, sys, glob, os, statistics
from tokenizers import Tokenizer
sys.stdout.reconfigure(encoding="utf-8")
root = sys.argv[1]
toks = {n: Tokenizer.from_file(os.path.join(root, "tok", n + ".json")) for n in ["qwen3", "llama31", "gemma3", "gemma4", "qwen35"]}
variants = ["eng_Latn","urd_Arab","urd_Latn","hin_Deva","hin_Latn","ben_Beng","ben_Latn","npi_Deva","npi_Latn","sin_Sinh","sin_Latn","arb_Arab","arb_Latn","zho_Hans","zho_Hant","snd_Arab","pan_Guru"]
passages = {}
for v in variants:
    d = {}
    for l in open(os.path.join(root, "raw", "belebele", v + ".jsonl"), encoding="utf-8"):
        r = json.loads(l); d[r["link"]] = r["flores_passage"]
    passages[v] = d
links = sorted(passages["eng_Latn"])
rows = []
eng = {n: sum(len(t.encode(passages["eng_Latn"][k], add_special_tokens=False).ids) for k in links) for n, t in toks.items()}
print(f"{'variant':10s} {'chars':>8s} " + " ".join(f"{n+'_tok':>12s} {n+'_xEN':>8s}" for n in toks))
out = {}
for v in variants:
    chars = sum(len(passages[v][k]) for k in links)
    line = f"{v:10s} {chars:8d} "
    out[v] = {"chars": chars}
    for n, t in toks.items():
        nt = sum(len(t.encode(passages[v][k], add_special_tokens=False).ids) for k in links)
        out[v][n] = nt
        line += f"{nt:12d} {nt/eng[n]:8.2f} "
    print(line)
json.dump(out, open(os.path.join(root, "..", "results", "fertility_belebele.json"), "w"), indent=1)
