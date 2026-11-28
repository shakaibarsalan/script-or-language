"""Evaluation data for 'Script or Language?'.

Same code runs locally (prep, fertility) and inside Kaggle kernels (it is pasted
into the generated kernel script), so it only uses the standard library.

Item = one text to score in one script variant. Belebele items carry a
multiple-choice question; FLORES items are plain parallel sentences.
Items are aligned across variants by `key` (Belebele: link#question_number,
FLORES: devtest line index), never by row order (Belebele rows are shuffled
differently per variant).
"""
import json
import os
import random
import tarfile
import urllib.request

BELEBELE_URL = "https://huggingface.co/datasets/facebook/belebele/resolve/main/data/{v}.jsonl"
FLORES200_URL = "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz"

# Natural same-language two-script pairs (native, romanized/other).
BELEBELE_PAIRS = {
    "urd": ("urd_Arab", "urd_Latn"),
    "hin": ("hin_Deva", "hin_Latn"),
    "ben": ("ben_Beng", "ben_Latn"),
    "npi": ("npi_Deva", "npi_Latn"),
    "sin": ("sin_Sinh", "sin_Latn"),
    "arb": ("arb_Arab", "arb_Latn"),
    "zho": ("zho_Hans", "zho_Hant"),
}
BELEBELE_VARIANTS = ["eng_Latn"] + [v for p in BELEBELE_PAIRS.values() for v in p]

FLORES_PAIRS = {
    "ace": ("ace_Arab", "ace_Latn"),
    "bjn": ("bjn_Arab", "bjn_Latn"),
    "kas": ("kas_Arab", "kas_Deva"),
    "knc": ("knc_Arab", "knc_Latn"),
    "min": ("min_Arab", "min_Latn"),
    "taq": ("taq_Tfng", "taq_Latn"),
    "arb": ("arb_Arab", "arb_Latn"),
}
FLORES_VARIANTS = [v for p in FLORES_PAIRS.values() for v in p]

INSTRUCTION = ("Read the passage and answer the question. "
               "Reply with the letter of the correct option only.")

# Chat framing per model family. The passage sits between prefix and suffix so
# that its token span is known exactly.
CHAT = {
    "llama3": {
        "prefix": "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n{instr}\n\nPassage:\n",
        "suffix": "\n\nQuestion: {q}\nA. {a1}\nB. {a2}\nC. {a3}\nD. {a4}<|eot_id|>"
                  "<|start_header_id|>assistant<|end_header_id|>\n\nAnswer:",
        "plain_prefix": "<|begin_of_text|>",
    },
    "gemma3": {
        "prefix": "<bos><start_of_turn>user\n{instr}\n\nPassage:\n",
        "suffix": "\n\nQuestion: {q}\nA. {a1}\nB. {a2}\nC. {a3}\nD. {a4}<end_of_turn>\n"
                  "<start_of_turn>model\nAnswer:",
        "plain_prefix": "<bos>",
    },
    "gemma4": {
        "prefix": "<bos><|turn>user\n{instr}\n\nPassage:\n",
        "suffix": "\n\nQuestion: {q}\nA. {a1}\nB. {a2}\nC. {a3}\nD. {a4}<turn|>\n"
                  "<|turn>model\n<|channel>thought\n<channel|>Answer:",
        "plain_prefix": "<bos>",
    },
    "qwen3": {
        "prefix": "<|im_start|>user\n{instr}\n\nPassage:\n",
        "suffix": "\n\nQuestion: {q}\nA. {a1}\nB. {a2}\nC. {a3}\nD. {a4}<|im_end|>\n"
                  "<|im_start|>assistant\n<think>\n\n</think>\n\nAnswer:",
        "plain_prefix": "<|endoftext|>",  # Qwen has no BOS; its document separator plays that role
    },
}


CHAT["qwen35"] = CHAT["qwen3"]  # Qwen3.5 uses the same chat format (checked from its chat_template.jinja)
# Mistral-Nemo-Instruct-2407 (Tekken tokenizer): "<s>[INST]{user}[/INST]{assistant}" with no spaces
# (checked from its tokenizer_config.json chat_template, 25 Nov 2026).
CHAT["mistral"] = {
    "prefix": "<s>[INST]{instr}\n\nPassage:\n",
    "suffix": "\n\nQuestion: {q}\nA. {a1}\nB. {a2}\nC. {a3}\nD. {a4}[/INST]Answer:",
    "plain_prefix": "<s>",
}

# Dakshina (Roy et al. 2021): native-script Wikipedia sentences with HUMAN romanizations.
DAKSHINA_URL = "https://storage.googleapis.com/gresearch/dakshina/dakshina_dataset_v1.0.tar"
DAKSHINA_LANGS = {"ur": ("urd_Arab", "urd_Latn"), "sd": ("snd_Arab", "snd_Latn"), "pa": ("pan_Guru", "pan_Latn"),
                  "hi": ("hin_Deva", "hin_Latn"), "bn": ("ben_Beng", "ben_Latn"), "si": ("sin_Sinh", "sin_Latn")}
# Second extension (28 Nov, run 6 in EXTENSION-25NOV.md): six more Dakshina languages, kept apart so that the
# paper's main analyses (which iterate DAKSHINA_LANGS) are unchanged.
DAKSHINA_LANGS_EXT = {"gu": ("guj_Gujr", "guj_Latn"), "kn": ("kan_Knda", "kan_Latn"), "ml": ("mal_Mlym", "mal_Latn"),
                      "mr": ("mar_Deva", "mar_Latn"), "ta": ("tam_Taml", "tam_Latn"), "te": ("tel_Telu", "tel_Latn")}


def fetch(url, path):
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        urllib.request.urlretrieve(url, path)
    return path


def load_belebele(root, variants=BELEBELE_VARIANTS, download=True):
    """{variant: {key: record}} with key = link#question_number."""
    out = {}
    for v in variants:
        p = os.path.join(root, "belebele", v + ".jsonl")
        if download:
            fetch(BELEBELE_URL.format(v=v), p)
        d = {}
        with open(p, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    d[f"{r['link']}#{r['question_number']}"] = r
        out[v] = d
    return out


def load_flores200(root, variants=FLORES_VARIANTS, split="devtest", download=True):
    """{variant: [sentence, ...]} from the original (ungated) FLORES-200 tarball."""
    base = os.path.join(root, "flores200")
    d = os.path.join(base, "flores200_dataset", split)
    if not os.path.isdir(d):
        tgz = os.path.join(base, "flores200_dataset.tar.gz")
        if download:
            fetch(FLORES200_URL, tgz)
        with tarfile.open(tgz) as t:
            t.extractall(base)
    out = {}
    for v in variants:
        with open(os.path.join(d, f"{v}.{split}"), encoding="utf-8") as f:
            out[v] = [l.rstrip("\n") for l in f]
    return out


def select_killtest(bele, flores, n_bele=200, n_flores=200, seed=0):
    """Deterministic subset: n_bele questions from distinct passages (question 1
    of each sampled passage) and n_flores FLORES devtest line indices."""
    eng = bele["eng_Latn"]
    links = sorted({r["link"] for r in eng.values()})
    rng = random.Random(seed)
    chosen = sorted(rng.sample(links, n_bele))
    bkeys = [f"{l}#1" for l in chosen]
    assert all(k in eng for k in bkeys)
    n_lines = len(next(iter(flores.values())))
    fidx = sorted(random.Random(seed + 1).sample(range(n_lines), n_flores))
    return {"belebele_keys": bkeys, "flores_idx": fidx}


def build_items(bele, flores, sel, family):
    """List of dicts with prefix/text/suffix strings ready for scoring."""
    chat = CHAT[family]
    items = []
    for v in BELEBELE_VARIANTS:
        for k in sel["belebele_keys"]:
            r = bele[v][k]
            items.append({
                "src": "belebele", "variant": v, "key": k,
                "prefix": chat["prefix"].format(instr=INSTRUCTION),
                "text": r["flores_passage"],
                "suffix": chat["suffix"].format(q=r["question"], a1=r["mc_answer1"], a2=r["mc_answer2"],
                                                a3=r["mc_answer3"], a4=r["mc_answer4"]),
                "answer": int(r["correct_answer_num"]),
            })
    for v in FLORES_VARIANTS:
        for i in sel["flores_idx"]:
            items.append({
                "src": "flores", "variant": v, "key": str(i),
                "prefix": chat["plain_prefix"], "text": flores[v][i], "suffix": "", "answer": 0,
            })
    return items


def select_all_passages(bele):
    """Week-2 selection: the lowest-numbered question of every one of the 488 Belebele passages
    (a few passages have no question 1)."""
    first = {}
    for r in bele["eng_Latn"].values():
        q = int(r["question_number"])
        if r["link"] not in first or q < first[r["link"]]:
            first[r["link"]] = q
    return [f"{l}#{first[l]}" for l in sorted(first)]


def build_dakshina_items(dak, family):
    """dak: {lang: [{"idx", "native", "roman"}]} (made by the sol-dakshina-prep kernel)."""
    pre = CHAT[family]["plain_prefix"]
    items = []
    for lang, rows in dak.items():
        nat_v, rom_v = {**DAKSHINA_LANGS, **DAKSHINA_LANGS_EXT}[lang]
        for r in rows:
            items.append({"src": "dakshina", "variant": nat_v, "key": str(r["idx"]), "prefix": pre,
                          "text": r["native"], "suffix": "", "answer": 0})
            items.append({"src": "dakshina", "variant": rom_v, "key": str(r["idx"]), "prefix": pre,
                          "text": r["roman"], "suffix": "", "answer": 0})
    return items


def script_of(variant):
    return variant.split("_")[1]


def lang_of(variant):
    return variant.split("_")[0]
