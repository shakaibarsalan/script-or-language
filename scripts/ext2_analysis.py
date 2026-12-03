"""Second extension (runs 6-8, EXTENSION-25NOV.md): analyses for predictions P6-P9, with the paper's definitions.

Run 6 (six more Dakshina languages, 7 models): slope and residual rho with language-cluster bootstrap, for the new
  points and for all points of the 7 models (14 languages); per-model and per-language rho on the new languages.
Run 7 (full-vocabulary KL, Llama-3.1 + Gemma-3-12B, 200 passages x 15 variants): top-32 / full KL per variant,
  per-pair rho with both metrics, reference tail mass, and the check that the top-32 KL reproduces the week-2 values.
Run 8 (script-matched imatrix, Llama-3.1 + Gemma-3-12B): per-cell KL against the plain and the English-imatrix quants,
  rho with each, and the check that the Q8_0 rerun reproduces the reference.
The week-2 / replication rows come from results/replication_items.csv.gz. With the raw runs present the script writes
the per-item files results/ext2_items_{dak2,fullkl,imatx}.csv.gz; without them (the released copy) it reads those.
Writes results/ext2.md and results/ext2_numbers.json; parts whose data are missing are skipped.
  uv run --with numpy --with pandas --with statsmodels python -I scripts/ext2_analysis.py
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.stdout.reconfigure(encoding="utf-8")
import analyze_main as A  # noqa: E402
import replication as R  # noqa: E402
from sol import data as D  # noqa: E402

RAW = os.path.join(ROOT, "results", "raw")
NEW_LANGS = list(D.DAKSHINA_LANGS_EXT)
R.LANG.update({"gu": "gujarati", "kn": "kannada", "ml": "malayalam", "mr": "marathi", "ta": "tamil", "te": "telugu"})
D.DAKSHINA_LANGS = {**D.DAKSHINA_LANGS, **D.DAKSHINA_LANGS_EXT}  # pair_table reads it at call time
CFGS = ["Q4_K_M", "Q3_K_M", "Q2_K", "Q8_0-kvq4_0"]
MAIN_EXCL_SIN = ["urd", "hin", "ben", "npi", "arb"]
GZ = {"method": "gzip", "mtime": 0}


def base_items():
    df = pd.read_csv(os.path.join(ROOT, "results", "replication_items.csv.gz"), dtype={"key": str})
    df["uid"] = df.src + "|" + df.variant + "|" + df.key
    return df


def raw_or_file(pattern, name, cols, only=None):
    """Rows from the raw run folders (and write the per-item file), else from the per-item file.
    only: run-folder names to keep (later runs reuse the fullkl-<model> folder names but are analysed by their own scripts)."""
    path = os.path.join(ROOT, "results", f"ext2_items_{name}.csv.gz")
    dirs = sorted(glob.glob(os.path.join(RAW, pattern)))
    if only is not None:
        dirs = [d for d in dirs if os.path.relpath(d, RAW).split(os.sep)[0] in only]
    if dirs:
        rows = []
        for d in dirs:
            for f in sorted(glob.glob(os.path.join(d, "*.jsonl"))):
                model, cfg = os.path.basename(f)[:-6].split("__")[:2]
                for line in open(f, encoding="utf-8"):
                    r = json.loads(line)
                    r["model"], r["config"] = model, cfg
                    rows.append(r)
        df = pd.DataFrame(rows)
        if "skipped" in df:
            df = df[df.skipped.isna()]
        for c in cols:  # Dakshina / FLORES rows carry no answer prediction
            if c not in df:
                df[c] = np.nan
        df = df.drop_duplicates(["model", "config", "uid"]).sort_values(["model", "config", "uid"])
        df[cols].to_csv(path, index=False, compression=GZ, float_format="%.7g")
    elif os.path.exists(path):
        df = pd.read_csv(path, dtype={"key": str})
        df["uid"] = df.src + "|" + df.variant + "|" + df.key
    else:
        return None
    return df.reset_index(drop=True)


def fmt(s):
    return (f"{s['slope']:.2f} [{s['slope_ci'][0]:.2f}, {s['slope_ci'][1]:.2f}] | {s['rho_excl_sinhala']:+.2f} "
            f"[{s['rho_ci'][0]:+.2f}, {s['rho_ci'][1]:+.2f}] | x{s['factor']:.2f}")


def run6(base, N, L):
    cols = ["model", "config", "src", "variant", "key", "answer", "n_tok_text", "nll", "kl_sum", "kl_mean", "pred"]
    new = raw_or_file("dak2/results/dak2", "dak2", cols)
    if new is None:
        return
    new["pred"] = np.nan
    models = sorted(new.model.unique())
    df = pd.concat([base[base.config.isin(["Q8_0"] + CFGS)], new[cols + ["uid"]]], ignore_index=True)
    df["letter_lp"] = None
    t = A.pair_table(df)
    P = R.points(t)
    P = P[P.model.isin(models)]
    M = {"models": models, "n_new_items_per_config": int((new.config == "Q8_0").sum()),
         "languages_all": int(P.language.nunique()), "languages_excl_sinhala": int(P[P.language != "sinhala"].language.nunique())}
    L.append("## Run 6: six more Dakshina languages (" + ", ".join(NEW_LANGS) + f"), {len(models)} models\n")
    L.append("| set | config | points | slope [95% CI] | mean rho excl. Sinhala [95% CI] | factor |\n|---|---|---|---|---|---|")
    for name, sub in [("new", P[P.lang.isin(NEW_LANGS)]), ("all", P), ("old", P[~P.lang.isin(NEW_LANGS)])]:
        for cfg in CFGS:
            s = R.stats(sub, cfg)
            if s is None:
                continue
            M.setdefault(name, {})[cfg] = s
            L.append(f"| {name} | {cfg} | {s['n']} | {fmt(s)} |")
    M["P6_holds"] = all(M[g][c]["slope_ci"][0] <= 1 <= M[g][c]["slope_ci"][1] for g in ("new", "all") for c in ["Q4_K_M", "Q3_K_M", "Q8_0-kvq4_0"])
    M["P7_holds"] = all(M["new"][c]["rho_excl_sinhala"] < 0 for c in ["Q4_K_M", "Q8_0-kvq4_0"])
    M["all_rho_ci_excludes_zero"] = {c: bool(M["all"][c]["rho_ci"][1] < 0 or M["all"][c]["rho_ci"][0] > 0) for c in CFGS}
    nw = P[P.lang.isin(NEW_LANGS)]
    M["rho_new_by_model"] = {c: {m: round(float(x.rho.mean()), 2) for m, x in nw[nw.config == c].groupby("model")} for c in ["Q4_K_M", "Q3_K_M", "Q8_0-kvq4_0"]}
    M["rho_new_by_language"] = {c: {l: round(float(x.rho.mean()), 2) for l, x in nw[nw.config == c].groupby("language")} for c in ["Q4_K_M", "Q3_K_M", "Q8_0-kvq4_0"]}
    tr = new[new.config == "Q8_0"].groupby(["model", "variant"]).n_tok_text.sum()
    M["tok_ratio_native_over_roman"] = {m: {l: round(float(tr[(m, a)] / tr[(m, b)]), 2) for l, (a, b) in D.DAKSHINA_LANGS_EXT.items()} for m in models}
    M["P6_holds"], M["P7_holds"] = bool(M["P6_holds"]), bool(M["P7_holds"])
    L.append(f"\nP6 (slope CI includes 1, new and all, Q4/Q3/KV q4_0): {M['P6_holds']}. P7 (new-language rho < 0 at Q4_K_M and KV q4_0): {M['P7_holds']}.")
    L.append(f"All-languages rho CI excludes zero: {json.dumps(M['all_rho_ci_excludes_zero'])}")
    L.append("\nrho on the new languages by model: " + json.dumps(M["rho_new_by_model"]))
    L.append("\nrho on the new languages by language (mean over models): " + json.dumps(M["rho_new_by_language"]))
    L.append("\nToken ratio native/romanized (Q8_0, new languages): " + json.dumps(M["tok_ratio_native_over_roman"]) + "\n")
    N["run6"] = M


def rho_pairs(g, col):
    s = g.groupby("variant").agg(kl=(col, "sum"), n=("n_tok_text", "sum"))
    return {l: float(np.log(s.kl[a] / s.kl[b]) - np.log(s.n[a] / s.n[b])) for l, (a, b) in D.BELEBELE_PAIRS.items()}


def run7(base, N, L):
    cols = ["model", "config", "src", "variant", "key", "n_tok_text", "nll_ref", "nll", "kl_top32_sum", "kl_full_sum",
            "ref_tail_mass_sum", "top1_agree"]
    fk = raw_or_file("fullkl-*/results/fullkl", "fullkl", cols,
                    only=("fullkl-llama31", "fullkl-gemma3", "fullkl-qwen35"))  # runs 7 and 9 only; run 11 and Gemma-4 have their own scripts
    if fk is None:
        return
    M = {}
    L.append("## Run 7: full-vocabulary KL (200 kill-test passages x 15 variants)\n")
    b = base.set_index(["model", "config", "uid"])
    worst_ratio, worst_diff = 1.0, 0.0
    for (m, c), g in fk.groupby(["model", "config"]):
        ref = b.loc[(m, c)].reindex(g.uid)
        rel = (g.kl_top32_sum.values - ref.kl_sum.values) / ref.kl_sum.values
        x = {"n_items": int(len(g)), "n_passages": int(g.key.nunique()),
             "check_top32_vs_week2": {"median_abs_rel": round(float(np.median(np.abs(rel))), 6), "max_abs_rel": round(float(np.max(np.abs(rel))), 4),
                                      "same_tokens": bool((g.n_tok_text.values == ref.n_tok_text.values).all())},
             "full_ge_top32_all_items": bool((g.kl_full_sum >= g.kl_top32_sum * (1 - 1e-3) - 1e-6).all())}
        s = g.groupby("variant").agg(k32=("kl_top32_sum", "sum"), kf=("kl_full_sum", "sum"), tm=("ref_tail_mass_sum", "sum"), n=("n_tok_text", "sum"))
        ratio = s.k32 / s.kf
        x["top32_over_full_by_variant"] = {v: round(float(r), 3) for v, r in ratio.items()}
        x["top32_over_full_min"] = round(float(ratio.min()), 3); x["top32_over_full_min_variant"] = str(ratio.idxmin())
        x["top32_over_full_max"] = round(float(ratio.max()), 3)
        x["tail_mass_per_token_by_variant"] = {v: round(float(t), 4) for v, t in (s.tm / s.n).items()}
        nat = [a for a, _ in D.BELEBELE_PAIRS.values()]; rom = [r_ for _, r_ in D.BELEBELE_PAIRS.values()]
        x["tail_mass_mean_first_vs_second"] = [round(float((s.tm / s.n)[nat].mean()), 4), round(float((s.tm / s.n)[rom].mean()), 4)]
        r32, rf = rho_pairs(g, "kl_top32_sum"), rho_pairs(g, "kl_full_sum")
        x["rho"] = {l: {"top32": round(r32[l], 3), "full": round(rf[l], 3), "diff": round(rf[l] - r32[l], 3)} for l in r32}
        x["rho_mean_excl_sin"] = {"top32": round(float(np.mean([r32[l] for l in MAIN_EXCL_SIN])), 3),
                                  "full": round(float(np.mean([rf[l] for l in MAIN_EXCL_SIN])), 3)}
        x["rho_max_abs_diff"] = round(float(max(abs(rf[l] - r32[l]) for l in r32)), 3)
        worst_ratio = min(worst_ratio, float(ratio.min())); worst_diff = max(worst_diff, x["rho_max_abs_diff"])
        M[f"{m}|{c}"] = x
        L.append(f"### {m} {c}: top-32/full KL {x['top32_over_full_min']:.3f}-{x['top32_over_full_max']:.3f} by variant "
                 f"(min {x['top32_over_full_min_variant']}); rho max |full - top32| {x['rho_max_abs_diff']:.3f}; "
                 f"mean rho excl. Sinhala {x['rho_mean_excl_sin']['top32']:+.3f} (top-32) vs {x['rho_mean_excl_sin']['full']:+.3f} (full); "
                 f"tail mass/token first vs second script {x['tail_mass_mean_first_vs_second']}; check vs week-2 {json.dumps(x['check_top32_vs_week2'])}\n")
        L.append("| pair | rho top-32 | rho full | diff |\n|---|---|---|---|")
        for l, r in x["rho"].items():
            L.append(f"| {l} | {r['top32']:+.3f} | {r['full']:+.3f} | {r['diff']:+.3f} |")
        L.append("")
    M["top32_over_full_min_all"] = round(worst_ratio, 3)
    M["top32_over_full_min_all_pct"] = round(100 * worst_ratio)
    M["rho_max_abs_diff_all"] = round(worst_diff, 3)
    M["P8a_holds"] = bool(worst_ratio >= 0.8)
    M["P8b_holds"] = bool(worst_diff <= 0.05 and all(np.sign(v["rho_mean_excl_sin"]["full"]) == np.sign(v["rho_mean_excl_sin"]["top32"])
                                                       for k, v in M.items() if "|" in k))
    L.append(f"P8a (top-32 >= 80% of full KL everywhere): {M['P8a_holds']} (min {M['top32_over_full_min_all']}). "
             f"P8b (rho within 0.05, sign kept): {M['P8b_holds']} (max |diff| {M['rho_max_abs_diff_all']}).\n")
    N["run7"] = M


def run8(base, N, L):
    cols = ["model", "config", "src", "variant", "key", "answer", "n_tok_text", "nll", "kl_sum", "kl_mean", "pred"]
    ix = raw_or_file("imatx-*/results/w2imatx", "imatx", cols)
    if ix is None:
        return
    models = sorted(ix.model.unique())
    M = {"models": models}
    L.append("## Run 8: script-matched importance matrix (" + ", ".join(models) + ")\n")
    b = base[base.model.isin(models)]
    q8 = ix[ix.config == "Q8_0"].set_index(["model", "uid"])
    ref = b[b.config == "Q8_0"].set_index(["model", "uid"]).reindex(q8.index)
    # the reference file stores NLL to 7 significant digits, so compare at that precision (raw differences are all within it)
    nll7 = q8.nll.map(lambda v: float(f"{v:.7g}"))
    M["check_q8_rerun"] = {"n": int(len(q8)), "max_abs_dnll": round(float((nll7 - ref.nll).abs().max()), 6),
                           "pred_agree": round(float((q8.pred.fillna(-1) == ref.pred.fillna(-1)).mean()), 4)}
    df = pd.concat([b[b.config.isin(["Q8_0", "Q4_K_M", "Q3_K_M", "Q4_K_M-imat", "Q3_K_M-imat"])], ix[ix.config != "Q8_0"]], ignore_index=True)
    cells = df[(df.config != "Q8_0") & df.src.isin(["belebele", "dakshina"])].copy()
    cells["base"] = cells.config.str.replace(r"-imatx?$", "", regex=True)
    cells["kind"] = np.select([cells.config.str.endswith("-imatx"), cells.config.str.endswith("-imat")], ["imatx", "imat"], "plain")
    c = cells.groupby(["model", "base", "src", "variant", "kind"]).kl_mean.mean().unstack("kind").dropna()
    c["vs_plain"] = c.imatx / c.plain; c["vs_en"] = c.imatx / c.imat
    M["cells"] = {"n_cells": int(len(c)), "n_lower_than_plain": int((c.vs_plain < 1).sum()),
                  "exceptions_vs_plain": {"|".join(k): round(float(v), 3) for k, v in c.vs_plain[c.vs_plain >= 1].items()},
                  "median_vs_plain_by_model_config": {f"{m}|{q}": round(float(v), 3) for (m, q), v in c.groupby(["model", "base"]).vs_plain.median().items()}}
    M["P9a_holds"] = bool(M["cells"]["n_lower_than_plain"] == M["cells"]["n_cells"])
    keep = c.reset_index()
    keep = keep[~keep.variant.isin(["eng_Latn", "zho_Hans", "zho_Hant"])]
    keep["script_kind"] = np.where(keep.variant.str.endswith("_Latn"), "romanized", "native")
    vs = keep.groupby(["model", "base"]).vs_en.mean()
    M["mean_vs_english_imat_excl_eng_zho"] = {f"{m}|{q}": round(float(v), 3) for (m, q), v in vs.items()}
    M["mean_vs_english_imat_by_script"] = {f"{m}|{q}|{k}": round(float(v), 3) for (m, q, k), v in keep.groupby(["model", "base", "script_kind"]).vs_en.mean().items()}
    eng = c.reset_index(); eng = eng[eng.variant == "eng_Latn"]
    M["english_vs_english_imat"] = {f"{r.model}|{r.base}": round(float(r.vs_en), 3) for r in eng.itertuples()}
    M["P9b_holds"] = bool((vs < 1).all())
    df["letter_lp"] = None
    P = R.points(A.pair_table(df))
    for cfg in ["Q4_K_M", "Q3_K_M", "Q4_K_M-imat", "Q3_K_M-imat", "Q4_K_M-imatx", "Q3_K_M-imatx"]:
        s = R.stats(P, cfg)
        if s:
            M.setdefault("rho", {})[cfg] = s
    for m in models:
        for cfg in ["Q4_K_M", "Q3_K_M", "Q4_K_M-imat", "Q3_K_M-imat", "Q4_K_M-imatx", "Q3_K_M-imatx"]:
            s = R.stats(P[P.model == m], cfg)
            if s:
                M.setdefault("rho_by_model", {}).setdefault(m, {})[cfg] = s
    M["P9c_holds"] = bool(M["rho"]["Q4_K_M-imatx"]["rho_excl_sinhala"] < 0)
    L.append(f"Q8_0 rerun vs reference: {json.dumps(M['check_q8_rerun'])}")
    L.append(f"\nP9a (lower than plain in every cell): {M['P9a_holds']} ({M['cells']['n_lower_than_plain']} of {M['cells']['n_cells']}); "
             f"exceptions {json.dumps(M['cells']['exceptions_vs_plain'])}; medians {json.dumps(M['cells']['median_vs_plain_by_model_config'])}")
    L.append(f"\nP9b (mean KL ratio script-matched / English imatrix < 1, non-English variants): {M['P9b_holds']} {json.dumps(M['mean_vs_english_imat_excl_eng_zho'])}; "
             f"by script {json.dumps(M['mean_vs_english_imat_by_script'])}; English {json.dumps(M['english_vs_english_imat'])}")
    L.append("\n| config | points | slope [95% CI] | mean rho excl. Sinhala [95% CI] | factor |\n|---|---|---|---|---|")
    for cfg, s in M["rho"].items():
        L.append(f"| {cfg} | {s['n']} | {fmt(s)} |")
    L.append(f"\nP9c (rho stays negative at Q4_K_M): {M['P9c_holds']}\n")
    L.append("Per model (exploratory):\n\n| model | config | points | slope [95% CI] | mean rho excl. Sinhala [95% CI] | factor |\n|---|---|---|---|---|---|")
    for m, d in M.get("rho_by_model", {}).items():
        for cfg, s in d.items():
            L.append(f"| {m} | {cfg} | {s['n']} | {fmt(s)} |")
    L.append("")
    N["run8"] = M


def main():
    base = base_items()
    N, L = {}, ["# Second extension, runs 6-8 (auto-generated by scripts/ext2_analysis.py)\n"]
    for f in (run6, run7, run8):
        f(base, N, L)
    open(os.path.join(ROOT, "results", "ext2.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump(N, open(os.path.join(ROOT, "results", "ext2_numbers.json"), "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
