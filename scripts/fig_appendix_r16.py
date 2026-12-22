"""Appendix figures redrawn at print size (all text at least 7 pt on the page) from committed result files.

kv_arm.pdf             mean per-token KL of KV-cache quantization (results/paper_numbers.json "kv_kl"); dots on a log axis
spec_curve.pdf         specification curve (results/robustness_r3_specs.csv); filled markers where the CI excludes zero
residual_by_config.pdf per-token residual by configuration (results/review_numbers.json, results/surprisal_matched_ci.json,
                       Sinhala points from results/paper_numbers.json "residual"), with a key for the per-model markers
  uv run --with pandas --with matplotlib python -I scripts/fig_appendix_r16.py
The widths below match the \\includegraphics widths in paper/sections/appendix.tex (text width 5.5 in), so fonts print at size.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "paper", "figures")
plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7, "pdf.fonttype": 42, "svg.hashsalt": "0", "axes.spines.top": False, "axes.spines.right": False})
META = {"CreationDate": None, "ModDate": None}
C4 = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # categorical slots 1-4; markers differ too, so colour is never the only cue
MODELS = ["llama31-8b", "qwen35-9b", "gemma3-12b", "gemma4-12b"]
NAME = {"llama31-8b": "Llama-3.1", "qwen35-9b": "Qwen3.5", "gemma3-12b": "Gemma-3", "gemma4-12b": "Gemma-4"}
MARK = {"llama31-8b": "o", "qwen35-9b": "s", "gemma3-12b": "^", "gemma4-12b": "D"}
COLM = dict(zip(MODELS, C4))
PN = json.load(open(os.path.join(ROOT, "results", "paper_numbers.json"), encoding="utf-8"))

# ---- KV cache: dots, one marker per cache setting
fig, ax = plt.subplots(figsize=(4.4, 2.5))
cfgs = [("Q8_0-kvq8_0", "K+V q8_0", "o"), ("Q8_0-kq4_0", "K q4_0", "s"), ("Q8_0-vq4_0", "V q4_0", "^"), ("Q8_0-kvq4_0", "K+V q4_0", "D")]
for j, (c, lab, mk) in enumerate(cfgs):
    xs = [i + (j - 1.5) * 0.16 for i in range(len(MODELS))]
    ax.plot(xs, [PN["kv_kl"][m][c] for m in MODELS], mk, ms=5, color=C4[j], mec="white", mew=0.6, label=lab, ls="none")
ax.set_yscale("log"); ax.set_xticks(range(len(MODELS)))
ax.set_xticklabels([NAME[m] + ("$^\\dagger$" if m == "gemma4-12b" else "") for m in MODELS])
ax.set_xlim(-0.5, len(MODELS) - 0.5); ax.grid(axis="y", color="#e6e6e6", lw=0.5, which="major"); ax.set_axisbelow(True)
ax.set_ylabel("mean per-token KL (nats)")
ax.legend(ncol=4, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), handletextpad=0.2, columnspacing=1.0)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "kv_arm.pdf"), metadata=META); plt.close(fig)

# ---- specification curve: filled where the 95% CI excludes zero
S = pd.read_csv(os.path.join(ROOT, "results", "robustness_r3_specs.csv"))
col = {"Q4_K_M": C4[0], "Q3_K_M": C4[1], "Q2_K": C4[2], "KV q4_0": C4[3]}
fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.4), sharey=True)
for ax, est in zip(axes, ["mean rho (slope 1)", "intercept (free slope)"]):
    x = S[S.estimand == est].sort_values("est", kind="mergesort").reset_index(drop=True)
    for i, r in x.iterrows():
        ax.plot([i, i], [r.lo, r.hi], color=col[r.config], lw=0.6, alpha=0.55)
        sig = bool(r.sig_neg) or bool(r.sig_pos)
        ax.plot(i, r.est, "o", ms=2.4, color=col[r.config], mfc=col[r.config] if sig else "white", mew=0.6)
    ax.axhline(0, color="#191919", lw=0.6)
    ax.set_title({"mean rho (slope 1)": r"mean $\rho$ (slope fixed at 1)", "intercept (free slope)": "intercept (free slope)"}[est])
    ax.set_xlabel("specification (sorted by estimate)"); ax.set_xticks([])
axes[0].set_ylabel("log ratio (native / Latin)")
h = [Line2D([], [], marker="o", ls="none", color=v, ms=4, label=k) for k, v in col.items()]
h.append(Line2D([], [], marker="o", ls="none", color="#666666", mfc="white", ms=4, label="CI includes 0"))
axes[1].legend(handles=h, loc="upper left", frameon=False, handletextpad=0.2, borderaxespad=0.2)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "spec_curve.pdf"), metadata=META); plt.close(fig)

# ---- residual by configuration, with a key for the Sinhala points
RN = json.load(open(os.path.join(ROOT, "results", "review_numbers.json"), encoding="utf-8"))
SM = json.load(open(os.path.join(ROOT, "results", "surprisal_matched_ci.json"), encoding="utf-8"))
CFG = ["Q4_K_M", "Q3_K_M", "Q2_K", "Q8_0-kvq4_0"]
labels = {"Q4_K_M": "Q4_K_M", "Q3_K_M": "Q3_K_M", "Q2_K": "Q2_K", "Q8_0-kvq4_0": "KV q4_0"}
fig, ax = plt.subplots(figsize=(4.4, 2.7))
for i, c in enumerate(CFG):
    rr = RN["rho"][f"{c}|excl. Sinhala"]
    ax.errorbar(i - 0.14, rr["mean"], yerr=[[rr["mean"] - rr["lo"]], [rr["hi"] - rr["mean"]]], fmt="o", ms=4, color="#191919", capsize=2.5, lw=0.9)
    if f"{c}|excl. Sinhala" in SM:
        sm = SM[f"{c}|excl. Sinhala"]
        ax.errorbar(i + 0.02, sm["matched"], yerr=[[sm["matched"] - sm["lo"]], [sm["hi"] - sm["matched"]]], fmt="s", ms=3.6,
                    color="#8c8c8c", capsize=2.5, lw=0.9)
    for k, v in PN["residual"][c]["sinhala"].items():
        m, src = k.split("/")
        ax.plot(i + 0.2 + (0.05 if src == "dakshina" else 0), v, MARK[m], ms=4, color=COLM[m], mfc=COLM[m] if src == "belebele" else "white", mew=0.8)
ax.axhline(0, color="#8c8c8c", lw=0.7, ls="--")
ax.set_xticks(range(len(CFG))); ax.set_xticklabels([labels[c] for c in CFG]); ax.set_xlim(-0.5, len(CFG) - 0.4)
ax.set_ylabel(r"$\rho$ = ln(KL ratio / token ratio)")
h = [Line2D([], [], marker="o", color="#191919", ls="none", ms=4, label="raw, excl. Sinhala"),
     Line2D([], [], marker="s", color="#8c8c8c", ls="none", ms=3.6, label="surprisal-matched")]
h += [Line2D([], [], marker=MARK[m], color=COLM[m], ls="none", ms=4, label=f"Sinhala, {NAME[m]}") for m in MODELS]
ax.legend(handles=h, frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5), handletextpad=0.2)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "residual_by_config.pdf"), metadata=META); plt.close(fig)
print("wrote kv_arm.pdf, spec_curve.pdf, residual_by_config.pdf")
