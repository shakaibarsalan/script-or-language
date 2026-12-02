"""Figure 1 (review rounds 11 and 13): native/romanized KL ratio vs token ratio at Q4_K_M, one panel per model.

Reads results/robustness_r3_points.csv (top-32 KL; one point per model, language and dataset; written by
robustness_r3.py). The six models that pass the passage-KL validity rule (Gemma-4 is not drawn). Per panel: dashed slope-1 line through the origin (the per-model
least-squares fit is recorded in the json but not drawn). Writes paper/figures/crossover_panels.pdf and
results/fig_crossover_r11.json.
  uv run --with numpy --with pandas --with matplotlib python -I scripts/fig_crossover_r11.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = pd.read_csv(os.path.join(ROOT, "results", "robustness_r3_points.csv"))
P = P[(P.config == "Q4_K_M") & (P.model != "gemma4-12b")].copy()  # round 13: Q4_K_M (headline config), six valid models
P["lx"], P["ly"] = P.x, P.y  # round 14: natural log, as in every estimate
ORDER = ["llama31-8b", "qwen3-8b", "qwen35-9b", "nemo-12b", "gemma3-12b", "gemma3-4b"]
NAME = {"llama31-8b": "Llama-3.1-8B", "qwen3-8b": "Qwen3-8B", "qwen35-9b": "Qwen3.5-9B", "nemo-12b": "Mistral-Nemo-12B",
        "gemma3-12b": "Gemma-3-12B", "gemma3-4b": "Gemma-3-4B", "gemma4-12b": "Gemma-4-12B (excluded)"}
plt.rcParams.update({"font.size": 7.5})
fig, axs = plt.subplots(2, 4, figsize=(7.0, 3.3), sharex=True, sharey=True)
lo = float(np.floor(min(P.lx.min(), P.ly.min()) * 2) / 2) - 0.25
hi = float(np.ceil(max(P.lx.max(), P.ly.max()) * 2) / 2) + 0.25
N = {}
for ax, m in zip(axs.flat, ORDER):
    z = P[P.model == m]; col = "0.55" if m == "gemma4-12b" else "C0"
    for src, fill in [("belebele", True), ("dakshina", False)]:
        w = z[z.src == src]
        ax.scatter(w.lx, w.ly, s=14, facecolors=col if fill else "none", edgecolors=col, linewidths=0.8)
    xy = z[["lx", "ly"]].values
    for k, r in enumerate(z.itertuples()):  # label only points with no neighbour within 0.45 log2 units (readability)
        dmin = np.sort(np.hypot(*(xy - xy[k]).T))[1]
        if dmin > 0.45:
            ax.annotate(r.lang, (r.lx, r.ly), fontsize=5.6, xytext=(2, 1.5), textcoords="offset points", color="0.2",
                        style="normal" if r.src == "belebele" else "italic")
    ax.plot([lo, hi], [lo, hi], color="grey", lw=0.7, ls="--")
    b, a = np.polyfit(z.lx, z.ly, 1)  # recorded only; not drawn (across languages within a model, not the paper's estimand)
    ax.axhline(0, color="0.85", lw=0.5); ax.axvline(0, color="0.85", lw=0.5)
    ax.set_title(NAME[m], fontsize=6.5)
    N[m] = {"slope": round(float(b), 2), "intercept_log2": round(float(a), 2), "n": int(len(z))}
axs.flat[-2].axis("off"); ax = axs.flat[-1]; ax.axis("off")
ax.scatter([], [], s=14, color="C0", label="Belebele"); ax.scatter([], [], s=14, facecolors="none", edgecolors="C0", label="Dakshina (italic labels)\nlabels: isolated points only")
ax.plot([], [], color="grey", ls="--", lw=0.7, label="slope 1 (KL ratio = token ratio)");
ax.legend(loc="center", frameon=False, fontsize=6)
ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
for a_ in axs[1, :3]:
    a_.set_xlabel("ln token ratio (nat./rom.)")
for a_ in axs[:, 0]:
    a_.set_ylabel("ln KL ratio (nat./rom.)")
for a_ in (axs[0, 2], axs[0, 3]):
    a_.set_xlabel("ln token ratio (nat./rom.)"); a_.xaxis.set_tick_params(labelbottom=True)
fig.tight_layout(pad=0.3, w_pad=0.2, h_pad=0.4)
fig.savefig(os.path.join(ROOT, "paper", "figures", "crossover_panels.pdf")); plt.close(fig)
json.dump(N, open(os.path.join(ROOT, "results", "fig_crossover_r11.json"), "w", encoding="utf-8"), indent=1)
print(json.dumps(N))
