"""Figure 1 (review rounds 11, 13 and 16): native/romanized KL ratio vs token ratio at Q4_K_M.

Reads results/robustness_r3_points.csv (top-32 KL; one point per model, language and dataset; written by
robustness_r3.py). The six models that pass the passage-KL validity rule (Gemma-4 is not drawn).
Left, one panel per model: Belebele (filled, labelled with ISO 639-3 codes) and Dakshina (open) points, the per-model
least-squares line across languages (solid) and the slope-1 line through the origin (dashed).
Right: within-language view. For each language, the least-squares line through its six model points (Belebele labelled),
and the pooled within-language (language fixed effects) slope. Drawn at print size (5.5 in wide), so the font sizes
below are the sizes on the page. Writes paper/figures/crossover_panels.pdf and results/fig_crossover_r11.json.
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
P = P[(P.config == "Q4_K_M") & (P.model != "gemma4-12b")].copy()
ISO = {"bn": "ben", "gu": "guj", "hi": "hin", "kn": "kan", "ml": "mal", "mr": "mar", "pa": "pan", "sd": "snd", "si": "sin", "ta": "tam",
       "te": "tel", "ur": "urd"}
P["code"] = P.lang.map(ISO).fillna(P.lang)
ORDER = ["llama31-8b", "qwen3-8b", "qwen35-9b", "nemo-12b", "gemma3-12b", "gemma3-4b"]
NAME = {"llama31-8b": "Llama-3.1-8B", "qwen3-8b": "Qwen3-8B", "qwen35-9b": "Qwen3.5-9B", "nemo-12b": "Mistral-Nemo",
        "gemma3-12b": "Gemma-3-12B", "gemma3-4b": "Gemma-3-4B"}
BLUE, ORANGE, INK, INK2 = "#257de0", "#f47230", "#191919", "#666666"
plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
                     "axes.edgecolor": "#999999", "axes.linewidth": 0.6, "xtick.color": INK2, "ytick.color": INK2,
                     "xtick.major.size": 2, "ytick.major.size": 2, "pdf.fonttype": 42})
fig = plt.figure(figsize=(5.5, 2.6))
gs = fig.add_gridspec(2, 5, width_ratios=[1, 1, 1, 0.2, 1.55], left=0.075, right=0.99, bottom=0.135, top=0.92, wspace=0.1, hspace=0.32)
lo, hi = -1.25, 2.2
ticks = [-1, 0, 1, 2]
OFFS = [(2.5, 1), (2.5, -7), (-2.5, 1), (-2.5, -7), (3.5, -3), (-3.5, -3), (0, 3.5), (0, -9), (6, 5), (6, -11), (-6, 5), (-6, -11)]


def place_labels(ax, w, z):
    """Label every Belebele point; try offsets in order and keep the first whose box overlaps no placed label or marker."""
    fig.canvas.draw(); r_ = fig.canvas.get_renderer(); placed = []
    pts = ax.transData.transform(z[["x", "y"]].values)
    for r in w.sort_values("x").itertuples():
        for dx, dy in OFFS:
            t = ax.annotate(r.code, (r.x, r.y), fontsize=6, xytext=(dx, dy), textcoords="offset points", color=INK,
                            ha="left" if dx > 0 else ("right" if dx < 0 else "center"), va="bottom", zorder=5)
            bb = t.get_window_extent(r_).expanded(1.04, 1.08)
            hit = any(bb.overlaps(p) for p in placed) or any(bb.contains(px, py) for px, py in pts)
            inside = ax.get_window_extent(r_).contains(bb.x0, bb.y0) and ax.get_window_extent(r_).contains(bb.x1, bb.y1)
            if not hit and inside:
                placed.append(bb); break
            t.remove()
        else:
            placed.append(ax.annotate(r.code, (r.x, r.y), fontsize=6, xytext=OFFS[0], textcoords="offset points", color=INK,
                                      zorder=5).get_window_extent(r_))
N = {"per_model": {}}
axs = []
for k, m in enumerate(ORDER):
    ax = fig.add_subplot(gs[k // 3, k % 3]); axs.append(ax)
    z = P[P.model == m]
    ax.plot([lo, hi], [lo, hi], color="#b0b0b0", lw=0.8, ls=(0, (3, 2)), zorder=1)
    b, a = np.polyfit(z.x, z.y, 1)
    xx = np.array([z.x.min(), z.x.max()]); ax.plot(xx, a + b * xx, color=INK, lw=1.0, zorder=2)
    d = z[z.src == "dakshina"]
    ax.scatter(d.x, d.y, s=11, facecolors="white", edgecolors=ORANGE, linewidths=0.9, zorder=3)
    w = z[z.src == "belebele"]
    ax.scatter(w.x, w.y, s=13, color=BLUE, edgecolors="white", linewidths=0.4, zorder=4)
    place_labels(ax, w, z)
    ax.set_title(NAME[m], pad=2)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_xticks(ticks); ax.set_yticks(ticks)
    ax.tick_params(labelbottom=k >= 3, labelleft=k % 3 == 0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    N["per_model"][m] = {"slope": round(float(b), 2), "intercept": round(float(a), 2), "n": int(len(z))}
fig.text(0.33, 0.025, "ln token ratio (native / romanized)", ha="center", fontsize=7)
fig.text(0.012, 0.53, "ln KL ratio (native / romanized)", va="center", rotation=90, fontsize=7)

# right panel: within-language lines across the six models
sg = gs[:, 4].subgridspec(2, 1, height_ratios=[3.1, 1], hspace=0.38)
ax = fig.add_subplot(sg[0]); lax = fig.add_subplot(sg[1]); lax.axis("off")
ax.plot([lo, hi], [lo, hi], color="#b0b0b0", lw=0.8, ls=(0, (3, 2)), zorder=1)
g = P.groupby(["src", "lang"])
xd, yd = P.x - g.x.transform("mean"), P.y - g.y.transform("mean")
fe = float((xd * yd).sum() / (xd ** 2).sum())
N["fe_slope"] = round(fe, 2)
for (src, lang), z in g:
    b = np.polyfit(z.x, z.y, 1)[0] if z.x.nunique() > 1 else 0.0
    xx = np.array([z.x.min(), z.x.max()]); yy = z.y.mean() + b * (xx - z.x.mean())
    col = BLUE if src == "belebele" else ORANGE
    ax.plot(xx, yy, color=col, lw=1.1 if src == "belebele" else 0.8, alpha=1.0 if src == "belebele" else 0.75, zorder=3 if src == "belebele" else 2,
            solid_capstyle="round")
    if src == "belebele":
        ax.annotate(z.code.iloc[0], (xx[1], yy[1]), fontsize=6, xytext=(2, 0), textcoords="offset points", color=INK, va="center")
cx, cy = P.x.mean(), P.y.mean(); xm = np.array([-0.75, 2.0])
ax.plot(xm, cy + fe * (xm - cx), color=INK, lw=1.6, solid_capstyle="round", zorder=6)  # pooled within-language fit through the centroid
ax.set_title("Per language, across models", pad=2, fontsize=7)
ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_xticks(ticks); ax.set_yticks(ticks)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
h1 = ax.scatter([], [], s=13, color=BLUE, label="Belebele")
h2 = ax.scatter([], [], s=11, facecolors="white", edgecolors=ORANGE, linewidths=0.9, label="Dakshina")
h3, = ax.plot([], [], color=INK, lw=1.0, label="per-model fit")
h4, = ax.plot([], [], color="#b0b0b0", lw=0.8, ls=(0, (3, 2)), label="slope 1")
h5, = ax.plot([], [], color=INK, lw=1.6, label=f"within-language\nfit, slope {fe:.2f}")
ax.set_xlabel("ln token ratio", labelpad=1)
lax.legend(handles=[h1, h2, h4, h3, h5], loc="upper center", ncol=2, frameon=False, fontsize=6.5, handletextpad=0.3, borderaxespad=0,
           columnspacing=0.6, handlelength=1.3)
fig.savefig(os.path.join(ROOT, "paper", "figures", "crossover_panels.pdf"))
plt.close(fig)
json.dump(N, open(os.path.join(ROOT, "results", "fig_crossover_r11.json"), "w", encoding="utf-8"), indent=1)
print(json.dumps(N))
