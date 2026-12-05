# Figures for the final report from the 5000-key audit run (results/audit, report/audit.json).
#   uv run --no-project --with numpy,scipy,matplotlib python explore/final_figs.py
import json, sys, os
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.getcwd())
from kl.audit_analyze import load, kept_sets, DOMS

NAVY, INK, MUTED, ORANGE, BLUE, BAND = "#14213D", "#3B4556", "#8A93A3", "#D9622B", "#2F6DB5", "#D9DCE1"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.edgecolor": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42})
NAMES = dict(news="News", wiki_en="English Wikipedia", lists="Wikipedia lists", code="Python code", wiki_ru="Russian Wikipedia")
A, m = load("results/audit")
K = kept_sets(A, m)
os.makedirs("paper/figs", exist_ok=True)

# audit prediction (public text) vs counted FPR on unseen text, alpha = 1e-2
fig, axs = plt.subplots(1, 5, figsize=(6.9, 1.55))
ai, al = 0, 1e-2
for di, (d, ax) in enumerate(zip(DOMS, axs)):
    n = m["n"][f"{d}/e2"]
    x = A["pred"][:, di, ai] / al
    y = A["f_e2"][:, di, ai] / n / al
    keep = K["primary|0.01"]
    ax.scatter(x[~keep], y[~keep], s=1.2, color=MUTED, alpha=0.5, lw=0, rasterized=True)
    ax.scatter(x[keep], y[keep], s=1.2, color=BLUE, alpha=0.6, lw=0, rasterized=True)
    hi = max(np.quantile(x, 0.999), np.quantile(y, 0.999)) * 1.1
    lo = 0.01
    ax.plot([lo, hi], [lo, hi], color=INK, lw=0.6, ls=":")
    ax.axvline(1, color=ORANGE, lw=0.7, ls="--")
    ax.set_xscale("symlog", linthresh=0.1); ax.set_yscale("symlog", linthresh=0.1)
    ax.set_xlim(0, hi); ax.set_ylim(0, hi)
    ax.set_title(NAMES[d], fontsize=7.5, color=INK, pad=2)
    ax.set_xlabel(r"predicted $\hat F/\alpha$", fontsize=7)
    if di == 0:
        ax.set_ylabel(r"counted FPR$/\alpha$ (unseen)", fontsize=7)
fig.tight_layout(pad=0.3, w_pad=0.6)
fig.savefig("paper/figs/fig_audit.pdf", dpi=300)
plt.close(fig)

# ranked per-key FPR on E2 at alpha = 1e-3: all keys vs audited keys, per domain
fig, axs = plt.subplots(1, 5, figsize=(6.9, 1.65), sharey=True)
ai, al = 1, 1e-3
for di, (d, ax) in enumerate(zip(DOMS, axs)):
    n = m["n"][f"{d}/e2"]
    f = A["f_e2"][:, di, ai] / n / al
    for sel, col, lab in ((np.ones(len(f), bool), MUTED, "all keys"), (K["primary|0.001"], BLUE, r"audited, $\hat F\leq\alpha$"),
                          (K["q0.2|0.001"], ORANGE, "audited, best 20%")):
        v = np.sort(f[sel])[::-1]
        ax.plot(np.arange(1, len(v) + 1) / len(v), np.maximum(v, 0.05), color=col, lw=1.0, label=lab)
    ax.axvline(0.01, color=INK, lw=0.6, ls="--"); ax.axhline(1, color=INK, lw=0.5, ls=":")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(1e-4, 1); ax.set_ylim(0.05, 100)
    ax.set_title(NAMES[d], fontsize=7.5, color=INK, pad=2)
    ax.set_xlabel("key rank (fraction)", fontsize=7)
    if di == 0:
        ax.set_ylabel(r"FPR$/\alpha$ ($\alpha=10^{-3}$)", fontsize=7)
        hs, ls = ax.get_legend_handles_labels()
fig.tight_layout(pad=0.3, w_pad=0.5, rect=(0, 0, 1, 0.86))
fig.legend(hs, ls, loc="upper center", ncol=3, frameon=False, fontsize=6.5)
fig.savefig("paper/figs/fig_defence.pdf", dpi=300)
plt.close(fig)
print("saved paper/figs/fig_audit.pdf, paper/figs/fig_defence.pdf")
