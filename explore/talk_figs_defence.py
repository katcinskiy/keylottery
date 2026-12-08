# Talk version of the defence figure (paper/slides.tex): all keys vs keys that pass the audit, alpha = 1e-3.
#   uv run --no-project --with numpy,scipy,matplotlib python explore/talk_figs_defence.py
import sys, os
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.getcwd())
from kl.audit_analyze import load, kept_sets, DOMS

INK, MUTED, BLUE = "#3B4556", "#8A93A3", "#2F6DB5"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.edgecolor": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42})
NAMES = dict(news="C4 news", wiki_en="English Wikipedia", lists="Wikipedia lists", code="Python code", wiki_ru="Russian Wikipedia")
A, m = load("results/audit")
keep = kept_sets(A, m)["primary|0.001"]
ai, al = 1, 1e-3
fig, axs = plt.subplots(1, 5, figsize=(6.9, 1.75), sharey=True)
for di, (d, ax) in enumerate(zip(DOMS, axs)):
    n = m["n"][f"{d}/e2"]
    f = A["f_e2"][:, di, ai] / n / al
    for sel, col, lab in ((np.ones(len(f), bool), MUTED, "all keys"), (keep, BLUE, "keys that pass the audit")):
        v = np.sort(f[sel])[::-1]
        ax.plot(np.arange(1, len(v) + 1) / len(v), np.maximum(v, 0.05), color=col, lw=1.2, label=lab)
    ax.axvline(0.01, color=INK, lw=0.6, ls="--"); ax.axhline(1, color=INK, lw=0.5, ls=":")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(1e-4, 1); ax.set_ylim(0.05, 100)
    ax.set_xticks([1e-4, 1e-2, 1]); ax.set_xticklabels(["worst", "1 in 100", "best"], fontsize=6.3)
    ax.set_title(NAMES[d], fontsize=7.5, color=INK, pad=2)
    if di == 0:
        ax.set_ylabel(r"FPR / $\alpha$"); hs, ls = ax.get_legend_handles_labels()
    print(d, "p99 all %.2f audited %.2f | n keys %d / %d" % (np.quantile(f, .99), np.quantile(f[keep], .99), keep.sum(), len(f)))
fig.supxlabel("Keys (ranked from worst)", fontsize=7.5, color=INK, y=0.0)
fig.tight_layout(pad=0.3, w_pad=0.5, rect=(0, 0.03, 1, 0.88))
fig.legend(hs, ls, loc="upper center", ncol=2, frameon=False, fontsize=7)
fig.savefig("paper/figs/fig_defence_talk.pdf"); plt.close(fig)
