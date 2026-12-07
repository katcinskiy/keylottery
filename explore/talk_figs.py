# Talk version of the lottery figure (paper/slides.tex): same data as explore/proposal_figs.py, shorter axis labels.
#   uv run --no-project --with numpy,matplotlib python explore/talk_figs.py
import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
NAVY, INK, ORANGE, BLUE, BAND = "#14213D", "#3B4556", "#D9622B", "#2F6DB5", "#D9DCE1"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42})
A = np.load("results/screen_h1_lefthash_K1000.npz"); m = json.load(open("results/screen_h1_lefthash_K1000.json"))
S, R, AL = m["sets"], m["rules"], m["alphas"]; al, n, K = 1e-3, 6000, len(m["keys"])
fpr = lambda d: A["bflags"][:, S.index(f"{d}/e2"), R.index("uniq"), AL.index(al)] / n / al
fig, ax = plt.subplots(figsize=(3.3, 2.05))
sims = np.sort(np.random.default_rng(0).binomial(n, 0.75 * al, size=(400, K)), axis=1)[:, ::-1] / n / al
lo, hi = np.quantile(sims, [0.025, 0.975], axis=0); x = np.arange(1, K + 1)
ax.fill_between(x, np.maximum(lo, 0.08), np.maximum(hi, 0.08), color=BAND, lw=0)
hs = []
for d, lab, col in [("wiki_ru", "Russian Wikipedia", ORANGE), ("code", "Python code", NAVY), ("lists", "Wikipedia lists", "#8C7A2B"),
                    ("wiki_en", "English Wikipedia", "#2A8C7A"), ("news", "C4 news", BLUE)]:
    h, = ax.plot(x, np.maximum(np.sort(fpr(d))[::-1], 0.08), color=col, lw=1.2, label=lab); hs.append(h)
hs.append(Patch(color=BAND, label="ideal keys (95%)"))
ax.legend(handles=hs, loc="upper right", frameon=False, fontsize=7)
ax.axhline(1, color=INK, lw=0.6, ls=":"); ax.axvline(10, color=INK, lw=0.7, ls="--")
ax.text(11, 0.12, "1 key in 100", fontsize=6.8, color=INK); ax.text(1.2, 1.12, "promised", fontsize=6.5, color=INK)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(0.08, 400); ax.set_xlim(1, K)
ax.set_xlabel("Keys (ranked from worst)"); ax.set_ylabel(r"FPR / $\alpha$")
fig.tight_layout(pad=0.3); fig.savefig("paper/figs/fig_lottery_talk.pdf"); plt.close(fig)
