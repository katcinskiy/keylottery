# Figures of the paper, drawn at their printed size (column 3.25 in, text width 6.75 in), so that the
# text of a figure has the size of the text of the paper. Same data and quantities as explore/proposal_figs.py
# (lottery), explore/final_figs.py (audit, defence) and explore/pareto_final.py (Pareto).
#   uv run --no-project --with numpy,scipy,matplotlib python explore/paper_figs.py [output folder]
# Axis labels are short ("Rank", "Ratio", "Score"); the captions of the paper say what they mean.
import json, os, sys
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import binom
sys.path.insert(0, os.getcwd())
from kl.audit_analyze import load, kept_sets, DOMS

OUT = sys.argv[1] if len(sys.argv) > 1 else "paper/figs"
os.makedirs(OUT, exist_ok=True)

# style: Computer Modern, black text and frame, framed legend, grid, dark half of viridis
LABEL, TICK = 10, 9
plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm", "axes.unicode_minus": False,
                     "axes.formatter.use_mathtext": True, "axes.edgecolor": "black", "axes.linewidth": 0.8,
                     "font.size": TICK, "axes.labelsize": LABEL, "axes.titlesize": TICK, "xtick.labelsize": TICK,
                     "ytick.labelsize": TICK, "legend.fontsize": TICK, "grid.linewidth": 0.4, "grid.color": "#b0b0b0",
                     "axes.axisbelow": True, "xtick.major.width": 0.8, "ytick.major.width": 0.8, "xtick.minor.width": 0.5,
                     "ytick.minor.width": 0.5, "xtick.major.size": 3, "ytick.major.size": 3, "xtick.minor.size": 1.5,
                     "ytick.minor.size": 1.5, "pdf.fonttype": 42, "legend.handlelength": 1.4, "legend.borderpad": 0.35,
                     "legend.labelspacing": 0.25, "legend.handletextpad": 0.5, "axes.titlepad": 3, "axes.labelpad": 2})
V = plt.cm.viridis
GRAY = "#c8c8c8"
NAMES = dict(news="News", wiki_en="English Wikipedia", lists="Wikipedia lists", code="Python code", wiki_ru="Russian Wikipedia")
LEG = dict(frameon=True, fancybox=False, edgecolor="black")


def frame(ax):
    ax.grid(True, which="major")
    for sp in ax.spines.values():
        sp.set_edgecolor("black"); sp.set_linewidth(0.8)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=400); plt.close(fig)   # dpi: the rasterised scatter of the audit figure


# ---- Figure of the introduction: z scores of the unseen news texts under three keys (explore/teaser_data.py)
Tz = json.load(open("results/teaser_news.json")); Tt = np.array(Tz["T"]); al_t = 1e-3
fig, ax = plt.subplots(figsize=(3.25, 1.45), layout="constrained")
bins = np.arange(-4.0, 5.51, 0.5)
for name, lab, t in (("low", "Lucky key", 0.65), ("median", "Typical key", 0.40), ("high", "Unlucky key", 0.05)):
    Gt = np.array(Tz["keys"][name]["G"]); zt = (Gt - 0.25 * Tt) / np.sqrt(0.1875 * Tt)
    cnt, _ = np.histogram(zt, bins)
    ax.stairs(np.maximum(cnt, 0.5), bins, color=V(t), lw=1.3, label=lab, baseline=None)
    print("teaser", name, "flagged at 1e-3:", int((binom.sf(Gt - 1, Tt, 0.25) <= al_t).sum()), "outside the bins:", int(((zt < bins[0]) | (zt > bins[-1])).sum()))
ct = binom.isf(al_t, Tt, 0.25) + 1                       # smallest count that is flagged
thr = float(np.median((ct - 0.25 * Tt) / np.sqrt(0.1875 * Tt)))
ax.axvline(thr, color="black", lw=0.7, ls="--")
ax.set_yscale("log"); ax.set_ylim(0.7, 3000); ax.set_xlim(bins[0], bins[-1]); ax.set_yticks([1, 10, 100, 1000])
ax.text(thr + 0.12, 1300, "Flagged", fontsize=TICK, color="black", ha="left", va="center")
ax.set_xlabel("Score"); ax.set_ylabel("Texts")
frame(ax)
fig.legend(loc="outside upper center", ncol=3, columnspacing=1.0, **LEG)
save(fig, "fig_teaser.pdf")
print("teaser threshold (median over texts)", round(thr, 3))

# ---- Figure 2: ranked per-key FPR, Three Bricks scoring, unseen texts, alpha = 1e-3
A = np.load("results/screen_h1_lefthash_K1000.npz"); m = json.load(open("results/screen_h1_lefthash_K1000.json"))
S, R, AL = m["sets"], m["rules"], m["alphas"]; al, n, K = 1e-3, 6000, len(m["keys"])
fpr = lambda d, rule="uniq", a=al: A["bflags"][:, S.index(f"{d}/e2"), R.index(rule), AL.index(a)] / n / al
fig, ax = plt.subplots(figsize=(3.25, 1.9), layout="constrained")
sims = np.sort(np.random.default_rng(0).binomial(n, 0.75 * al, size=(400, K)), axis=1)[:, ::-1] / n / al  # exact test runs at ~0.75 alpha
lo, hi = np.quantile(sims, [0.025, 0.975], axis=0); x = np.arange(1, K + 1)
ax.fill_between(x, np.maximum(lo, 0.08), np.maximum(hi, 0.08), color=GRAY, lw=0)
hs = []
for (d, lab), t in zip([("wiki_ru", "Russian Wikipedia"), ("code", "Python code"), ("lists", "Wikipedia lists"),
                        ("wiki_en", "English Wikipedia"), ("news", "News")], (0.05, 0.20, 0.40, 0.55, 0.65)):
    h, = ax.plot(x, np.maximum(np.sort(fpr(d))[::-1], 0.08), color=V(t), lw=1.3, label=lab); hs.append(h)
hs.append(Patch(color=GRAY, label="Ideal keys"))
ax.axhline(1, color="black", lw=0.7, ls=":"); ax.axvline(10, color="black", lw=0.7, ls="--")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(0.08, 200); ax.set_xlim(1, K)
ax.set_xlabel("Rank"); ax.set_ylabel("Ratio")
frame(ax)
fig.legend(handles=hs, loc="outside upper center", ncol=2, columnspacing=1.0, **LEG)
save(fig, "fig_lottery.pdf")

# ---- Figures 2 and 3: the 5000-key audit run
Aa, ma = load("results/audit")
Ks = kept_sets(Aa, ma)

# audit prediction (public text) against the counted FPR on unseen text, alpha = 1e-2
fig = plt.figure(figsize=(6.75, 1.67), layout="constrained")
axs = [fig.add_subplot(1, 5, 1)]
axs += [fig.add_subplot(1, 5, i, sharex=axs[0], sharey=axs[0]) for i in (2, 3, 4)] + [fig.add_subplot(1, 5, 5)]
ai, a2 = 0, 1e-2
keep = Ks["primary|0.01"]
tops = []
for di, d in enumerate(DOMS):
    xx = Aa["pred"][:, di, ai] / a2
    yy = Aa["f_e2"][:, di, ai] / ma["n"][f"{d}/e2"] / a2
    tops.append(max(np.quantile(xx, 0.999), np.quantile(yy, 0.999)) * 1.1)
tops = [max(tops[:4])] * 4 + [tops[4]]
for di, (d, ax) in enumerate(zip(DOMS, axs)):
    xx = Aa["pred"][:, di, ai] / a2
    yy = Aa["f_e2"][:, di, ai] / ma["n"][f"{d}/e2"] / a2
    top = tops[di]
    ax.scatter(xx[~keep], yy[~keep], s=1.5, color=GRAY, lw=0, rasterized=True)
    ax.scatter(xx[keep], yy[keep], s=1.5, color=V(0.20), alpha=0.7, lw=0, rasterized=True)
    ax.plot([0.0, top], [0.0, top], color="black", lw=0.7, ls=":")
    ax.axvline(1, color="black", lw=0.7, ls="--")
    ax.set_xscale("symlog", linthresh=0.1); ax.set_yscale("symlog", linthresh=0.1)
    ax.set_xlim(0, top); ax.set_ylim(0, top)
    tk = [t for t in (0, 0.1, 1, 10, 100) if t <= top]
    ax.set_xticks(tk); ax.set_yticks(tk)
    ax.set_xticklabels([f"{t:g}" for t in tk]); ax.set_yticklabels([f"{t:g}" for t in tk])
    ax.minorticks_off()
    ax.set_title(NAMES[d])
    if di in (1, 2, 3):
        ax.tick_params(labelleft=False)
    if di == 0:
        ax.set_ylabel("Counted ratio")
    frame(ax)
fig.supxlabel("Predicted ratio", fontsize=LABEL)
hs = [Line2D([], [], marker="o", ls="", ms=3.5, color=V(0.20), label="Keys that pass the audit"),
      Line2D([], [], marker="o", ls="", ms=3.5, color=GRAY, label="Other keys"),
      Line2D([], [], color="black", lw=0.7, ls=":", label="Counted = predicted"),
      Line2D([], [], color="black", lw=0.7, ls="--", label=r"$\hat{F}_d=\alpha$")]
fig.legend(handles=hs, loc="outside upper center", ncol=4, **LEG)
save(fig, "fig_audit.pdf")

# ranked per-key FPR on unseen text at alpha = 1e-3: all keys against audited keys
fig, axs = plt.subplots(1, 5, figsize=(6.75, 1.67), sharey=True, layout="constrained")
ai = 1
for di, (d, ax) in enumerate(zip(DOMS, axs)):
    nn = ma["n"][f"{d}/e2"]
    f = Aa["f_e2"][:, di, ai] / nn / al
    for sel, t, lab in ((np.ones(len(f), bool), 0.05, "All keys"), (Ks["primary|0.001"], 0.40, r"Audited, $\hat{F}_d\leq\alpha$"),
                        (Ks["q0.2|0.001"], 0.65, "Audited, best 20%")):
        v = np.sort(f[sel])[::-1]
        ax.plot(np.arange(1, len(v) + 1) / len(v), np.maximum(v, 0.05), color=V(t), lw=1.3, label=lab)
    ax.axvline(0.01, color="black", lw=0.7, ls="--"); ax.axhline(1, color="black", lw=0.7, ls=":")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(1e-4, 1); ax.set_ylim(0.05, 1000)
    ax.set_xticks([1e-4, 1e-2, 1]); ax.set_yticks([0.1, 10, 1000])
    ax.set_title(NAMES[d])
    if di == 0:
        ax.set_ylabel("Ratio")
        hs, ls = ax.get_legend_handles_labels()
    frame(ax)
fig.supxlabel("Rank", fontsize=LABEL)
fig.legend(hs, ls, loc="outside upper center", ncol=3, **LEG)
save(fig, "fig_defence.pdf")

# ---- Figure 5: detection against the FPR of the 1-in-100 key
def worst(rule, a_test=al):
    return max(np.quantile(A["bflags"][:, S.index(f"{d}/e2"), R.index(rule), AL.index(a_test)] / n, .99) / al for d in DOMS)


# TPR: the 30 random and the 30 audited keys of the audit run (results/power_final_*.json), 400 prompts, delta = 1
keys = json.load(open("results/power_keys.json"))
rows = [r for i in range(3) for r in json.load(open(f"results/power_final_{i}.json"))["rows"]]


def tpr(group, rule, a, rho=0.0):
    ks = set(keys[group])
    return np.array([r["tpr_bin"] for r in rows if r["key"] in ks and r["rule"] == rule and abs(r["rho"] - rho) < 1e-9
                     and abs(r["alpha"] - a) / a < 1e-6])


pts = {"KGW, all tokens": (worst("all"), tpr("random", "all", al).mean()),
       "Three Bricks": (worst("uniq"), tpr("random", "uniq", al).mean()),
       "Masking frequent pairs": (worst("mask0.01"), tpr("random", "mask0.01", al).mean()),
       r"Tighten to $\alpha/10$": (worst("uniq", al / 10), tpr("random", "uniq", al / 10).mean())}
KPL = json.load(open("results/key_pool_lefthash.json"))["results"]; KPE = json.load(open("results/key_pool_prf_exact.json"))
pool_x = max([KPE[f"{d}|afw=0.001|r=10"]["pool_p99"] for d in ["news", "wiki_en", "lists"]]
             + [KPL[f"{d}|afw=0.001|r=10"]["pool_p99"] for d in ["code", "wiki_ru"]])
pool = (pool_x, pts[r"Tighten to $\alpha/10$"][1])
keep = Ks["primary|0.001"]
aud_x = max(np.quantile(Aa["f_e2"][keep, di, 1] / ma["n"][f"{d}/e2"], .99) / al for di, d in enumerate(DOMS))
ta = tpr("audited", "uniq", al)
# level of ideal keys, worst of the five domains
ideal_x = max(r["floor"] for r in json.load(open("report/audit.json"))["F1"]["rows"] if abs(r["alpha"] - al) / al < 1e-6)

fig, ax = plt.subplots(figsize=(3.25, 1.8), layout="constrained")
ax.axvspan(0.3, ideal_x, color=GRAY, lw=0, alpha=0.6)
tb, tt = pts["Three Bricks"], pts[r"Tighten to $\alpha/10$"]
ax.plot([tb[0], tt[0]], [tb[1], tt[1]], color="black", lw=0.8, ls="--", zorder=2)
# label: (x, y, text, horizontal alignment, vertical alignment)
lab = {"KGW, all tokens": (pts["KGW, all tokens"][0] * 1.9, pts["KGW, all tokens"][1] + 0.011, "KGW, all tokens", "right", "bottom"),
       "Three Bricks": (tb[0], tb[1] + 0.011, "Three Bricks", "center", "bottom"),
       "Masking frequent pairs": (pts["Masking frequent pairs"][0] * 1.35, pts["Masking frequent pairs"][1], "Masking\nfrequent pairs", "left", "center"),
       r"Tighten to $\alpha/10$": (0.34, tt[1] - 0.012, r"Tighten to $\alpha/10$", "left", "top")}
for k, (xv, yv) in pts.items():
    ax.plot([xv], [yv], "o", ms=6, color=V(0.20), mec="black", mew=0.5, zorder=3)
    lx, ly, txt, ha, va = lab[k]
    ax.text(lx, ly, txt, fontsize=TICK, color="black", ha=ha, va=va, linespacing=0.95)
ax.plot([pool[0]], [pool[1]], "o", ms=6, mfc="white", mec=V(0.20), mew=1.1, zorder=3)
ax.text(pool[0] * 1.35, pool[1], "Key pool of 10", fontsize=TICK, color="black", ha="left", va="center")
ax.plot([aud_x], [ta.mean()], "*", ms=12, color=V(0.65), mec="black", mew=0.5, zorder=4)
ax.text(aud_x / 1.3, ta.mean(), "Ours", fontsize=TICK, color="black", ha="right", va="center")
ax.text(0.34, 0.775, "Ideal\nkeys", fontsize=TICK, color="black", ha="left", va="center", linespacing=0.95)
ax.set_xscale("log"); ax.set_xlim(0.3, 1000); ax.set_ylim(0.67, 0.895)
ax.set_xlabel("Ratio of the 1-in-100 key"); ax.set_ylabel("TPR")
frame(ax)
save(fig, "fig_pareto.pdf")
print({k: (round(a, 2), round(b, 3)) for k, (a, b) in pts.items()}, "pool", (round(pool[0], 2), round(pool[1], 3)),
      "audited", (round(aud_x, 2), round(ta.mean(), 3)), "n", len(ta), "ideal", round(ideal_x, 3),
      "kept", int(Ks["primary|0.001"].sum()), int(Ks["q0.2|0.001"].sum()), int(Ks["primary|0.01"].sum()))
