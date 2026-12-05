# Final Pareto figure: baselines as in explore/proposal_figs.py (screening run, 10 random keys for TPR) plus the
# audited keys measured directly: FPR from the 5000-key audit run, TPR from 30 audited keys (PREREGISTRATION 11a).
#   uv run --no-project --with numpy,scipy,matplotlib python explore/pareto_final.py
import json, os, sys
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.getcwd())
from kl.audit_analyze import load, kept_sets, DOMS

NAVY, INK, MUTED, ORANGE, BLUE, BAND = "#14213D", "#3B4556", "#8A93A3", "#D9622B", "#2F6DB5", "#D9DCE1"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.edgecolor": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42})
A = np.load("results/screen_h1_lefthash_K1000.npz"); m = json.load(open("results/screen_h1_lefthash_K1000.json"))
S, R, AL = m["sets"], m["rules"], m["alphas"]; al, n, K = 1e-3, 6000, len(m["keys"])


def worst(rule, a_test=al):
    return max(np.quantile(A["bflags"][:, S.index(f"{d}/e2"), R.index(rule), AL.index(a_test)] / n, .99) / al for d in DOMS)


P = json.load(open("results/power_screen.json"))["rows"]; G = json.load(open("results/screen_gen_keys.json"))
tpr = lambda rule, a: float(np.mean([[r["tpr_bin"] for r in P if r["key"] == k and r["rule"] == rule and r["rho"] == 0.0
                                      and abs(r["alpha"] - a) / a < 1e-6][0] for k in G["random"]]))
pts = {"KGW (all tokens)": (worst("all"), tpr("all", al)), "Three Bricks": (worst("uniq"), tpr("uniq", al)),
       "masking frequent pairs": (worst("mask0.01"), tpr("mask0.01", al)), r"tighten to $\alpha/10$": (worst("uniq", al / 10), tpr("uniq", al / 10))}
KPL = json.load(open("results/key_pool_lefthash.json"))["results"]; KPE = json.load(open("results/key_pool_prf_exact.json"))
pool_x = max([KPE[f"{d}|afw=0.001|r=10"]["pool_p99"] for d in ["news", "wiki_en", "lists"]]
             + [KPL[f"{d}|afw=0.001|r=10"]["pool_p99"] for d in ["code", "wiki_ru"]])
pool = (pool_x, tpr("uniq", al / 10))

Aa, ma = load("results/audit")
keep = kept_sets(Aa, ma)["primary|0.001"]
aud_x = max(np.quantile(Aa["f_e2"][keep, di, 1] / ma["n"][f"{d}/e2"], .99) / al for di, d in enumerate(DOMS))
pf = json.load(open("results/power_final.json"))["results"]["rho=0.0"]
keys = json.load(open("results/power_keys.json"))
rows = [r for i in range(3) for r in json.load(open(f"results/power_final_{i}.json"))["rows"]]
ta = np.array([r["tpr_bin"] for r in rows if r["key"] in set(keys["audited"]) and r["rule"] == "uniq" and r["rho"] == 0.0
               and abs(r["alpha"] - al) / al < 1e-6])
hw = 1.96 * ta.std(ddof=1) / np.sqrt(len(ta))

fig, ax = plt.subplots(figsize=(3.3, 1.95))
ax.axvspan(0.3, 1.83, color=BAND, lw=0); ax.text(0.33, 0.905, "ideal keys", fontsize=6.5, color="#5B6475", va="top")
tb, tt = pts["Three Bricks"], pts[r"tighten to $\alpha/10$"]
ax.plot([tb[0], tt[0]], [tb[1], tt[1]], color=MUTED, lw=0.9, ls="--")
off = {"KGW (all tokens)": (1.0, 0.016, "right"), "Three Bricks": (1.0, 0.016, "center"), "masking frequent pairs": (1.2, -0.016, "left"),
       r"tighten to $\alpha/10$": (0.72, -0.022, "left")}
for k, (xv, yv) in pts.items():
    ax.scatter([xv], [yv], s=18, color=INK, zorder=3); dx, dy, ha = off[k]
    ax.text(xv * dx, yv + dy, k, fontsize=6.8, color=INK, ha=ha, va="center")
ax.scatter([pool[0]], [pool[1]], s=18, facecolors="white", edgecolors=INK, lw=0.9, zorder=3)
ax.text(pool[0] * 1.2, pool[1] - 0.014, "key pool of 10", fontsize=6.8, color=INK, ha="left", va="center")
ax.errorbar([aud_x], [ta.mean()], yerr=[[hw], [hw]], fmt="*", ms=8, color=ORANGE, capsize=2, lw=0.9, zorder=4)
ax.text(0.33, 0.80, "audited keys\n(ours, measured)", fontsize=6.8, color=ORANGE, fontweight="bold", va="top")
ax.set_xscale("log"); ax.set_xlim(0.3, 1000); ax.set_ylim(0.6, 0.91)
ax.set_xlabel(r"FPR/$\alpha$ of the 1-in-100 key (worst of 5 domains)"); ax.set_ylabel(r"TPR ($\alpha=10^{-3}$, $\delta=1$)")
fig.tight_layout(pad=0.3); fig.savefig("paper/figs/fig_pareto.pdf"); plt.close(fig)
print({k: (round(a, 2), round(b, 3)) for k, (a, b) in pts.items()}, "pool", (round(pool[0], 2), round(pool[1], 3)),
      "audited", (round(aud_x, 2), round(ta.mean(), 3), round(hw, 3)), "n", len(ta))
