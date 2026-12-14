# Per-text scores of the unseen news texts under three keys, for the figure of the introduction.
# The keys are the 10th lowest, the median and the 10th highest of the 1000 fresh keys by their mean z score on these texts.
#   uv run --no-project --with numpy,scipy,torch python explore/teaser_data.py
import json, os, sys
import numpy as np
from scipy.stats import binom
sys.path.insert(0, os.getcwd())
from kl.common import GAMMA, Colourer, tuple_codes

DOM, RUN = "news", "results/screen_h1_lefthash_K1000"
A = np.load(RUN + ".npz"); m = json.load(open(RUN + ".json"))
S, R, AL = m["sets"], m["rules"], m["alphas"]
si, ri, n = S.index(f"{DOM}/e2"), R.index("uniq"), m["n"][f"{DOM}/e2"]
zbar = A["zsum"][:, si, ri] / n
order = np.argsort(zbar); K = len(zbar)
pick = {"low": int(order[9]), "median": int(order[K // 2]), "high": int(order[K - 10])}

ids = np.load(f"data/{DOM}_e2.npz")["ids"]
codes = tuple_codes(ids, 1)
uniq, inv = np.unique(codes, return_inverse=True)
rows = [np.unique(r) for r in inv.reshape(codes.shape)]          # distinct pairs of each text
T = np.array([len(r) for r in rows])
df = np.bincount(np.concatenate(rows), minlength=len(uniq))    # number of texts that contain each pair
top = np.argsort(-df, kind="stable")[:100]                      # the 100 most frequent pairs
col = Colourer(uniq, 1, "lefthash")
out = dict(domain=DOM, set="e2", n=int(n), run=RUN, rule="keys ranked by the mean z score: 10th lowest, median, 10th highest",
           T=T.tolist(), top100_share_of_texts=[float(df[top[0]] / n), float(df[top[-1]] / n)], keys={})
for name, ki in pick.items():
    g = col.green(int(m["keys"][ki]))
    G = np.array([int(g[r].sum()) for r in rows])
    z = (G - GAMMA * T) / np.sqrt(GAMMA * (1 - GAMMA) * T)
    flags = {f"{al:g}": int((binom.sf(G - 1, T, GAMMA) <= al).sum()) for al in (1e-2, 1e-3)}
    stored = {f"{al:g}": int(A["bflags"][ki, si, ri, AL.index(al)]) for al in (1e-2, 1e-3)}
    assert flags == stored and abs(z.mean() - zbar[ki]) < 1e-6, (name, flags, stored, z.mean(), zbar[ki])
    out["keys"][name] = dict(key_index=ki, mean_z=float(z.mean()), flags=flags, green_top100=int(g[top].sum()), G=G.tolist())
    print(name, ki, round(float(z.mean()), 4), flags, "green among the 100 most frequent pairs:", int(g[top].sum()), "matches the stored run")
json.dump(out, open("results/teaser_news.json", "w"))
