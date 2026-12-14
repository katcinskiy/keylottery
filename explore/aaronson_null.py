"""
Key lottery under the exponential (Aaronson / Gumbel-max) watermark, idealised hash.
The scheme: r_i = f_k(s^{<t}, i), x = argmax_i r_i^{1/p_i}.

Detection: for each scored position the detector reads r = f_k(context, token) of the chosen token; the score is
sum of -log(1 - r).  With Three Bricks rules each distinct (context, token) pair is scored once, so under a random
key the terms are i.i.d. Exp(1) and the score of a text with T distinct pairs is exactly Gamma(T, 1): flag iff
S >= Gamma(T, 1).isf(alpha).  The test is continuous, so its level is exactly alpha (alpha_D = alpha).
r_u = top 53 bits of splitmix64(splitmix64(k ^ P_u) ^ Q_u) / 2^53, the same keyed hash as the KGW prf backend
(explore/window_sweep.py), so KGW colours and Aaronson values come from the same key stream.
Context window h in {1, 4} (full hash of the window), E2 and E1, 5000 keys make_keys(5001, seed=2028)[1:] as the
SynthID run; KGW (gamma = 0.25, exact binomial) on the same keys and texts for a direct comparison.
  python explore/aaronson_null.py --task i     (i = 0..9 -> (e2, e1) x DOMAINS);  --merge
Outputs: results/aaronson_null/part_i.json, results/aaronson_null.json
"""
import argparse, glob, json, os, sys, time
import numpy as np
from scipy.stats import binom, gamma as gamma_dist

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), "explore"))
from kl.common import DOMAINS, make_keys
from window_sweep import Corpus, splitmix64, dispersion, load_sets, realised_level, AI as KGW_AI, U64

ALPHAS = [1e-2, 1e-3]
HS = [1, 4]


def stats(c, n, aD, a):
    D, Dp = dispersion(c, n)
    f = c / n
    q99 = binom.ppf(0.99, n, aD)
    over = int((c > q99).sum())
    return dict(pooled_over_alpha=float(f.mean() / a), alpha_D_over_alpha=aD / a, p99_over_alpha=float(np.quantile(f, .99) / a),
                max_over_alpha=float(f.max() / a), dispersion=D, dispersion_p=Dp, ideal_p99_over_alpha=float(q99 / (n * a)),
                keys_above_ideal_q99=over, keys_above_ideal_q99_p=float(binom.sf(over - 1, len(c), 0.01)))


def aaronson_flags(corp, keys, batch=50):
    crit = np.stack([gamma_dist.isf(a, corp.T) for a in ALPHAS], 1)            # (n, alphas)
    out = np.zeros((len(keys), len(ALPHAS)), np.int64)
    for b0 in range(0, len(keys), batch):
        kb = keys[b0:b0 + batch]
        E = np.empty((corp.nU, len(kb)), np.float64)
        with np.errstate(over="ignore"):
            for j, k in enumerate(kb):
                h = splitmix64(splitmix64(U64(int(k)) ^ corp.P) ^ corp.Q)
                r = (h >> U64(11)).astype(np.float64) / 2.0 ** 53
                E[:, j] = -np.log1p(-r)
        S = np.asarray(corp.B.astype(np.float64) @ E)
        for ai in range(len(ALPHAS)):
            out[b0:b0 + len(kb), ai] = (S >= crit[:, ai:ai + 1]).sum(0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=int, default=-1)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--K", type=int, default=5000)
    ap.add_argument("--out", default="results/aaronson_null")
    a = ap.parse_args()
    if a.merge:
        res = {}
        for f in sorted(glob.glob(f"{a.out}/part_*.json")):
            res.update(json.load(open(f))["results"])
        assert len(res) == 20, len(res)
        json.dump(dict(meta=dict(note=__doc__.strip().splitlines()[0], keys="make_keys(5001, seed=2028)[1:]", hs=HS,
                                 alphas=ALPHAS, test="Gamma(T,1) exact, uniq pairs"), results=res),
                  open(a.out + ".json", "w"), indent=1)
        return
    jobs = [(w, d) for w in ("e2", "e1") for d in DOMAINS]
    if not 0 <= a.task < len(jobs):
        ap.error(f"--task must be in 0..{len(jobs) - 1} (or use --merge)")
    which, d = jobs[a.task]
    keys = make_keys(a.K + 1, seed=2028)[1:]
    X = load_sets(which)[d]
    res = {}
    for h in HS:
        t0 = time.time()
        corp = Corpus(X, h)
        n = corp.n
        af = aaronson_flags(corp, keys)
        kf, _ = corp.score(keys)
        r = dict(n=n, mean_T=float(corp.T.mean()))
        for ai, al in enumerate(ALPHAS):
            r[f"aaronson|{al:g}"] = stats(af[:, ai], n, al, al)
            r[f"kgw|{al:g}"] = stats(kf[:, KGW_AI[ai]], n, realised_level(corp.T, KGW_AI[ai]), al)
        res[f"{which}|h{h}|{d}"] = r
        x, y = r["aaronson|0.01"], r["kgw|0.01"]
        print(f"{which} h={h} {d:8s} | 1e-2 p99: Aaronson {x['p99_over_alpha']:.2f} (ideal {x['ideal_p99_over_alpha']:.2f}, "
              f"D={x['dispersion']:.1f}, pooled {x['pooled_over_alpha']:.2f}) KGW {y['p99_over_alpha']:.2f} (D={y['dispersion']:.1f}) "
              f"| 1e-3 Aaronson {r['aaronson|0.001']['p99_over_alpha']:.2f} max {r['aaronson|0.001']['max_over_alpha']:.1f} "
              f"KGW {r['kgw|0.001']['p99_over_alpha']:.2f} [{time.time() - t0:.0f}s]", flush=True)
    os.makedirs(a.out, exist_ok=True)
    json.dump(dict(results=res), open(f"{a.out}/part_{a.task}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
