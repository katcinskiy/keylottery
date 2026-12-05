"""
Does the green-list fraction gamma change the key lottery?  (Nils's pitch question; 2026-12-05, post hoc.)
Idealised hash (prf) exactly as explore/window_sweep.py, Three Bricks "uniq" scoring, exact binomial test at
Bin(T_x, gamma).  gamma in {0.1, 0.25, 0.5}, h in {1, 4}, E2 (6000 unseen texts per domain), 1000 keys
make_keys(1001, seed=2027)[1:].  gamma = 0.25 must reproduce results/window_sweep_prf.npz bit for bit.
Prop. 1 predicts Var_k zbar = sum_u a_u^2 for i.i.d. colours, independent of gamma.
  python explore/gamma_sweep.py      (titan: slurm/18_gamma.sbatch)
"""
import json, os, sys, time
import numpy as np
from scipy.stats import binom

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), "explore"))
from kl.common import VOCAB_SIZE, DOMAINS, make_keys
from window_sweep import Corpus, splitmix64, dispersion, load_sets, U64

GAMMAS, HS, ALPHAS = [0.1, 0.25, 0.5], [1, 4], [1e-2, 1e-3]


def crit(T, g, a):
    T = np.maximum(T, 1)
    return (binom.ppf(1 - a, T, g) + 1).astype(np.int64)


def run(corp, keys, g, batch=25):
    cut = U64(int(g * VOCAB_SIZE))
    C = [crit(corp.T, g, a) for a in ALPHAS]
    flags = np.zeros((len(keys), len(ALPHAS)), np.int64)
    zbar = np.zeros(len(keys))
    sd = np.sqrt(g * (1 - g) * corp.T)
    for b0 in range(0, len(keys), batch):
        kb = keys[b0:b0 + batch]
        G = np.empty((corp.nU, len(kb)), np.float32)
        with np.errstate(over="ignore"):
            for j, k in enumerate(kb):
                b = splitmix64(splitmix64(U64(int(k)) ^ corp.P) ^ corp.Q)
                G[:, j] = (b % U64(VOCAB_SIZE)) < cut
        S = np.asarray(corp.B @ G)
        for ai in range(len(ALPHAS)):
            flags[b0:b0 + len(kb), ai] = (S >= C[ai][:, None]).sum(0)
        zbar[b0:b0 + len(kb)] = ((S - g * corp.T[:, None]) / sd[:, None]).mean(0)
    aD = [float(np.mean(binom.sf(c - 1, corp.T, g))) for c in C]
    return flags, zbar, aD


def main():
    keys = make_keys(1001, seed=2027)[1:]
    ref = np.load("results/window_sweep_prf.npz")
    res, arr, ok = {}, {}, True
    for d, X in load_sets("e2").items():
        for h in HS:
            corp = Corpus(X, h)
            var_pred = float((corp.a ** 2).sum())
            for g in GAMMAS:
                t0 = time.time()
                fl, zb, aD = run(corp, keys, g)
                r = dict(var_ratio=float(zb.var(ddof=1) / var_pred))
                for ai, a in enumerate(ALPHAS):
                    c, n = fl[:, ai], corp.n
                    D, _ = dispersion(c, n)
                    r[f"{a:g}"] = dict(pooled_over_alpha=float(c.mean() / n / a), alpha_D_over_alpha=aD[ai] / a,
                                       p99_over_alpha=float(np.quantile(c / n, .99) / a),
                                       ideal_p99_over_alpha=float(binom.ppf(.99, n, aD[ai]) / n / a),
                                       max_over_alpha=float(c.max() / n / a), dispersion=D)
                if g == 0.25:
                    same = np.array_equal(fl[:, 0], ref[f"e2|h{h}|{d}|flags"][:, 0]) and \
                        np.array_equal(fl[:, 1], ref[f"e2|h{h}|{d}|flags"][:, 1])
                    r["equals_window_sweep"] = bool(same)
                    ok &= same
                res[f"h{h}|g{g}|{d}"] = r
                arr[f"h{h}|g{g}|{d}"] = fl.astype(np.int32)
                x, y = r["0.01"], r["0.001"]
                print(f"h={h} gamma={g:<4} {d:8s} var meas/pred {r['var_ratio']:.2f} | 1e-2 p99 {x['p99_over_alpha']:.2f} "
                      f"(ideal {x['ideal_p99_over_alpha']:.2f}) D={x['dispersion']:.1f} | 1e-3 p99 {y['p99_over_alpha']:.2f} "
                      f"(ideal {y['ideal_p99_over_alpha']:.2f}) D={y['dispersion']:.1f} {r.get('equals_window_sweep', '')} "
                      f"[{time.time() - t0:.0f}s]", flush=True)
    json.dump(dict(meta=dict(note="gamma sweep, prf, uniq, E2, 1000 keys seed 2027; post hoc 2026-12-05",
                             gamma_0_25_reproduces_window_sweep=bool(ok)), results=res),
              open("results/gamma_sweep.json", "w"), indent=1)
    np.savez_compressed("results/gamma_sweep.npz", **arr)
    print("reproduces window_sweep at gamma=0.25:", ok)


if __name__ == "__main__":
    main()
