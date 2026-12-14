"""
Several providers (Section 5.4 and Appendix D of the paper).  A human text is checked by M providers, each with its own random
key; it is falsely accused if any of them flags it.  Computed from the per-text flags of the
5000-key audit run (results/audit, pool bits: E1 texts, alpha in {1e-2, 1e-3}).
For M in {1, 3, 10, 30}: 4000 random groups of M distinct keys, drawn from all keys and from audited keys
(primary rule at the same alpha).  Union FPR of a group = share of texts flagged by at least one key of the group.
Reference "ideal": every text has flag probability alpha_D under each key, independently across keys.
  python explore/many_providers.py      (Slurm: slurm/19_many.sbatch)  -> results/many_providers.json
"""
import json, os, sys
import numpy as np
from scipy.stats import binom

sys.path.insert(0, os.getcwd())
from kl.audit_analyze import load, kept_sets, DOMS
from kl.nullstats import crit_table

MS, B = [1, 3, 10, 30], 4000
ALS = [1e-2, 1e-3]


def main():
    A, m = load("results/audit")
    K = kept_sets(A, m)
    CRIT = crit_table()
    rng = np.random.default_rng(5)
    out = {}
    for di, d in enumerate(DOMS):
        T = np.asarray(m["pool_T"][d])
        n = len(T)
        for ai, al in enumerate(ALS):
            bits = np.unpackbits(A["pool"][:, di, ai], axis=1)[:, :n].astype(bool)      # (keys, texts)
            aD = float(np.mean(binom.sf(CRIT[np.minimum(T, CRIT.shape[0] - 1), ai] - 1, T, 0.25)))
            for sel_name, sel in (("all", np.arange(len(bits))), ("audited", np.flatnonzero(K[f"primary|{al:g}"]))):
                for M in MS:
                    u = np.empty(B)
                    for b in range(B):
                        g = rng.choice(sel, M, replace=False)
                        u[b] = bits[g].any(0).mean()
                    pid = 1 - (1 - aD) ** M
                    out[f"{d}|{al:g}|{sel_name}|M{M}"] = dict(
                        mean_over_Malpha=float(u.mean() / (M * al)), p99_over_Malpha=float(np.quantile(u, .99) / (M * al)),
                        ideal_mean_over_Malpha=pid / (M * al), ideal_p99_over_Malpha=float(binom.ppf(.99, n, pid) / n / (M * al)),
                        n=n, keys=len(sel))
                    r = out[f"{d}|{al:g}|{sel_name}|M{M}"]
                    print(f"{d:8s} a={al:g} {sel_name:7s} M={M:2d}: union mean {r['mean_over_Malpha']:.2f} p99 {r['p99_over_Malpha']:.2f} "
                          f"(ideal {r['ideal_mean_over_Malpha']:.2f} / {r['ideal_p99_over_Malpha']:.2f}) x M*alpha", flush=True)
            # chance that at least one of M deployed keys is worse than c x alpha on this domain (E2 counts)
            f = A["f_e2"][:, di, ai] / m["n"][f"{d}/e2"] / al
            for c in (2, 3):
                q = float((f > c).mean())
                out[f"{d}|{al:g}|P_any_key_above_{c}x"] = {f"M{M}": 1 - (1 - q) ** M for M in MS} | {"q": q}
    json.dump(dict(meta=dict(note=__doc__.strip().splitlines()[0], B=B, Ms=MS), results=out),
              open("results/many_providers.json", "w"), indent=1)


if __name__ == "__main__":
    main()
