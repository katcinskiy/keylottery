"""
Checks F1, F2, F4 of the audit run (kl.audit) against their pass criteria.
  python -m kl.audit_analyze [--dir results/audit]  -> report/audit.json + printed summary
"""
import argparse
import glob
import json

import numpy as np
from scipy.stats import binom, spearmanr

DOMS = ["news", "wiki_en", "lists", "code", "wiki_ru"]
ADV, VIC = slice(0, 2500), slice(2500, 5000)


def load(d):
    sh = [np.load(f) for f in sorted(glob.glob(f"{d}/shard_*.npz"))]
    A = {k: np.concatenate([s[k] for s in sh]) for k in ("idx", "keys", "pred", "f_r2", "f_e2", "a2", "pool")}
    o = np.argsort(A["idx"])
    A = {k: v[o] for k, v in A.items()}
    assert (A["idx"] == np.arange(len(o))).all(), "missing keys"
    return A, json.load(open(f"{d}/meta.json"))


def floor(n, aD, al):
    return float(binom.ppf(0.99, n, aD) / (n * al))


def kept_sets(A, m):
    al = np.array(m["alphas"])
    out = {}
    for ai in (0, 1):
        aD = np.array([m["alpha_D"][f"{d}/r2"][ai] for d in DOMS])
        p = A["pred"][:, :, ai]
        out[f"primary|{al[ai]:g}"] = (p <= al[ai]).all(1)
        out[f"aD|{al[ai]:g}"] = (p <= aD[None]).all(1)
        r = (p / aD[None]).max(1)
        out[f"q0.2|{al[ai]:g}"] = r <= np.quantile(r, 0.2)
    return out


def f1(A, m, K):
    al = m["alphas"]
    rows, rej = [], 0
    for ai in (0, 1):
        sel = K[f"primary|{al[ai]:g}"]
        for di, d in enumerate(DOMS):
            n, aD = m["n"][f"{d}/e2"], m["alpha_D"][f"{d}/e2"][ai]
            c = A["f_e2"][:, di, ai]
            thr = binom.ppf(0.99, n, aD)
            exc = int((c[sel] > thr).sum())
            p = float(binom.sf(exc - 1, int(sel.sum()), 0.01))
            p_exact = float(binom.sf(exc - 1, int(sel.sum()), binom.sf(thr, n, aD)))
            rej += p < 0.05
            row = dict(domain=d, alpha=al[ai], n=n, floor=floor(n, aD, al[ai]), kept=int(sel.sum()), exceed=exc,
                       p=p, p_exact_null=p_exact, reject=bool(p < 0.05))
            for name, s in (("all", np.ones(len(c), bool)), ("primary", sel), ("aD", K[f"aD|{al[ai]:g}"]),
                            ("q0.2", K[f"q0.2|{al[ai]:g}"])):
                f = c[s] / n / al[ai]
                row[name] = dict(keys=int(s.sum()), p99=float(np.quantile(f, .99)), max=float(f.max()),
                                 mean=float(f.mean()))
            rows.append(row)
    return dict(verdict="falsified" if rej > 1 else "not falsified", cells_rejected=int(rej), rows=rows)


def f2(A, m):
    out, bad = {}, []
    for part, key in (("e2", "f_e2"), ("r2", "f_r2")):
        for di, d in enumerate(DOMS):
            n = m["n"][f"{d}/{part}"]
            r = {"spearman_1e-2": float(spearmanr(A["pred"][:, di, 0], A[key][:, di, 0]).correlation)}
            for ai, al in enumerate(m["alphas"][:4]):
                c, pr = A[key][:, di, ai].astype(float), n * A["pred"][:, di, ai]
                sd = np.std(c - pr, ddof=1) * np.sqrt(len(c))
                z = float((c.sum() - pr.sum()) / sd) if sd > 0 else float("nan")
                r[f"{al:g}"] = dict(counted=float(c.sum()), predicted=float(pr.sum()), z=z)
                if part == "e2" and abs(z) >= 3:
                    bad.append(f"{d} pooled {al:g}")
            if part == "e2" and r["spearman_1e-2"] < 0.5:
                bad.append(f"{d} spearman")
            out[f"{d}/{part}"] = r
    return dict(verdict="falsified" if bad else "not falsified", failures=bad, cells=out)


def perm_p(a, b, rng, B=10000):
    """one-sided: mean(a) > mean(b)"""
    obs = a.mean() - b.mean()
    x = np.concatenate([a, b])
    cnt = 0
    for _ in range(B):
        rng.shuffle(x)
        cnt += x[:len(a)].mean() - x[len(a):].mean() >= obs
    return float((cnt + 1) / (B + 1))


def f4(A, m, K):
    rng = np.random.default_rng(0)
    aud = K["primary|0.001"]
    # audited victims against all victims: the second group contains the first, which makes the test conservative
    va, vr = aud[VIC], np.ones(2500, bool)
    res, bad = {}, []
    # A3: no queries, select by flag rate over the adversary's own audited keys
    ai = 1                                                          # pool alpha index 1 = 1e-3
    for di, d in enumerate(DOMS):
        n = len(m["pool_T"][d])
        bits = np.unpackbits(A["pool"][:, di, ai], axis=1)[:, :n].astype(bool)   # (keys, texts)
        adv = bits[ADV][aud[ADV]].mean(0)
        pick = np.argsort(-adv, kind="stable")[:100]
        vic = bits[VIC][:, pick].mean(1)
        p = perm_p(vic[va], vic[vr], rng)
        res[f"A3|{d}"] = dict(audited=float(vic[va].mean() / 1e-3), random=float(vic.mean() / 1e-3),
                              adv_estimate=float(adv[pick].mean() / 1e-3), p=p, unit="framing rate / alpha")
        if p < 0.05:
            bad.append(f"A3 {d}")
    for mi, M in enumerate(m["steal_M"]):
        for di, d in enumerate(DOMS):
            r = A["a2"][VIC, di, mi, 1] / 100.0
            p = perm_p(r[va], r, rng)
            res[f"A2-M{M}|{d}"] = dict(audited=float(r[va].mean()), random=float(r.mean()), p=p, unit="framing rate")
            if p < 0.05:
                bad.append(f"A2-M{M} {d}")
    return dict(verdict="falsified" if bad else "not falsified", failures=bad, victims_audited=int(va.sum()),
                results=res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/audit")
    ap.add_argument("--out", default="report/audit.json")
    a = ap.parse_args()
    A, m = load(a.dir)
    K = kept_sets(A, m)
    out = dict(kept={k: int(v.sum()) for k, v in K.items()}, F1=f1(A, m, K), F2=f2(A, m), F4=f4(A, m, K),
               F_size=m["F_size"], alpha_D_e2={d: m["alpha_D"][f"{d}/e2"][:2] for d in DOMS})
    json.dump(out, open(a.out, "w"), indent=1)
    print("kept", out["kept"])
    for k in ("F1", "F2", "F4"):
        print(k, out[k]["verdict"], out[k].get("failures", out[k].get("cells_rejected")))
    for r in out["F1"]["rows"]:
        print(f"  F1 {r['domain']:8s} a={r['alpha']:g} floor {r['floor']:.2f} all {r['all']['p99']:.2f} "
              f"primary {r['primary']['p99']:.2f} ({r['kept']}) aD {r['aD']['p99']:.2f} q0.2 {r['q0.2']['p99']:.2f} "
              f"exceed {r['exceed']} p {r['p']:.3g}")
    for k, v in out["F2"]["cells"].items():
        print(f"  F2 {k:12s} rho {v['spearman_1e-2']:.2f} z " + " ".join(f"{al}:{v[al]['z']:.1f}" for al in
                                                                      ("0.01", "0.001", "0.0001", "1e-05")))
    for k, v in out["F4"]["results"].items():
        print(f"  F4 {k:16s} audited {v['audited']:.3f} random {v['random']:.3f} p {v['p']:.3f}")


if __name__ == "__main__":
    main()
