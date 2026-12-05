"""
Key lottery under SynthID-Text scoring (idealised hash), and the F5 test at SynthID's window and at h = 4.
Written 2026-12-05 after Nils's pitch question ("why only KGW, what about SynthID?"); F5 itself is pre-registered
(proposal, section Falsification).  Not a reproduction of Google's detector: no Bayesian detector, no weights.

SynthID-Text detection as in transformers (SynthIDTextWatermarkLogitsProcessor / Detector, ngram_len = 5):
  * context of position p = the 4 previous tokens; g-values g_l(k, context, token) in {0,1}, one per tournament
    layer l = 1..m, from a keyed hash (transformers: a fixed random table indexed by the hashed n-gram key);
  * repeated contexts are masked: a position whose 4-token context already occurred earlier in the same text
    is not scored (compute_context_repetition_mask; history 1024 > our 204 tokens, so every earlier context);
  * mean score = mean of g over unmasked positions and all m layers.  Under a random key the g-values of
    distinct (context, token) pairs are i.i.d. Bernoulli(1/2), and the unmasked pairs of a text are distinct,
    so the exact one-sided test is: flag iff sum g >= c_alpha(m T_x) for Bin(m T_x, 1/2).
Idealised colours: g_l = bit l of splitmix64(splitmix64(k ^ P_u) ^ Q_u) (same keyed hash as the KGW prf backend),
so the m layers are independent fair bits.  Depths m = 30 (Dathathri et al. 2024) and m = 9 (transformers example).
Scored span: positions 4..203 of the 204-token windows (as KGW h = 4 in window_sweep.py).

F5 (pre-registered): "at SynthID's window and at h = 4, the index of dispersion of per-key flags at alpha = 1e-2 is
<= 1.5 in every domain once files sharing a 32-token span are removed" -> then the lottery is a short-window and
template effect.  Run here with 5000 keys (make_keys(5001, seed=2028)[1:], the final keys), E2 and E1, filter
drop_all from explore/window_sweep_f5.py.

  python explore/synthid_null.py [--check] [--K 5000]      (on titan through slurm/17_synthid.sbatch)
Outputs: results/synthid_null.json, results/synthid_null.npz
"""
import argparse, json, os, sys, time
import numpy as np
import scipy.sparse as sp
from scipy.stats import binom

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), "explore"))
from kl.common import make_keys, DOMAINS
from window_sweep import (Corpus, context_ids, splitmix64, span, dispersion, realised_level, load_sets, AI as KGW_AI,
                          U64, TOKMUL)
from window_sweep_f5 import template_filter

ALPHAS = [1e-2, 1e-3]
DEPTHS = [30, 9]
H = 4                                                    # SynthID ngram_len 5 = 4 context tokens + 1


def popcount(x):
    x = x - ((x >> U64(1)) & U64(0x5555555555555555))
    x = (x & U64(0x3333333333333333)) + ((x >> U64(2)) & U64(0x3333333333333333))
    x = (x + (x >> U64(4))) & U64(0x0F0F0F0F0F0F0F0F)
    return (x * U64(0x0101010101010101)) >> U64(56)


def crit(N, a):
    """smallest c with P(Bin(N, 1/2) >= c) <= a"""
    c = binom.ppf(1 - a, N, 0.5) + 1
    assert np.all(binom.sf(c - 1, N, 0.5) <= a * (1 + 1e-9)) and np.all(binom.sf(c - 2, N, 0.5) > a)
    return c.astype(np.int64)


def repetition_mask(ctx):
    """True where the 4-token context has not occurred earlier in the same text (first occurrence kept)."""
    n, L = ctx.shape
    order = np.argsort(ctx, axis=1, kind="stable")
    cs = np.take_along_axis(ctx, order, 1)
    first = np.ones_like(cs, dtype=bool)
    first[:, 1:] = cs[:, 1:] != cs[:, :-1]
    m = np.zeros((n, L), bool)
    np.put_along_axis(m, order, first, 1)
    return m


class SynthIDCorpus:
    def __init__(self, X):
        s, L = span(H)
        n = len(X)
        tok = X[:, s:s + L].astype(np.int64)
        ctx = context_ids(X, H)
        keep = repetition_mask(ctx)
        with np.errstate(over="ignore"):
            tid = splitmix64(splitmix64(ctx + U64(7)) ^ (tok.astype(U64) * TOKMUL)).view(np.int64)
        rows = np.repeat(np.arange(n), L).reshape(n, L)[keep]
        t = tid[keep]
        U, idx, inv = np.unique(t, return_index=True, return_inverse=True)
        assert len(np.unique(rows * (len(U) + 1) + inv)) == len(rows), "a text scores the same pair twice"
        self.n, self.nU, self.keep = n, len(U), keep
        self.T = np.bincount(rows, minlength=n).astype(np.int64)
        self.B = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, inv)), shape=(n, len(U)))
        r, p = np.nonzero(keep)
        r, p = r[idx], p[idx]
        with np.errstate(over="ignore"):
            self.P = splitmix64(ctx[r, p] + U64(7))
            self.Q = tok[r, p].astype(U64) * TOKMUL
        self.df = np.bincount(inv, minlength=len(U))

    def score(self, keys, batch=50):
        """flags (K, depth, alpha)"""
        C = {(m, a): crit(m * np.maximum(self.T, 1), a) for m in DEPTHS for a in ALPHAS}
        out = np.zeros((len(keys), len(DEPTHS), len(ALPHAS)), np.int64)
        for b0 in range(0, len(keys), batch):
            kb = keys[b0:b0 + batch]
            g = {m: np.empty((self.nU, len(kb)), np.float32) for m in DEPTHS}
            with np.errstate(over="ignore"):
                for j, k in enumerate(kb):
                    h = splitmix64(splitmix64(U64(int(k)) ^ self.P) ^ self.Q)
                    for m in DEPTHS:
                        g[m][:, j] = popcount(h & U64((1 << m) - 1))
            for mi, m in enumerate(DEPTHS):
                G = np.asarray(self.B @ g[m])
                for ai, a in enumerate(ALPHAS):
                    out[b0:b0 + len(kb), mi, ai] = (G >= C[(m, a)][:, None]).sum(0)
        return out

    def alpha_D(self, m, a):
        N = m * np.maximum(self.T, 1)
        return float(np.mean(binom.sf(crit(N, a) - 1, N, 0.5)))


def stats(c, n, aD, a):
    D, Dp = dispersion(c, n)
    f = c / n
    q99 = binom.ppf(0.99, n, aD)
    over = int((c > q99).sum())
    return dict(pooled_over_alpha=float(f.mean() / a), alpha_D_over_alpha=aD / a, p99_over_alpha=float(np.quantile(f, .99) / a),
                max_over_alpha=float(f.max() / a), dispersion=D, dispersion_p=Dp, ideal_p99_over_alpha=float(q99 / (n * a)),
                keys_above_ideal_q99=over, keys_above_ideal_q99_p=float(binom.sf(over - 1, len(c), 0.01)))


def check():
    """Our repetition mask equals transformers' compute_context_repetition_mask on real texts."""
    import torch
    from transformers.generation.logits_process import SynthIDTextWatermarkLogitsProcessor
    proc = SynthIDTextWatermarkLogitsProcessor(ngram_len=5, keys=list(range(1, 31)), sampling_table_size=2 ** 16,
                                               sampling_table_seed=0, context_history_size=1024, device="cpu")
    out = {}
    for d, X in load_sets("e2").items():
        X = X[:300]
        ref = proc.compute_context_repetition_mask(torch.tensor(X.astype(np.int64))).numpy().astype(bool)
        ours = repetition_mask(context_ids(X, H))
        out[d] = bool(np.array_equal(ref, ours))
        print(f"check {d}: mask identical to transformers = {out[d]} (masked share {1 - ours.mean():.3f})", flush=True)
    out["ok"] = all(out.values())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, default=5000)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--out", default="results/synthid_null")
    ap.add_argument("--task", type=int, default=-1, help="array task 0..9 = (e2, e1) x DOMAINS; -1 = all")
    ap.add_argument("--merge", action="store_true", help="merge results/synthid_null/part_*.json")
    a = ap.parse_args()
    if a.merge:
        return merge(a.out)
    t_all = time.time()
    chk = check() if a.check else None
    if chk is not None and not chk["ok"]:
        print("CHECK FAILED", chk)
        sys.exit(1)
    keys = make_keys(a.K + 1, seed=2028)[1:]
    res, arr = {}, {}
    jobs = [(w, d) for w in ("e2", "e1") for d in DOMAINS]
    if a.task >= 0:
        jobs = [jobs[a.task]]
    for which in sorted(set(w for w, _ in jobs), reverse=True):
        for d, X in load_sets(which).items():
            if (which, d) not in jobs:
                continue
            t0 = time.time()
            keep_all, _, info = template_filter(X)
            res[f"{which}|filter|{d}"] = info
            for filt, Xs in (("raw", X), ("drop_all", X[keep_all])):
                n = len(Xs)
                sc = SynthIDCorpus(Xs)
                fl = sc.score(keys)
                r = dict(n=n, mean_T=float(sc.T.mean()), masked_share=float(1 - sc.keep.mean()))
                for mi, m in enumerate(DEPTHS):
                    for ai, al in enumerate(ALPHAS):
                        r[f"m{m}|{al:g}"] = stats(fl[:, mi, ai], n, sc.alpha_D(m, al), al)
                kc = Corpus(Xs, H)                                       # KGW full-hash h = 4 on the same texts
                kf, _ = kc.score(keys)
                for al, ai in zip(ALPHAS, KGW_AI):
                    r[f"kgw_h4|{al:g}"] = stats(kf[:, ai], n, realised_level(kc.T, ai), al)
                res[f"{which}|{filt}|{d}"] = r
                arr[f"{which}|{filt}|{d}|synthid"] = fl.astype(np.int32)
                arr[f"{which}|{filt}|{d}|kgw_h4"] = kf[:, KGW_AI].astype(np.int32)
                s30, s9, k4 = r["m30|0.01"], r["m9|0.01"], r["kgw_h4|0.01"]
                print(f"{which} {filt:8s} {d:8s} n={n} T={r['mean_T']:.1f} | 1e-2 p99: SynthID m30 {s30['p99_over_alpha']:.2f} "
                      f"(ideal {s30['ideal_p99_over_alpha']:.2f}, D={s30['dispersion']:.1f}) m9 {s9['p99_over_alpha']:.2f} "
                      f"(D={s9['dispersion']:.1f}) KGW h4 {k4['p99_over_alpha']:.2f} (D={k4['dispersion']:.1f}) "
                      f"| 1e-3 SynthID {r['m30|0.001']['p99_over_alpha']:.2f} KGW {r['kgw_h4|0.001']['p99_over_alpha']:.2f} "
                      f"[{time.time() - t0:.0f}s]", flush=True)
    if a.task >= 0:
        os.makedirs(a.out, exist_ok=True)
        json.dump(dict(check=chk, results=res, seconds=round(time.time() - t_all)), open(f"{a.out}/part_{a.task}.json", "w"), indent=1)
        np.savez_compressed(f"{a.out}/part_{a.task}.npz", keys=keys, **arr)
        return
    finish(res, arr, keys, chk, a, t_all)


def finish(res, arr, keys, chk, a, t_all):
    f5 = {s: {d: res[f"e2|drop_all|{d}"][s]["dispersion"] for d in DOMAINS} for s in ("m30|0.01", "kgw_h4|0.01")}
    verdict = "falsified (lottery is a short-window and template effect)" if all(
        v <= 1.5 for s in f5.values() for v in s.values()) else "not falsified"
    meta = dict(note="SynthID-Text mean-score null with idealised hash, 2026-12-05; F5 on 5000 keys", keys="make_keys(5001, seed=2028)[1:]",
                K=len(keys), depths=DEPTHS, alphas=ALPHAS, ngram_len=5, filter="drop_all (window_sweep_f5.template_filter)",
                check=chk, F5={"dispersion_e2_drop_all_1e-2": f5, "verdict": verdict}, seconds=round(time.time() - t_all))
    json.dump(dict(meta=meta, results=res), open(a.out + ".json", "w"), indent=1)
    np.savez_compressed(a.out + ".npz", keys=keys, **arr)
    print("F5", verdict, json.dumps(f5))


def merge(out):
    import glob
    res, arr, chk, sec = {}, {}, None, 0
    for f in sorted(glob.glob(f"{out}/part_*.json")):
        j = json.load(open(f))
        res.update(j["results"]); chk = j["check"] or chk; sec += j["seconds"]
        z = np.load(f.replace(".json", ".npz"))
        keys = z["keys"]
        arr.update({k: z[k] for k in z.files if k != "keys"})
    assert len(arr) == 40, f"expected 10 parts, got {len(arr) // 4}"
    finish(res, arr, keys, chk, argparse.Namespace(out=out), time.time() - sec)


if __name__ == "__main__":
    main()
