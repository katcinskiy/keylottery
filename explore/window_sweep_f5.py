"""
F5 preview and KGW schemes with a short effective context, idealised hash (prf).  EXPLORATORY / POST HOC,
not pre-registered.  Builds on explore/window_sweep.py (imported, not changed); same keys, texts, test.

Part 1 -- template filter (preview of the proposal's F5).
  Two texts of the same set share a span if some run of 32 consecutive tokens of their 204-token windows is
  identical (any of the 173 offsets; repeats inside one text do not count).  Matches are found with a 64-bit
  rolling hash and then verified token by token (a hash collision would abort the run).
  Decided BEFORE looking at any filtered number:
    * primary filter "drop_all": every text that shares a 32-token span with another text is removed (the whole
      cluster).  Reasons: (1) F5 reads "once files sharing a 32-token span are removed"; (2) F5 is a refutation
      test of our claim, so it gets the stricter filter; (3) keeping one representative is arbitrary and keeps one
      copy of every template, whose sub-32-token pieces (licence lines, stub phrases) still repeat in other texts.
    * secondary "keep_one" (sensitivity only): per connected cluster, the text with the lowest index stays.
  Then the full-hash prf model of window_sweep.py at h = 4 and h = 8 on the remaining n texts: p99/alpha, max/alpha,
  index of dispersion D at alpha = 1e-2, 1e-3, ideal-key floor at the new n.  F5 question: D(1e-2) <= 1.5 everywhere?

Part 2 -- KGW schemes whose green list depends on ONE anchor token of the window (h = 4 = context_width).
  Read from transformers 5.18 (generation/logits_process.py, generation/watermarking.py, offline uv cache):
    * selfhash: window = the last context_width tokens INCLUDING the token being scored;
      seed = min_i key * (table[x_i]+1) * (table[x_t]+1), table = key-seeded randperm(1_000_003), so the seed (and the
      green list) depends on (key, anchor token, x_t) with anchor = argmin of a key-dependent rank over the window.
      Detector: n-grams of length context_width (prefix = the whole n-gram), each distinct n-gram scored once
      (ignore_repeated_ngrams=True).
    * lefthash with context_width > 1: seed = key * x_{t-1} (only the last token is used!), detector n-grams of
      length context_width + 1.  Included as "lefthash4".
    * minhash is not in transformers; it is lm-watermarking's minhash_prf (Kirchenbauer et al. 2023b):
      seed = min_i hashint(key * x_i) over the context_width tokens BEFORE x_t, n-grams of length context_width + 1.
  Idealised model implemented here (prf): rank_k(v) = splitmix64(splitmix64(k ^ RANK_SALT) ^ v * RANK_MUL) for every
  vocabulary token v (a random min-wise ranking per key); anchor = argmin over the window of rank_k; colour of the
  scored token t = kl.common prf colour with context = anchor, i.e. exactly the h = 1 prf colour of the pair (anchor, t).
  (In transformers the int64 product key*a*b wraps for 31-bit keys, so the ranking also depends on x_t; colours of
  different targets are independent anyway and, for one target, any random ranking gives the same joint law, so the
  null distribution is the same.)  Windows (offsets from the scored position t): selfhash4 (-3..0), minhash4 (-4..-1),
  lefthash4 (-1).  Scored positions 4..203 (T <= 200) as everywhere.
  Two dedup rules: "ngram" = the transformers detector (distinct n-grams; colours of two different n-grams with the
  same (anchor, t) coincide), "seed" = Three Bricks proper (each distinct (anchor, t) per text once; T depends on the
  key).  For lefthash4 the seed rule is exactly h = 1 uniq, which is used as a check, not reported again.
  Run on the raw sets and on the drop_all-filtered sets.

Checks (any failure -> exit code 1): full-hash h = 4, 8 flags on the raw sets equal results/window_sweep_prf.npz;
anchored path with window (-1,) and 1-token tuples equals h = 1 of the sweep (first 100 keys); lefthash4 seed rule
equals h = 1 uniq (first 100 keys); a pure-Python brute force (exact tuples, Python sets, Python-int splitmix64,
kl.common.prf_ranks) gives the same per-text T and green counts for selfhash4 / minhash4, both rules (120 texts x
2 keys); the stats helper for key-dependent T equals window_sweep.summarise on a fixed-T cell; the filtered sets
share no 32-token span.

Run from the project root (about 15-20 min on 10 processes):
  uv run --quiet --no-project --with numpy,scipy python explore/window_sweep_f5.py [--workers 10]
Outputs: results/window_sweep_f5_prf.json (summary), results/window_sweep_f5_prf.npz (per-key flags, zbar).
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse, json, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.stats import binom

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), "explore"))
from kl.common import VOCAB_SIZE, START, WINDOW, GAMMA, DOMAINS, make_keys, prf_ranks
from window_sweep import (Corpus, splitmix64, summarise, dispersion, realised_level, load_sets, load_decoder,
                          U64, CRIT, REPORT_ALPHAS, AI, GREEN_CUT)

SPAN = 32
RANK_SALT, RANK_MUL = 0xD1B54A32D192ED03, 0x9FB21C651E98DF25
SCHEMES = {                       # name: (tuple length h of the detector's n-gram minus 1, window offsets, seed rule)
    "lefthash4": (4, (-1,), False),
    "selfhash4": (3, (-3, -2, -1, 0), True),
    "minhash4": (4, (-4, -3, -2, -1), True),
}
SWEEP = "results/window_sweep_prf.npz"


# ------------------------------------------------------------------ part 1: shared 32-token spans

def shared_spans(X, m=SPAN):
    """(texts, group) pairs for every m-token span present in >= 2 texts of X; verified token by token."""
    X = np.ascontiguousarray(X, dtype=np.int64)
    n, W = X.shape
    L = W - m + 1
    with np.errstate(over="ignore"):
        H = np.zeros((n, L), U64)
        for j in range(m):
            H = splitmix64(H * U64(VOCAB_SIZE + 1) + X[:, j:j + L].astype(U64) + U64(1))
    h, rows, pos = H.ravel(), np.repeat(np.arange(n), L), np.tile(np.arange(L), n)
    o = np.lexsort((rows, h))
    h, rows, pos = h[o], rows[o], pos[o]
    keep = np.r_[True, (h[1:] != h[:-1]) | (rows[1:] != rows[:-1])]      # one entry per (span, text)
    h, rows, pos = h[keep], rows[keep], pos[keep]
    gid = np.cumsum(np.r_[True, h[1:] != h[:-1]]) - 1
    sh = np.bincount(gid)[gid] >= 2
    rows, pos, gid = rows[sh], pos[sh], gid[sh]
    if len(gid) == 0:
        return rows, gid, 0
    first = np.r_[True, gid[1:] != gid[:-1]]
    gid = np.cumsum(first) - 1                                             # groups 0..G-1
    fi = np.flatnonzero(first)[gid]                                        # first member of each entry's group
    bad = 0
    ar = np.arange(m)
    for b0 in range(0, len(gid), 100_000):                                 # exact token comparison
        s = slice(b0, b0 + 100_000)
        A = X[rows[s, None], pos[s, None] + ar]
        B = X[rows[fi[s], None], pos[fi[s], None] + ar]
        bad += int((A != B).any(1).sum())
    if bad:
        raise RuntimeError(f"{bad} 64-bit hash collisions among {m}-token spans")
    return rows, gid, int(gid.max() + 1)


def template_filter(X):
    """Masks of kept texts for drop_all and keep_one, plus cluster statistics."""
    n = len(X)
    rows, gid, G = shared_spans(X)
    involved = np.zeros(n, bool)
    involved[rows] = True
    keep_all = ~involved
    keep_one = keep_all.copy()
    ncomp, largest = 0, 0
    if G:
        A = sp.csr_matrix((np.ones(len(rows)), (rows, gid)), shape=(n, G))
        g = sp.bmat([[None, A], [A.T, None]]).tocsr()
        _, lab = connected_components(g, directed=False)
        lab = lab[:n]
        comps = np.unique(lab[involved])
        ncomp = len(comps)
        sizes = np.bincount(lab[involved])
        largest = int(sizes.max())
        rep = np.full(lab.max() + 1, -1)
        for i in np.flatnonzero(involved)[::-1]:                           # lowest index wins
            rep[lab[i]] = i
        keep_one[rep[comps]] = True
    info = dict(n=n, shared_texts=int(involved.sum()), clusters=ncomp, largest_cluster=largest,
                distinct_shared_spans=G, drop_all_removed=int(involved.sum()), drop_all_n=int(keep_all.sum()),
                keep_one_removed=int(n - keep_one.sum()), keep_one_n=int(keep_one.sum()))
    for name, mask in (("drop_all", keep_all), ("keep_one", keep_one)):  # filtered sets must share no span
        r2, _, G2 = shared_spans(X[mask])
        info[f"{name}_residual_shared_texts"] = int(len(np.unique(r2)))
    return keep_all, keep_one, info


# ------------------------------------------------------------------ part 2: anchored schemes

class AnchoredCorpus(Corpus):
    """Distinct detector n-grams (Corpus with tuple length h) whose colour is the prf colour of (anchor, token)."""

    def __init__(self, X, h, win):
        super().__init__(X, h)
        r, p = self.rep_row, self.rep_pos + self.start
        Xi = X.astype(np.int64)
        self.W = np.stack([Xi[r, p + o] for o in win], 1)               # window tokens of every distinct n-gram
        self.tok = Xi[r, p]
        self.PV = splitmix64(np.arange(VOCAB_SIZE, dtype=U64) + U64(7))  # prf context part, context = anchor id
        self.vocab = np.arange(VOCAB_SIZE, dtype=U64)
        self.e_row = np.repeat(np.arange(self.n), np.diff(self.B.indptr))
        self.e_col = self.B.indices.astype(np.int64)
        rt = self.e_row * VOCAB_SIZE + self.tok[self.e_col]               # (text, scored token) of every entry
        _, inv, cnt = np.unique(rt, return_inverse=True, return_counts=True)
        self.m_idx = np.flatnonzero(cnt[inv] >= 2)                       # only these entries can share (anchor, t)
        self.m_rt = rt[self.m_idx]
        self.m_row = self.e_row[self.m_idx]
        self.m_col = self.e_col[self.m_idx]
        self.m_cnt = np.bincount(self.m_row, minlength=self.n)

    def colour(self, k):
        with np.errstate(over="ignore"):
            if self.W.shape[1] == 1:
                a = self.W[:, 0]
            else:
                R = splitmix64(splitmix64(U64(int(k)) ^ U64(RANK_SALT)) ^ (self.vocab * U64(RANK_MUL)))
                a = self.W[np.arange(self.nU), np.argmin(R[self.W], axis=1)]
            b = splitmix64(splitmix64(U64(int(k)) ^ self.PV[a]) ^ self.Q)
        return a, ((b % U64(VOCAB_SIZE)) < U64(GREEN_CUT)).astype(np.float32)

    def seed_dedup(self, a, g, G):
        """Per text: number of distinct (anchor, t) and green count among them, from the n-gram counts G."""
        code = self.m_rt * VOCAB_SIZE + a[self.m_col]
        _, ui = np.unique(code, return_index=True)
        ur = self.m_row[ui]
        T2 = self.T - self.m_cnt + np.bincount(ur, minlength=self.n)
        G2 = (G - np.bincount(self.m_row, weights=g[self.m_col], minlength=self.n)
              + np.bincount(ur, weights=g[self.m_col[ui]], minlength=self.n))
        return T2, np.rint(G2)

    def score_both(self, keys, seed=True):
        n, K = self.n, len(keys)
        crit = CRIT[np.minimum(self.T, CRIT.shape[0] - 1)]
        sd = np.sqrt(GAMMA * (1 - GAMMA) * self.T)
        out = dict(ngram_flags=np.zeros((K, crit.shape[1]), np.int64), ngram_zbar=np.zeros(K))
        if seed:
            out.update(seed_flags=np.zeros((K, crit.shape[1]), np.int64), seed_zbar=np.zeros(K),
                       seed_meanT=np.zeros(K), seed_alphaD=np.zeros((K, len(AI))))
        for j, k in enumerate(keys):
            a, g = self.colour(k)
            G = np.asarray(self.B @ g, dtype=np.float64)
            out["ngram_flags"][j] = (G[:, None] >= crit).sum(0)
            out["ngram_zbar"][j] = ((G - GAMMA * self.T) / sd).mean()
            if seed:
                T2, G2 = self.seed_dedup(a, g, G)
                c2 = CRIT[np.minimum(T2, CRIT.shape[0] - 1)]
                out["seed_flags"][j] = (G2[:, None] >= c2).sum(0)
                out["seed_zbar"][j] = ((G2 - GAMMA * T2) / np.sqrt(GAMMA * (1 - GAMMA) * T2)).mean()
                out["seed_meanT"][j] = T2.mean()
                out["seed_alphaD"][j] = [realised_level(T2, ai) for ai in AI]
        return out


def alpha_stats(flags, n, aDs):
    """The 'alphas' block of window_sweep.summarise for a given realised level per alpha (key-dependent T)."""
    K = flags.shape[0]
    rng = np.random.default_rng(0)
    res = {}
    for a, ai, aD in zip(REPORT_ALPHAS, AI, aDs):
        c = flags[:, ai]
        f = c / n
        q99 = binom.ppf(0.99, n, aD)
        sims = rng.binomial(n, aD, size=(2000, K))
        band = np.quantile(np.quantile(sims, 0.99, axis=1) / (n * a), [0.025, 0.975])
        D, Dp = dispersion(c, n)
        over = int((c > q99).sum())
        res[str(a)] = dict(
            pooled_over_alpha=float(f.mean() / a), alpha_D_over_alpha=aD / a,
            median_over_alpha=float(np.median(f) / a),
            p99_over_alpha=float(np.quantile(f, 0.99) / a), max_over_alpha=float(f.max() / a),
            dispersion=D, dispersion_p=Dp,
            ideal_p99_over_alpha=float(q99 / (n * a)), ideal_p99_band95=[float(band[0]), float(band[1])],
            keys_above_ideal_q99=over, keys_above_ideal_q99_p=float(binom.sf(over - 1, K, 0.01)))
    return res


# ------------------------------------------------------------------ independent brute force

M64 = (1 << 64) - 1


def _sm64(x):
    x = (x + 0x9E3779B97F4A7C15) & M64
    z = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
    return z ^ (z >> 31)


def brute(X, keys, h, win):
    """Per key and text: (T, G) of the n-gram rule and of the seed rule, with Python sets and Python ints."""
    out = np.zeros((len(keys), len(X), 4), np.int64)
    for j, k in enumerate(keys):
        salt = _sm64(int(k) ^ RANK_SALT)
        rank = {}
        for i, x in enumerate(X.tolist()):
            seen_ng, seen_sd = set(), set()
            for p in range(max(START, h), WINDOW):
                ng = tuple(x[p - h:p + 1])
                if ng in seen_ng:
                    continue
                seen_ng.add(ng)
                w = [x[p + o] for o in win]
                for v in w:
                    if v not in rank:
                        rank[v] = _sm64(salt ^ ((v * RANK_MUL) & M64))
                a = min(w, key=rank.__getitem__)
                g = int(int(prf_ranks(int(k), a, x[p])) < GREEN_CUT)
                out[j, i, 0] += 1
                out[j, i, 1] += g
                if (a, x[p]) not in seen_sd:
                    seen_sd.add((a, x[p]))
                    out[j, i, 2] += 1
                    out[j, i, 3] += g
    return out


# ------------------------------------------------------------------ one (text set, domain) task

def run_task(which, d, K):
    t_task = time.time()
    keys = make_keys(K + 1, seed=2027)[1:]
    X = load_sets(which)[d]
    decode = load_decoder()
    ref = np.load(SWEEP)
    res, arr, checks = {}, {}, {}

    def log(msg):
        print(f"[{which} {d} {time.time() - t_task:5.0f}s] {msg}", flush=True)

    keep_all, keep_one, info = template_filter(X)
    checks["filtered_sets_share_no_span"] = info["drop_all_residual_shared_texts"] == 0 and info["keep_one_residual_shared_texts"] == 0
    res[f"{which}|filter|{d}"] = info
    log(f"filter: n={info['n']} shared={info['shared_texts']} clusters={info['clusters']} largest={info['largest_cluster']} "
        f"-> drop_all n={info['drop_all_n']}, keep_one n={info['keep_one_n']}")

    # part 1: full-hash prf at h = 4, 8
    for h in (4, 8):
        corp = Corpus(X, h)
        flags, _ = corp.score(keys)
        same = np.array_equal(flags, ref[f"{which}|h{h}|{d}|flags"][:len(keys)])
        checks[f"raw_h{h}_equals_sweep"] = bool(same)
        for filt, mask in (("drop_all", keep_all), ("keep_one", keep_one)):
            corp = Corpus(X[mask], h)
            flags, zbar = corp.score(keys)
            s = summarise(corp, flags, zbar, decode)
            if filt == "drop_all" and h == 4:                            # stats helper == summarise on fixed T
                aDs = [realised_level(corp.T, ai) for ai in AI]
                checks["alpha_stats_equals_summarise"] = alpha_stats(flags, corp.n, aDs) == s["alphas"]
            res[f"{which}|f5_{filt}|h{h}|{d}"] = s
            arr[f"{which}|f5_{filt}|h{h}|{d}|flags"] = flags.astype(np.int32)
            arr[f"{which}|f5_{filt}|h{h}|{d}|zbar"] = zbar.astype(np.float32)
            a2, a3 = s["alphas"]["0.01"], s["alphas"]["0.001"]
            log(f"full h={h} {filt:8s} n={corp.n} 1e-2 p99={a2['p99_over_alpha']:.2f} (ideal {a2['ideal_p99_over_alpha']:.2f}) "
                f"D={a2['dispersion']:.2f} | 1e-3 p99={a3['p99_over_alpha']:.2f} D={a3['dispersion']:.2f}")

    # checks of the anchored path
    k100 = keys[:100]
    c1 = AnchoredCorpus(X, 1, (-1,))
    o1 = c1.score_both(k100, seed=False)
    checks["anchored_window1_equals_h1"] = bool(np.array_equal(o1["ngram_flags"], ref[f"{which}|h1|{d}|flags"][:len(k100)]))
    c4 = AnchoredCorpus(X, 4, (-1,))
    o4 = c4.score_both(k100, seed=True)
    checks["lefthash4_seed_rule_equals_h1"] = bool(np.array_equal(o4["seed_flags"], ref[f"{which}|h1|{d}|flags"][:len(k100)]))
    Xs = X[:120]
    for name in ("selfhash4", "minhash4"):
        h, win, _ = SCHEMES[name]
        cs = AnchoredCorpus(Xs, h, win)
        bf = brute(Xs, keys[:2], h, win)
        ok = True
        for j, k in enumerate(keys[:2]):
            a, g = cs.colour(k)
            G = np.asarray(cs.B @ g, dtype=np.float64)
            T2, G2 = cs.seed_dedup(a, g, G)
            ok &= np.array_equal(cs.T, bf[j, :, 0]) and np.array_equal(G, bf[j, :, 1])
            ok &= np.array_equal(T2, bf[j, :, 2]) and np.array_equal(G2, bf[j, :, 3])
        checks[f"brute_{name}"] = bool(ok)
    log(f"checks: {checks}")

    # part 2: anchored schemes on raw and drop_all-filtered sets
    for filt, mask in (("raw", np.ones(len(X), bool)), ("drop_all", keep_all)):
        for name, (h, win, seed) in SCHEMES.items():
            corp = AnchoredCorpus(X[mask], h, win)
            o = corp.score_both(keys, seed=seed)
            s = summarise(corp, o["ngram_flags"], o["ngram_zbar"], decode, top=0)
            s["note"] = "var_pred/var_ratio assume independent n-gram colours, which these schemes violate"
            res[f"{which}|{name}|ngram|{filt}|{d}"] = s
            arr[f"{which}|{name}|ngram|{filt}|{d}|flags"] = o["ngram_flags"].astype(np.int32)
            arr[f"{which}|{name}|ngram|{filt}|{d}|zbar"] = o["ngram_zbar"].astype(np.float32)
            msg = (f"{name} {filt:8s} ngram 1e-2 p99={s['alphas']['0.01']['p99_over_alpha']:.2f} "
                   f"D={s['alphas']['0.01']['dispersion']:.1f} pooled={s['alphas']['0.01']['pooled_over_alpha']:.2f}")
            if seed:
                aD = o["seed_alphaD"].mean(0)
                s2 = dict(n=corp.n, mean_T=float(o["seed_meanT"].mean()), mean_T_ngram=float(corp.T.mean()),
                          n_var_meas=float(o["seed_zbar"].var(ddof=1) * corp.n), mean_zbar=float(o["seed_zbar"].mean()),
                          alphas=alpha_stats(o["seed_flags"], corp.n, aD))
                res[f"{which}|{name}|seed|{filt}|{d}"] = s2
                arr[f"{which}|{name}|seed|{filt}|{d}|flags"] = o["seed_flags"].astype(np.int32)
                arr[f"{which}|{name}|seed|{filt}|{d}|zbar"] = o["seed_zbar"].astype(np.float32)
                msg += (f" | seed 1e-2 p99={s2['alphas']['0.01']['p99_over_alpha']:.2f} D={s2['alphas']['0.01']['dispersion']:.1f} "
                        f"pooled={s2['alphas']['0.01']['pooled_over_alpha']:.2f} T={s2['mean_T']:.1f}")
            log(msg)
    return which, d, res, arr, checks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--texts", default="e2,e1")
    ap.add_argument("--K", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--out", default="results/window_sweep_f5_prf")
    args = ap.parse_args()
    t0 = time.time()
    tasks = [(w, d) for w in args.texts.split(",") for d in DOMAINS]
    res, arr, checks = {}, {}, {}
    with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as ex:
        futs = [ex.submit(run_task, w, d, args.K) for w, d in tasks]
        for f in futs:
            w, d, r, a, c = f.result()
            res.update(r)
            arr.update(a)
            checks[f"{w}|{d}"] = c
    ok = all(all(c.values()) for c in checks.values())
    meta = dict(note="EXPLORATORY / POST HOC (20 Oct 2026): F5 preview (32-token template filter) and anchored KGW schemes; "
                     "idealised hash (prf); not pre-registered",
                backend="prf", rule="uniq (ngram or seed dedup, see keys)", test="exact binomial", gamma=GAMMA,
                keys="make_keys(1001, seed=2027)[1:]", K=args.K, texts=args.texts.split(","),
                span_filter=dict(span=SPAN, primary="drop_all: remove every text sharing an exact 32-token span with "
                                 "another text of the same set", secondary="keep_one: lowest-index text per cluster"),
                schemes={k: dict(tuple_h=v[0], window_offsets=list(v[1])) for k, v in SCHEMES.items()},
                anchor_model="anchor = argmin over the window of rank_k(v) = splitmix64(splitmix64(k ^ RANK_SALT) ^ v*RANK_MUL); "
                             "colour = kl.common prf colour of (context=anchor, token)",
                source="transformers 5.18 WatermarkLogitsProcessor/WatermarkDetector (selfhash, lefthash); "
                       "lm-watermarking minhash_prf (minhash)",
                checks=checks, checks_ok=ok, seconds=round(time.time() - t0, 1))
    json.dump(dict(meta=meta, results=res), open(args.out + ".json", "w"), indent=1, ensure_ascii=False)
    np.savez_compressed(args.out + ".npz", keys=make_keys(args.K + 1, seed=2027)[1:], **arr)
    print(f"wrote {args.out}.json/.npz in {time.time() - t0:.0f}s; checks ok = {ok}")
    if not ok:
        print("CHECK FAILED:", json.dumps(checks, indent=1))
        sys.exit(1)


if __name__ == "__main__":
    main()
