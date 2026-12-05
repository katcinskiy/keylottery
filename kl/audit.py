"""
Final experiments (PREREGISTRATION.md, section "Final experiments", fixed on 5 Dec 2026 before the runs):
the audit out of sample (F2), the defence on fresh keys (F1) and the attacks on audited keys (F4).

Per key (exact transformers lefthash colours, h = 1, rule uniq, exact binomial test):
  * audit prediction F_hat_d(k, alpha): frequent pairs F_d = pairs shared by >= 2 texts of the first half of the public
    reference set of domain d (R1); the average over texts uses the second half (R2) (Proposition 2 of the proposal);
  * counted flags on R2 (same distribution as the audit, F from R1 only) and on the unseen texts E2;
  * flags of every text of the attack pool (E1 eval texts), packed bits, at alpha = 1e-2 and 1e-3 (attack A3, offline);
  * attack A2 (oracle stealing): the adversary knows the colours of the M most frequent pairs of the public reference
    text of the domain and picks the 100 pool texts most likely to be flagged under this key; we record how many of them
    are flagged.

  python -m kl.audit --shard i --nshards S --workers W      -> results/audit/shard_<i>.npz
"""
import argparse
import json
import os
import time

import numpy as np

from .common import DOMAINS, GAMMA, make_keys
from .data import load_source
from .data_e2 import load_e2
from . import nullstats as ns

AUDIT_SEED = 2028
N_KEYS = 5000
ALPHAS = ns.ALPHAS                      # 1e-2 ... 1e-6
POOL_ALPHA_IDX = (0, 1)                 # 1e-2, 1e-3
STEAL_M = (1000, 10000)
N_PICK = 100
_G = {}


def audit_keys(n=N_KEYS):
    keys = make_keys(n + 1, seed=AUDIT_SEED)[1:]
    old = set(make_keys(1000).tolist()) | set(make_keys(1001, seed=2027).tolist())
    if os.path.exists("lab4_keys.json"):
        old |= set(json.load(open("lab4_keys.json")))
    assert not (set(keys.tolist()) & old), "audit keys overlap keys used before"
    return keys


def build():
    sets = {}
    for d in DOMAINS:
        ev, ref = load_source(d)
        h = len(ref) // 2
        sets[f"{d}/r1"], sets[f"{d}/r2"], sets[f"{d}/e1"], sets[f"{d}/e2"] = ref[:h], ref[h:], ev, load_e2(d)
    ts = ns.TextSets(sets, 1)
    crit = ns.crit_table()
    tail, off = ns.tail_table()
    P = dict(ts=ts, crit=crit, tail=tail, off=off, F={}, TR={}, steal={}, Kst={})
    for d in DOMAINS:
        F = (np.asarray(ts.B[f"{d}/r1"].sum(axis=0)).ravel() >= 2).astype(np.float32)
        P["F"][d] = F
        Tr2 = np.asarray(ts.B[f"{d}/r2"].sum(axis=1)).ravel()
        P["TR"][d] = (Tr2 - np.asarray(ts.B[f"{d}/r2"] @ F).ravel()).astype(np.int64)
        df = np.asarray(ts.B[f"{d}/r1"].sum(axis=0)).ravel() + np.asarray(ts.B[f"{d}/r2"].sum(axis=0)).ravel()
        order = np.argsort(-df, kind="stable")
        for M in STEAL_M:
            m = np.zeros(len(ts.U), np.float32)
            m[order[:M]] = 1.0
            P["steal"][(d, M)] = m
            P["Kst"][(d, M)] = np.asarray(ts.B[f"{d}/e1"] @ m).ravel().astype(np.int64)
    return P


def flags(P, s, g):
    ts, crit = P["ts"], P["crit"]
    G = np.asarray(ts.B[s] @ g).ravel()
    T = np.asarray(ts.B[s].sum(axis=1)).ravel().astype(np.int64)
    return (G[:, None] >= crit[np.minimum(T, ns.TMAX)]) & (T[:, None] > 0), G, T


def per_key(P, g):
    ts, crit, tail, off = P["ts"], P["crit"], P["tail"], P["off"]
    out = dict(pred=np.zeros((len(DOMAINS), len(ALPHAS))), f_r2=np.zeros((len(DOMAINS), len(ALPHAS)), np.int32),
               f_e2=np.zeros((len(DOMAINS), len(ALPHAS)), np.int32),
               a2=np.zeros((len(DOMAINS), len(STEAL_M), len(POOL_ALPHA_IDX)), np.int16), pool=[])
    for di, d in enumerate(DOMAINS):
        # audit prediction on R2 with F from R1
        T = np.asarray(ts.B[f"{d}/r2"].sum(axis=1)).ravel().astype(np.int64)
        SF = np.asarray(ts.B[f"{d}/r2"] @ (g * P["F"][d])).ravel().astype(np.int64)
        m = np.clip(crit[np.minimum(T, ns.TMAX)] - SF[:, None], -off, ns.TMAX + 1)
        p = tail[np.clip(P["TR"][d], 0, ns.TMAX)[:, None], m + off]
        out["pred"][di] = np.where(T[:, None] > 0, p, 0.0).mean(0)
        out["f_r2"][di] = flags(P, f"{d}/r2", g)[0].sum(0)
        out["f_e2"][di] = flags(P, f"{d}/e2", g)[0].sum(0)
        fl, G, T1 = flags(P, f"{d}/e1", g)
        out["pool"].append(np.packbits(fl[:, list(POOL_ALPHA_IDX)].T, axis=1))
        for mi, M in enumerate(STEAL_M):
            S = np.asarray(ts.B[f"{d}/e1"] @ (g * P["steal"][(d, M)])).ravel().astype(np.int64)
            Rn = np.clip(T1 - P["Kst"][(d, M)], 0, ns.TMAX)
            for ai, a in enumerate(POOL_ALPHA_IDX):
                need = np.clip(crit[np.minimum(T1, ns.TMAX), a] - S, -off, ns.TMAX + 1)
                score = np.where(T1 > 0, tail[Rn, need + off], 0.0)
                pick = np.argsort(-score, kind="stable")[:N_PICK]
                out["a2"][di, mi, ai] = int(fl[pick, a].sum())
    out["pool"] = np.stack(out["pool"])             # (domains, 2 alphas, bytes)
    return out


def _init():
    import torch
    torch.set_num_threads(1)


def _work(idx):
    return [(i, per_key(_G["P"], _G["col"].green(int(_G["keys"][i]), GAMMA).astype(np.float32))) for i in idx]


def realised_alpha(P, s):
    """alpha_D: mean over texts of the exact test's realised level P(Bin(T, gamma) >= c_alpha(T))."""
    T = np.minimum(np.asarray(P["ts"].B[s].sum(axis=1)).ravel().astype(np.int64), ns.TMAX)
    m = P["crit"][T]
    return P["tail"][T[:, None], m + P["off"]].mean(0)


def main():
    import multiprocessing as mp
    from .common import Colourer
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    ap.add_argument("--nshards", type=int, default=10)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    ap.add_argument("--keys", type=int, default=N_KEYS)
    ap.add_argument("--backend", default="lefthash")
    ap.add_argument("--out", default="results/audit")
    args = ap.parse_args()
    t0 = time.time()
    _init()
    keys = audit_keys(args.keys)
    idx = np.array_split(np.arange(len(keys)), args.nshards)[args.shard]
    P = build()
    print(f"shard {args.shard}/{args.nshards}: keys {idx[0]}..{idx[-1]}; {len(P['ts'].U):,} pairs; "
          f"build {time.time() - t0:.0f}s; workers {args.workers}", flush=True)
    _G.update(P=P, keys=keys, col=Colourer(P["ts"].U, 1, backend=args.backend))
    jobs = [idx[i:i + 4] for i in range(0, len(idx), 4)]
    res = {}
    with mp.get_context("fork").Pool(args.workers, initializer=_init) as pool:
        for j, r in enumerate(pool.imap_unordered(_work, jobs)):
            res.update(dict(r))
            if (j + 1) % max(1, len(jobs) // 10) == 0:
                print(f"  {len(res)}/{len(idx)} keys, {time.time() - t0:.0f}s", flush=True)
    os.makedirs(args.out, exist_ok=True)
    o = [res[i] for i in idx]
    np.savez_compressed(f"{args.out}/shard_{args.shard:02d}.npz", idx=idx, keys=keys[idx],
                        pred=np.stack([x["pred"] for x in o]), f_r2=np.stack([x["f_r2"] for x in o]),
                        f_e2=np.stack([x["f_e2"] for x in o]), a2=np.stack([x["a2"] for x in o]),
                        pool=np.stack([x["pool"] for x in o]))
    if args.shard == 0:
        meta = dict(domains=DOMAINS, alphas=ALPHAS.tolist(), pool_alphas=[float(ALPHAS[a]) for a in POOL_ALPHA_IDX],
                    steal_M=list(STEAL_M), n_pick=N_PICK, key_seed=AUDIT_SEED, n_keys=len(keys), backend=args.backend,
                    n={s: int(P["ts"].n[s]) for s in P["ts"].names},
                    F_size={d: int(P["F"][d].sum()) for d in DOMAINS},
                    alpha_D={s: realised_alpha(P, s).tolist() for s in P["ts"].names},
                    pool_T={d: np.asarray(P["ts"].B[f"{d}/e1"].sum(axis=1)).ravel().astype(int).tolist() for d in DOMAINS})
        json.dump(meta, open(f"{args.out}/meta.json", "w"))
    print(f"saved shard {args.shard}; {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
