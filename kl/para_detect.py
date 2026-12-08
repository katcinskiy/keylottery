"""
Detection after the paraphrase attack (PREREGISTRATION.md 12a): rule uniq, h = 1, exact binomial test.

  python -m kl.para_detect --gen data/gen_power_0.npz --para data/para_d1_0 --out results/adaptive_d1_0.json
For every key: TPR with no attack, after the vanilla paraphrase and after the adaptive paraphrase, on the same texts.
"""
import argparse
import json
import os

import numpy as np

from .common import START, VOCAB_SIZE, Colourer
from . import nullstats as ns
from .power import detect_rows

ALPHAS = np.array([1e-2, 1e-3])
MODES = ["vanilla", "adaptive"]
NEW_TOKENS = 200


def detect_var(seqs, key, backend="lefthash"):
    """uniq rule for texts of different length. seqs: list of 1-D id arrays; the first token is context only.
    Returns green count G and number of scored (distinct) pairs T per text."""
    codes = [np.unique(s[:-1].astype(np.int64) * VOCAB_SIZE + s[1:]) if len(s) > 1 else np.zeros(0, np.int64)
             for s in seqs]
    U = np.unique(np.concatenate(codes))
    green = Colourer(U, 1, backend=backend).green(int(key))
    G = np.array([green[np.searchsorted(U, c)].sum() for c in codes], dtype=np.int64)
    return G, np.array([len(c) for c in codes], dtype=np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", required=True)
    ap.add_argument("--para", required=True, help="prefix of the kl.paraphrase output")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    d = np.load(args.gen)
    ids, P = d["ids"].astype(np.int64), int(d["prompt_len"])
    para = {m: np.load(f"{args.para}_{m}.npz") for m in MODES}
    rows_all = para[MODES[0]]["row"]
    assert all(np.array_equal(para[m]["row"], rows_all) for m in MODES)
    seqs = {}
    for m in MODES:
        off = np.concatenate([[0], np.cumsum(para[m]["lens"])])
        seqs[m] = [para[m]["flat"][off[i]:off[i + 1]][:ns.TMAX + 1] for i in range(len(rows_all))]
    crit = ns.crit_table(alphas=ALPHAS)
    out, per_text = [], {}
    for n_key, k in enumerate(sorted(set(d["key"][rows_all].tolist()))):
        sel = np.flatnonzero(d["key"][rows_all] == k)
        rows = rows_all[sel]
        GT = {"none": detect_var(list(ids[rows, P - 1:P + NEW_TOKENS]), k)}
        if n_key == 0:                                   # the new scorer must agree with the one of kl.power
            G0, T0 = detect_rows(ids[rows, P - START:P + NEW_TOKENS], k, np.array([0]), np.array([0.0]), [])
            assert np.array_equal(G0["uniq"], GT["none"][0]) and np.array_equal(T0["uniq"], GT["none"][1])
        for m in MODES:
            GT[m] = detect_var([seqs[m][i] for i in sel], k)
        for m, (G, T) in GT.items():
            flag = (G[:, None] >= crit[np.minimum(T, ns.TMAX)]) & (T[:, None] > 0)          # (n, alphas)
            per_text[f"{k}|{m}"] = np.stack([G, T])
            out.append(dict(key=int(k), delta=float(d["delta"][rows[0]]), attack=m, n=int(len(rows)),
                            tpr={f"{a:g}": float(flag[:, j].mean()) for j, a in enumerate(ALPHAS)},
                            mean_T=float(T.mean()), mean_z=float(ns.z_of(G, np.maximum(T, 1)).mean()),
                            frac_end_marker=None if m == "none" else float(para[m]["ended"][sel].mean()),
                            frac_finished=None if m == "none" else float(para[m]["finished"][sel].mean())))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(dict(rows=out, alphas=ALPHAS.tolist(), gen=args.gen, para=args.para,
                   meta={m: json.load(open(f"{args.para}_{m}.json")) for m in MODES}), open(args.out, "w"))
    np.savez_compressed(args.out.replace(".json", "_GT.npz"), **per_text)
    for m in ["none"] + MODES:
        r = [x for x in out if x["attack"] == m]
        print(f"{m:9s} keys {len(r)}  TPR@1e-2 {np.mean([x['tpr']['0.01'] for x in r]):.3f}  "
              f"TPR@1e-3 {np.mean([x['tpr']['0.001'] for x in r]):.3f}  mean T {np.mean([x['mean_T'] for x in r]):.0f}")


if __name__ == "__main__":
    main()
