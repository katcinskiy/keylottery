"""
95% interval of the 1-in-100 key (Section 5.2 and Appendix C of the paper).

The 1-in-100 key is the 99th percentile over keys of the per-key false-positive rate. Its interval is the
distribution-free interval for a quantile: with K keys, the number of keys below the 99th percentile is
Binomial(K, 0.99), so the interval is [x_(l), x_(u)] for the order statistics x_(1) <= ... <= x_(K) of the per-key
rates, with l and u taken from the 2.5% and 97.5% points of that law.

  python explore/quantile_interval.py [--run results/screen_h1_lefthash_K1000] [--alpha 1e-3] [--rule uniq]
"""
import argparse
import json

import numpy as np
from scipy.stats import binom


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="results/screen_h1_lefthash_K1000")
    ap.add_argument("--alpha", type=float, default=1e-3)
    ap.add_argument("--rule", default="uniq")
    a = ap.parse_args()
    A, m = np.load(a.run + ".npz"), json.load(open(a.run + ".json"))
    S, R, AL = m["sets"], m["rules"], m["alphas"]
    K = A["bflags"].shape[0]
    lo, hi = int(binom.ppf(0.025, K, 0.99)), int(binom.ppf(0.975, K, 0.99)) + 1          # ranks, counted from 1
    cover = binom.cdf(hi - 1, K, 0.99) - binom.cdf(lo - 1, K, 0.99)
    print(f"{K} keys, alpha = {a.alpha:g}, rule {a.rule}: order statistics {lo} and {hi}, coverage {cover:.3f}")
    for s in S:
        if not s.endswith("/e2"):
            continue
        x = np.sort(A["bflags"][:, S.index(s), R.index(a.rule), AL.index(a.alpha)] / m["n"][s] / a.alpha)
        print(f"  {s[:-3]:8s} 1-in-100 key {np.quantile(x, 0.99):6.2f}   95% interval [{x[lo - 1]:.2f}, {x[hi - 1]:.2f}]")


if __name__ == "__main__":
    main()
