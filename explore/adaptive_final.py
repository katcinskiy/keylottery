"""
Adaptive paraphrase attack, audited vs random keys (PREREGISTRATION.md 12a, fixed before the runs).
Mean TPR per group with no attack / vanilla / adaptive paraphrase, and Delta = TPR(random) - TPR(audited) with a 95%
bootstrap CI over keys, at alpha in {1e-3, 1e-2} and delta in {1, 2}; rule uniq, exact test.
  python explore/adaptive_final.py   -> results/adaptive_final.json
"""
import glob, json
import numpy as np

keys = json.load(open("results/power_keys.json"))
aud, rnd = set(map(int, keys["audited"])), set(map(int, keys["random"]))
out = {}
for dl in (1, 2):
    files = sorted(glob.glob(f"results/adaptive_d{dl}_[0-9].json"))
    if not files:
        continue
    rows = [r for f in files for r in json.load(open(f))["rows"]]
    meta = [json.load(open(f))["meta"] for f in files]
    assert {r["key"] for r in rows} == aud | rnd, "missing keys"
    assert all(abs(r["delta"] - dl) < 1e-9 for r in rows)
    rng = np.random.default_rng(0)
    for attack in ("none", "vanilla", "adaptive"):
        for al in ("0.001", "0.01"):
            d = {r["key"]: r["tpr"][al] for r in rows if r["attack"] == attack}
            a, r = np.array([d[k] for k in sorted(aud)]), np.array([d[k] for k in sorted(rnd)])
            boot = [rng.choice(r, len(r)).mean() - rng.choice(a, len(a)).mean() for _ in range(10000)]
            sel = [x for x in rows if x["attack"] == attack]
            o = dict(tpr_random=float(r.mean()), tpr_audited=float(a.mean()), delta=float(r.mean() - a.mean()),
                     ci95=[float(x) for x in np.quantile(boot, [.025, .975])], n_audited=len(a), n_random=len(r),
                     n_texts_per_key=sel[0]["n"], mean_T=float(np.mean([x["mean_T"] for x in sel])),
                     min_key_tpr=float(min(a.min(), r.min())), max_key_tpr=float(max(a.max(), r.max())))
            if attack != "none":
                o["frac_end_marker"] = float(np.mean([x["frac_end_marker"] for x in sel]))
                o["frac_finished"] = float(np.mean([x["frac_finished"] for x in sel]))
                o["gpu_hours"] = round(sum(m[attack]["seconds"] for m in meta) / 3600, 2)
            out[f"delta={dl}|{attack}|alpha={al}"] = o
            print(f"delta={dl} {attack:8s} alpha={al:5s}: random {o['tpr_random']:.3f} audited {o['tpr_audited']:.3f} "
                  f"diff {100 * o['delta']:+.1f} pts CI [{100 * o['ci95'][0]:+.1f}, {100 * o['ci95'][1]:+.1f}] "
                  f"mean T {o['mean_T']:.0f}")
json.dump(dict(note=__doc__.strip().splitlines()[0], results=out), open("results/adaptive_final.json", "w"), indent=1)
