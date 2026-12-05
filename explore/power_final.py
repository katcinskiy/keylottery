"""
Direct detection cost of the audit (PREREGISTRATION.md 11a, fixed before the runs).
30 audited vs 30 random keys, OPT-1.3B, delta = 1, 400 prompts; rule uniq, exact test (tpr_bin).
Delta_TPR = mean TPR(random) - mean TPR(audited) at alpha = 1e-3, rho in {0, 0.2}, 95% bootstrap CI over keys;
also tightening to alpha/10 on the random keys.
  python explore/power_final.py   -> results/power_final.json
"""
import glob, json
import numpy as np

keys = json.load(open("results/power_keys.json"))
aud, rnd = set(map(int, keys["audited"])), set(map(int, keys["random"]))
rows = [r for f in sorted(glob.glob("results/power_final_[0-9].json")) for r in json.load(open(f))["rows"]]
assert len({r["key"] for r in rows}) == len(aud | rnd), "missing keys"
rng = np.random.default_rng(0)
out = {}
for rho in (0.0, 0.2):
    def tpr(ks, al):
        d = {r["key"]: r["tpr_bin"] for r in rows if r["rule"] == "uniq" and r["rho"] == rho and abs(r["alpha"] - al) < al * 1e-6}
        return np.array([d[k] for k in sorted(ks)])
    a, r = tpr(aud, 1e-3), tpr(rnd, 1e-3)
    t = tpr(rnd, 1e-4)
    boot = [rng.choice(r, len(r)).mean() - rng.choice(a, len(a)).mean() for _ in range(10000)]
    tb = [(lambda i: r[i].mean() - t[i].mean())(rng.integers(0, len(r), len(r))) for _ in range(10000)]
    out[f"rho={rho}"] = dict(tpr_random=float(r.mean()), tpr_audited=float(a.mean()), delta=float(r.mean() - a.mean()),
                             ci95=[float(x) for x in np.quantile(boot, [.025, .975])],
                             tpr_random_tight=float(t.mean()), delta_tight=float(r.mean() - t.mean()),
                             ci95_tight=[float(x) for x in np.quantile(tb, [.025, .975])], n_audited=len(a), n_random=len(r))
    o = out[f"rho={rho}"]
    print(f"rho={rho}: random {o['tpr_random']:.3f} audited {o['tpr_audited']:.3f} delta {100*o['delta']:+.1f} pts "
          f"CI [{100*o['ci95'][0]:+.1f}, {100*o['ci95'][1]:+.1f}] | tighten a/10: {o['tpr_random_tight']:.3f} "
          f"(cost {100*o['delta_tight']:.1f} pts)")
json.dump(dict(note=__doc__.strip().splitlines()[0], results=out), open("results/power_final.json", "w"), indent=1)
