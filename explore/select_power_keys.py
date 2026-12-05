"""Keys for the direct detection-cost test (PREREGISTRATION.md 11a), fixed before any TPR of these keys is seen.
From keys 0-2499 of the 5000-key audit run: 30 keys drawn uniformly from those that pass the primary audit at
alpha = 1e-3 (F_hat_d <= alpha in all five domains), then 30 keys drawn uniformly from all 2500 (rng 11, audited first).
Writes results/power_keys.json and three key files of 20 keys for the generation jobs."""
import glob, json
import numpy as np
sh = [np.load(f) for f in sorted(glob.glob("results/audit/shard_0[0-4].npz"))]
idx = np.concatenate([s["idx"] for s in sh]); keys = np.concatenate([s["keys"] for s in sh])
pred = np.concatenate([s["pred"] for s in sh])
o = np.argsort(idx); idx, keys, pred = idx[o], keys[o], pred[o]
assert (idx == np.arange(2500)).all()
ok = (pred[:, :, 1] <= 1e-3).all(1)
rng = np.random.default_rng(11)
aud = rng.choice(keys[ok], 30, replace=False).tolist()
rnd = rng.choice(keys, 30, replace=False).tolist()
json.dump(dict(audited=aud, random=rnd, n_pass=int(ok.sum()), rng=11), open("results/power_keys.json", "w"), indent=1)
allk = sorted(set(aud) | set(rnd))
for i, part in enumerate(np.array_split(np.array(allk), 3)):
    json.dump([int(k) for k in part], open(f"results/power_keys_{i}.json", "w"))
print("pass", int(ok.sum()), "of 2500; union", len(allk))
