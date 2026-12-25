"""Sensitivity to planning coverage and a scene-clustered ranking comparison."""

from learning import *

p = read("TABLES/predictions.csv")
# Strictly planned through all five amplitudes. No label-dependent deletion.
q = p[p.scope == "all"].copy()
n = q.groupby(["experiment", "candidate"]).Y2.transform("size")
r = ranks(q[n == 5])
r.to_csv("TABLES/complete_ranking.csv", index=False)
v = read("TABLES/ranking.csv")
r["scope"] = "complete"
v = pd.concat([v, r], ignore_index=True)
stat = []
rng = np.random.default_rng(311)
for (scope, exp, m), w in v.groupby(["scope", "experiment", "model"]):
    by = w.groupby(["object_id", "scene"])[
        ["top1", "random", "best", "rho", "pair_acc"]
    ].mean()
    diff = by.top1 - by.random
    avg = diff.groupby(level=0).mean()
    for k in ["all", *avg.index]:
        z = by if k == "all" else by.loc[[k]]
        delta = z.top1 - z.random
        stat.append(
            dict(
                scope=scope,
                experiment=exp,
                model=m,
                object_id=k,
                n_scenes=len(z),
                n_informative=z.pair_acc.count(),
                top1=z.top1.mean(),
                random=z.random.mean(),
                best=z.best.mean(),
                mean_gain=delta.mean(),
                better=int((delta > 1e-10).sum()),
                worse=int((delta < -1e-10).sum()),
                rho=z.rho.mean(),
                pair_acc=z.pair_acc.mean(),
            )
        )
s = pd.DataFrame(stat)
s.to_csv("TABLES/scene_rank.csv", index=False)
print(s.query("scope=='complete' and object_id=='all'").round(4).to_string(index=False))
