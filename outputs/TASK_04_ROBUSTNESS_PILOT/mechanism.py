from common import *
from scipy.stats import spearmanr

x = (
    read("TABLES/scores.csv")
    .query("method in ['C-LR','D-LR']")
    .merge(read("TABLES/empirical.csv"), on="candidate", validate="many_to_one")
)
rows = []
for key, g in x.groupby(["experiment", "method", "pool_key", "object_id", "scene"]):
    for group, v in [
        ("nominal_pass", g[g.nominal == 1]),
        ("pass_four_exec", g[(g.nominal == 1) & (g.executed == 4)]),
    ]:
        if len(v) < 2:
            continue
        true = v.perturbed.to_numpy()
        p = v.score.to_numpy()
        i, j = np.where(true[:, None] > true[None, :])
        d = p[i] - p[j]
        rows.append(
            dict(
                zip(["experiment", "method", "pool_key", "object_id", "scene"], key),
                subset=group,
                ids=len(v),
                range_y=np.ptp(true),
                pairs=len(d),
                pair_acc=np.mean((d > 0) + 0.5 * (d == 0)) if len(d) else None,
                spearman=spearmanr(true, p).statistic
                if len(d) and np.ptp(p) > 0
                else None,
            )
        )
r = pd.DataFrame(rows)
output(r, "TABLES/within_nominal.csv")
print(
    r.groupby(["experiment", "method", "subset"])[["pair_acc", "spearman"]]
    .agg(["count", "mean"])
    .round(4)
)
v = read("TABLES/by_pool.csv")
v = v[v.band.isin(["0", "nonzero"])].pivot(
    index=["experiment", "method", "pool_key"], columns="band", values="Y2"
)
v["drop"] = v["0"] - v.nonzero
print(v.groupby(level=[0, 1]).mean())
# Physical outcome signs, separate from first-attempt operational outcome.
s = read("SELECTION_DIFFERENCE.csv")
r = (
    s[(s.mm > 0) & s.both_execute]
    .groupby(["experiment", "object_id"])[
        ["D_only", "C_only", "both_pass", "both_fail"]
    ]
    .sum()
)
print(r)
r.to_csv("TABLES/both_executed.csv")
