"""One vote per candidate. Pair each nonzero condition against its own baseline."""

from dataset import *

s = read(D / "trials.csv")
s = s[s.executed == 1].copy()
rows = []
for k in ["all", *sorted(s.object_id.unique())]:
    a = s[(s.object_id == k) | (k == "all")]
    q = a.pivot(index="candidate", columns="mm", values="Y2")
    for condition, v in [("pair", q), ("complete", q.dropna())]:
        for mm in [0, 3, 5, 8, 10]:
            p = v.loc[v[0].notna() & v[mm].notna()]
            delta = p[mm] - p[0]
            rows.append(
                dict(
                    object_id=k,
                    subset=condition,
                    mm=mm,
                    n=len(p),
                    base=p[0].mean(),
                    perturbed=p[mm].mean(),
                    loss=sum(delta < 0),
                    gain=sum(delta > 0),
                    flip=(delta != 0).mean(),
                    delta=delta.mean(),
                )
            )
r = pd.DataFrame(rows)
r.to_csv("TABLES/sensitivity.csv", index=False)
print(r[r.object_id == "all"].round(4).to_string(index=False))
