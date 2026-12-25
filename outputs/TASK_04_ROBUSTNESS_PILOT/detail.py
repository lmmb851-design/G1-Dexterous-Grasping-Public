from common import *

v = read("TABLES/variants.csv")
u = v[v.object_id == "all"].groupby(["experiment", "variant", "method", "band"])
r = u.agg(
    reps=("rep", "size"),
    mean=("Y2", "mean"),
    std=("Y2", "std"),
    min=("Y2", "min"),
    max=("Y2", "max"),
    delta=("delta", "mean"),
).reset_index()
print(r[r.band == "nonzero"].round(4).to_string(index=False))
output(r, "TABLES/variant_summary.csv")
p = read("TABLES/ranking.csv")
q = p[p.band.eq("nonzero") & p.method.eq("C-LR")]
for exp, x in q.groupby("experiment"):
    print(
        exp,
        "at least two nominal positive",
        x.positive_spread.count(),
        "positive spread >0",
        sum(x.positive_spread.gt(0)),
        ">=.5",
        sum(x.positive_spread.ge(0.5)),
    )
    print(
        x.groupby("object_id")[["upper_fixed", "chosen_y", "regret", "all_spread"]]
        .mean()
        .round(4)
    )
r = read("TABLES/training.csv")
r["experiment"] = r.split_key.str.split("_").str[0]
g = r.groupby(["experiment", "variant", "method"])[
    ["ids", "simulations", "requested_rows", "simulated_s"]
].mean()
print(g.round(3))
g.to_csv("TABLES/cost.csv")
z = read("TABLES/scores.csv")
s = read(D / "trials.csv")
t = s[s.candidate.isin(z.candidate)]
print("unique primary conditions", len(t), t.executed.sum(), t[t.mm.gt(0)].Y2.sum())
a = t.pivot(index="candidate", columns="mm", values="Y2")
d = a.drop(columns=0)
b = d.fillna(0).mean(axis=1)
f = pd.DataFrame(
    dict(
        nominal=a[0],
        perturbed=b,
        executed=d.count(axis=1),
        physical_mean=d.mean(axis=1),
    )
)
f.index.name = "candidate"
output(f.reset_index(), "TABLES/empirical.csv")
print(f.groupby("nominal").perturbed.value_counts())
for exp, ix in z[z.method.eq("C-LR")].groupby("experiment"):
    print(exp, "positions")
    for key, h in ix.groupby("pool_key"):
        w = f.loc[h.candidate]
        w = w[(w.nominal == 1) & (w.executed == 4)]
        if len(w) > 1 and w.perturbed.max() - w.perturbed.min() >= 0.75:
            print(
                key,
                w.perturbed.idxmax(),
                w.perturbed.max(),
                w.perturbed.idxmin(),
                w.perturbed.min(),
            )
sp = read("SELECTION_DIFFERENCE.csv")
print(
    sp[sp.delta.ne(0)][["pool_key", "mm", "C_choice", "D_choice", "delta"]].to_string(
        index=False
    )
)
print("nominal no extra", len(a[d.count(axis=1) == 0]))
print("n in joint exec only", len(sp[sp.both_execute]))
