from freeze import *

d = read("../TASK_02_PHYSICS/CONTACT_ANALYSIS.csv").copy()
rules = [
    "penetration",
    "wrist",
    "self",
    "velocity",
    "force",
    "numerical",
    "num_flip",
    "model_flip",
    "friction_flip",
]
r = d[["Y2_" + n for n in rules]].copy()
r.columns = rules
mask = r.fillna(0).astype(bool)
recheck = np.select(
    [mask.any(axis=1), r.num_flip.isna()], ["review", "unknown"], default="higher"
)
assert d.Y2_confidence.eq(recheck).all()
d["reason_set"] = mask.apply(lambda v: "|".join(v.index[v]) or "none", axis=1)
d["flag_count"] = mask.sum(axis=1)
d["class3"] = np.select(
    [
        mask.iloc[:, :6].any(axis=1),
        r.num_flip.isna() | mask.num_flip,
        mask.model_flip | mask.friction_flip,
    ],
    ["A", "D", "B"],
    default="C",
)
d.to_csv("TABLES/review1171.csv", index=False)
print(pd.crosstab([d.Y2_confidence, d.Y2], d.class3))
print(pd.crosstab(d.Y2, d.flag_count))
y = mask.astype(int)
out = pd.DataFrame(
    dict(
        tested=r.count(),
        hits=y.sum(),
        alone=y[d.flag_count == 1].sum(),
        positive=y[d.Y2 == 1].sum(),
        negative=y[d.Y2 == 0].sum(),
    )
)
print(out)
out.to_csv("TABLES/rules.csv")
(y.T @ y).to_csv("TABLES/overlap.csv")
print(d.flag_count.sum(), d.flag_count.gt(1).sum())
