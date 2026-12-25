from common import *
import learning as old
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

s = read(D / "trials.csv")
f = read(U / "TABLES/folds.csv")
c = read(D / "candidates.csv")
X = read(D / "features.csv").set_index("candidate")
inj = read(D / "audit_only.csv")
assert (
    s.trial_id.is_unique
    and len(s) == 2500
    and len(X) == 500
    and len(X.drop_duplicates()) == 500
)
assert (s.groupby("candidate").mm.apply(lambda x: sorted(x) == [0, 3, 5, 8, 10])).all()
z = s.merge(inj, on=["trial_id", "candidate", "mm", "scene"], validate="1:1")
checks = []
for key, v in z.groupby(["object_id", "scene", "mm"]):
    assert len(v) == 20 and all(
        v[t].nunique() == 1
        for t in ["truth", "estimate", "injection_mm", "total_xy_mm"]
    )
    k, j, mm = key
    dx, dy = json.loads(v.injection_mm.iloc[0])
    with np.load(D / f"obs_{k}_{j}.npz") as obs:
        origin = obs["center"]
    assert np.allclose(
        np.array(json.loads(v.estimate.iloc[0]))[:3] - origin,
        [dx * 0.001, dy * 0.001, 0],
        atol=1e-12,
    )
    assert np.isclose(np.hypot(dx, dy), mm)
    checks.append(
        dict(
            object_id=k,
            scene=j,
            mm=mm,
            n=len(v),
            unique_vectors=1,
            dx_mm=dx,
            dy_mm=dy,
            angle_deg=np.degrees(np.arctan2(dy, dx)) % 360 if mm else None,
            executed=v.executed.sum(),
        )
    )
output(checks, "TABLES/vectors.csv")
assert z.groupby(["object_id", "scene"]).truth.nunique().eq(1).all()
assert (
    s[s.executed == 1]
    .groupby(["object_id", "scene"])
    .initial_hash.nunique()
    .eq(1)
    .all()
)
a = s[s.executed == 1].copy()
flags = ["deep_pre", "high_N", "vel_pre", "self_pre", "wrist_pre", "numerical"]
hit = a[flags].eq(1).any(axis=1)
assert (hit == (a.review_class == "A")).all()
assert (a.explore == (~hit & ~a.num_flip.eq(True))).all()
q = (
    a.assign(success=a.Y2, failure=1 - a.Y2)
    .groupby(["review_class", "explore"])
    .agg(
        n=("Y2", "size"),
        positive=("success", "sum"),
        negative=("failure", "sum"),
        ids=("candidate", "nunique"),
    )
    .reset_index()
)
q.to_csv("TABLES/inclusion.csv", index=False)
a["reasons"] = a[flags].eq(1).apply(lambda r: "|".join(r.index[r]), axis=1)
a.loc[a.num_flip.eq(True), "reasons"] += "|num_flip"
a[["trial_id", "candidate", "mm", "review_class", "explore", "Y2", "reasons"]].to_csv(
    "TABLES/eligibility.csv", index=False
)
print(q)
print(pd.crosstab(a.reasons, a.Y2))
# Reconstruct Task 03's grouped folds and its M0/M1 OOF predictions, without rerunning RF.
rng = np.random.default_rng(308)
for key, g in c.groupby(["object_id", "scene"]):
    assert np.array_equal(f.loc[g.index, "A"], rng.permutation(np.arange(len(g)) % 5))
assert f.B.eq(f.object_id).all() and c.candidate.equals(f.candidate)
p = []
for exp in ["A", "B"]:
    for fold in sorted(f[exp].unique()):
        mask = a.candidate.isin(f[f[exp] == fold].candidate)
        test = a[mask]
        for role in ["screen", "all"]:
            tr = a[~mask & (a.explore | (role == "all"))]
            wt = 1 / tr.groupby("candidate").Y2.transform("size")
            wt = wt / wt.mean()
            lr = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=2000))
            lr.fit(
                X.loc[tr.candidate],
                tr.Y2.astype(int),
                standardscaler__sample_weight=wt,
                logisticregression__sample_weight=wt,
            )
            xv = X.loc[test.candidate.unique()]
            yhat = pd.Series(lr.predict_proba(xv)[:, 1], index=xv.index)
            out = test[
                [
                    "candidate",
                    "trial_id",
                    "object_id",
                    "scene",
                    "Y2",
                    "Y3",
                    "Y4",
                    "explore",
                ]
            ].assign(
                experiment=exp,
                fold=str(fold),
                M0=tr.Y2.mean(),
                M1=test.candidate.map(yhat),
            )
            if role == "screen":
                p.append(out.assign(scope="transfer"))
                out = out[out.explore]
            p.append(out.assign(scope=role))
p = pd.concat(p, ignore_index=True)
ref = read(U / "TABLES/predictions.csv")
join = p.merge(
    ref,
    on=["experiment", "scope", "fold", "trial_id"],
    validate="1:1",
    suffixes=("", "_old"),
)
assert len(join) == len(p) == len(ref)
for m in ["M0", "M1"]:
    print(m, "max prediction difference", abs(join[m] - join[m + "_old"]).max())
    assert np.allclose(join[m], join[m + "_old"], atol=1e-12, rtol=0)
old.models = ["M0", "M1"]
b = old.evaluate(p, old.ranks(p))
keys = ["experiment", "scope", "model", "subset"]
r = read(U / "ML_BASELINE_RESULTS.csv")
joined = b.merge(r[r.model != "M2"], on=keys, suffixes=("", "_old"), validate="1:1")
assert len(joined) == len(b)
for n in set(b.columns) - set(keys):
    assert np.allclose(
        joined[n], joined[n + "_old"], equal_nan=True, atol=1e-12, rtol=0
    ), n
joined["top1_abs_delta"] = abs(joined.top1 - joined.top1_old)
joined.to_csv("BASELINE_REPRODUCTION.csv", index=False)
print(
    joined.query("scope=='transfer' and subset=='pooled'")[keys + ["top1", "top1_old"]]
)
