from common import *
from scipy.special import expit
from sklearn.preprocessing import StandardScaler
import re

s = read(D / "trials.csv")
f = read("DATA_SPLIT.csv")
z = read("TABLES/scores.csv")
p = read("PAIRED_RESULTS.csv")
sel = read("TOP1_SELECTION.csv")
train = read("TABLES/training.csv")
X = read(D / "features.csv").set_index("candidate")
config = json.load(open("MODEL_CONFIG.json"))
assert list(X) == config["feature_names"] and len(X.columns) == 39
assert all(
    re.fullmatch(r"(extent|mean|sd|eigen|p10|p90|palm|rotation|pre|close)\d", c)
    for c in X.columns
)
assert f.pool.sum() == 462 and len(f) == f.candidate.nunique() == 500
nom = s[s.mm == 0].set_index("candidate")
assert (nom.loc[f.candidate].executed.values == f.pool).all()
assert (s.groupby(["object_id", "scene"]).candidate.nunique() == 20).all()
assert len(p) == 3000 and len(sel) == 600 and len(z) == 3696
assert s.groupby("candidate").size().eq(5).all() and s.trial_id.nunique() == 2500
assert p.groupby(["experiment", "pool_key", "method"]).choice.nunique().eq(1).all()
assert p.groupby(["pool_key", "mm"]).method.nunique().eq(4).all()
for field in ["injection_mm", "total_xy_mm", "pool_hash"]:
    assert p.groupby(["pool_key", "mm"])[field].nunique().eq(1).all()
assert p.loc[p.executed == 0, ["Y2", "Y3", "Y4"]].isna().all().all()
assert p[p.executed == 0].first_Y2.eq(0).all()
for y in ["Y2", "Y3", "Y4"]:
    assert (
        p.trial_id.map(s.set_index("trial_id")[y]).fillna(0) == p["first_" + y]
    ).all()
for key, t in z.groupby(["experiment", "method"]):
    assert (
        set(t.candidate) == set(f.loc[f.pool == 1, "candidate"])
        and t.candidate.is_unique
    )
    assert t.groupby("pool_key").chosen.sum().eq(1).all()
    g = t[t.chosen == 1].set_index("pool_key")
    assert np.allclose(
        t.groupby("pool_key").score.max().sort_index(), g.score.sort_index()
    )
for params in json.load(open("TABLES/fits.json")):
    name = params["model_id"]
    header, variant, method, _ = name.split(":")
    ids = params["ids"]
    exp, fold, *which = header.split("_")
    field = "cv_fold" if exp == "CV" else "loo_fold"
    assert set(ids).isdisjoint(f[f[field].astype(str) == fold].candidate)
    if exp == "LOO":
        assert all(u[:3] != fold for u in ids)
    if variant == "angle_block":
        assert set(f[f.scene == int(which[0])].candidate).isdisjoint(ids)
    if variant != "primary":
        continue
    tr = f[f[field].astype(str).ne(fold) & f.pool.eq(1)]
    assert set(tr.candidate) == set(ids)
    a = StandardScaler().fit(X.loc[ids].values)
    assert np.allclose(a.mean_, params["mean"]) and np.allclose(
        a.scale_, params["scale"]
    )
    target = (
        nom.loc[ids].Y2
        if method == "C-LR"
        else s.groupby("candidate").Y2.mean().loc[ids]
    )
    assert np.allclose(target, params["targets"])
    test = z[(z.experiment == exp) & (z.fold == fold) & (z.method == method)]
    assert len(test) > 0
    pred = expit(
        a.transform(X.loc[test.candidate].values) @ params["coef"] + params["intercept"]
    )
    assert np.allclose(test.score, pred, atol=1e-12, rtol=0)
a = train[train.variant == "primary"].set_index(["split_key", "method"])
for x in train[train.variant.isin(["fixed_budget", "one_per_id"])].itertuples():
    assert x.simulations == a.loc[(x.split_key, "C-LR"), "simulations"]
for q, r in train[train.variant.isin(["primary", "screen", "angle_block"])].groupby(
    ["variant", "split_key"]
):
    assert len(r) == 2 and r.id_hash.nunique() == r.scaler_hash.nunique() == 1
assert read("BASELINE_REPRODUCTION.csv").top1_abs_delta.max() < 1e-12
by = read("ROBUSTNESS_BY_ERROR.csv")
for row in by.itertuples():
    sub = p[(p.method == row.method) & (p.experiment == row.experiment)]
    if row.band == "nonzero":
        sub = sub[sub.mm > 0]
    elif row.band != "all":
        sub = sub[sub.mm == int(row.band)]
    assert (
        row.conditions == len(sub)
        and np.isclose(row.Y2, sub.first_Y2.mean())
        and np.isclose(row.Y2, sub.groupby("object_id").first_Y2.mean().mean())
    )
for doc in Path(".").glob("*.md"):
    for url in re.findall(r"\]\(([^)]+)\)", doc.read_text()):
        if not url.startswith("http"):
            assert Path(url).exists(), (doc, url)
print(
    "PASS / folds, independent input whitelist, scalers, candidate sets, scores, labels, budget counts, denominators and links"
)
