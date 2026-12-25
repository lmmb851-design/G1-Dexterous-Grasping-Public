from freeze import *
import re

D = Path("CANDIDATE_DATASET")
a = read("TABLES/review1171.csv")
assert (
    a.trial_id.is_unique
    and len(a) == 1171
    and a.class3.value_counts().to_dict() == dict(A=664, B=17, C=37, D=453)
)
v = read("CONTACT_VALIDATION.csv")
assert (
    len(v) == 600
    and v.groupby("trial_id").size().eq(6).all()
    and v.groupby("trial_id")[["control_hash", "initial_hash"]]
    .nunique()
    .eq(1)
    .all()
    .all()
)
assert v[v["mode"] == "F0"].exact_trace.eq(1).all()
assert (
    v[v.split == "test"].trial_id.nunique(),
    v[v.split == "debug"].trial_id.nunique(),
) == (80, 20)
assert json.load(open("TABLES/gate.json"))["passed"]
for t in read("TABLES/cameras.csv").itertuples():
    with np.load(D / f"obs_{t.object_id}_{t.scene}.npz") as z:
        assert z["mask"].sum() == t.pixels and z["depth"].shape == z["mask"].shape == (
            720,
            1280,
        )
        assert np.unique(z["cloud"], axis=0).shape == (1024, 3)
        assert np.isfinite(z["depth"]).all()
s = read(D / "trials.csv")
x = read(D / "features.csv")
b = read(D / "audit_only.csv")
u = read(D / "candidates.csv")
assert (
    len(s) == s.trial_id.nunique() == 2500 and s.groupby("candidate").size().eq(5).all()
)
assert set(s.candidate) == set(x.candidate) == set(u.candidate)
assert len(x.drop(columns="candidate").drop_duplicates()) == 500
assert all(
    re.fullmatch(r"(extent|mean|sd|eigen|p10|p90|palm|rotation|pre|close)\d", c)
    for c in x.columns
    if c != "candidate"
)
assert s[s.executed == 0][["Y1", "Y2", "Y3", "Y4"]].isna().all().all()
assert s[s.executed == 1].initial_hash.notna().all()
for t in b.itertuples():
    assert np.isclose(np.linalg.norm(json.loads(t.injection_mm)), t.mm)
    assert np.allclose(
        (np.array(json.loads(t.estimate)) - np.array(json.loads(t.truth)))[:2] * 1000,
        json.loads(t.total_xy_mm),
    )
print(
    "Frozen cases, old classes, RGB-D, new IDs, input whitelist, perturbations and rejection masks OK."
)
if json.load(open("TABLES/ml_gate.json"))["passed"]:
    p = read("TABLES/predictions.csv")
    r = read("TABLES/ranking.csv")
    h = read("ML_BASELINE_RESULTS.csv")
    for (scope, exp), g in p.groupby(["scope", "experiment"]):
        actual = s[s.explore] if scope == "screen" else s[s.executed.eq(1)]
        assert g.trial_id.is_unique and set(g.trial_id) == set(actual.trial_id)
        assert g.groupby("candidate").fold.nunique().eq(1).all()
        if exp == "B":
            assert g.groupby("object_id").fold.nunique().eq(1).all()
        for model in ["M0", "M1", "M2"]:
            assert g.groupby("candidate")[model].nunique().eq(1).all()
            assert g[model].between(0, 1).all()
            v = h[
                (h.scope == scope)
                & (h.experiment == exp)
                & (h.model == model)
                & (h.subset == "pooled")
            ].iloc[0]
            assert np.isclose(v.brier, ((g.Y2 - g[model]) ** 2).mean())
            w = r[(r.scope == scope) & (r.experiment == exp) & (r.model == model)]
            assert np.isclose(w.top1.mean(), v.top1)
            if model == "M0":
                assert np.allclose(w.top1, w.random)
    assert len(g.fold.unique()) == 5
    print("Fold isolation, prediction uniqueness, Brier and Top-1 OK.")
for f in Path(".").glob("*.md"):
    for url in re.findall(r"\]\(([^)]+)\)", f.read_text()):
        if not url.startswith("http"):
            assert Path(url).exists(), (f, url)
print("Links OK.")
