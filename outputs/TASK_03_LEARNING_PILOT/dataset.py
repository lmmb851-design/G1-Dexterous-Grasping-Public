"""Features and post-execution outcomes share only a join key."""

from freeze import *
from scipy.spatial.transform import Rotation

D = Path("CANDIDATE_DATASET")


def features(refs):
    clouds = {}
    feats = []
    for t in refs.itertuples():
        if t.observation not in clouds:
            with np.load(D / t.observation) as z:
                p = z["cloud"].astype(float)
            assert p.shape == (1024, 3) and np.isfinite(p).all()
            # World parallel metric axes. No population normalization.
            clouds[t.observation] = dict(
                extent=np.ptp(p, axis=0),
                mean=p.mean(0),
                sd=p.std(0),
                eigen=np.linalg.eigvalsh(np.cov(p.T)),
                p10=np.quantile(p, 0.1, axis=0),
                p90=np.quantile(p, 0.9, axis=0),
            )
        palm = json.loads(t.palm_relative_pose)
        R = Rotation.from_quat(np.roll(palm[3:], -1)).as_matrix()
        fields = dict(
            **clouds[t.observation],
            palm=palm[:3],
            rotation=R[:, :2].T.ravel(),
            pre=json.loads(t.hand_pregrasp_6d),
            close=json.loads(t.hand_close_6d),
        )
        feats.append(
            {
                "candidate": t.candidate,
                **{
                    key + str(i): float(x)
                    for key, arr in fields.items()
                    for i, x in enumerate(arr)
                },
            }
        )
    X = pd.DataFrame(feats).set_index("candidate")
    assert np.isfinite(X).all().all() and len(X.drop_duplicates()) == len(X) == 500
    X.to_csv(D / "features.csv")
    return X


def outcomes():
    s = pd.DataFrame(map(json.loads, open("runs/sample.jsonl"))).sort_values("trial_id")
    n = pd.DataFrame(map(json.loads, open("runs/numeric.jsonl"))).sort_values(
        ["trial_id", "group"]
    )
    assert len(s) == 2500 and s.trial_id.is_unique and len(n) == 200
    s = read(D / "audit_only.csv")[["trial_id", "candidate", "scene", "mm"]].merge(
        s, on="trial_id", validate="1:1"
    )
    assert s.groupby("candidate").size().eq(5).all()
    sub = s[s.trial_id.isin(n.trial_id)]
    pairs = pd.concat([sub, n], ignore_index=True)
    assert pairs.groupby("trial_id").size().eq(3).all()
    for c in ["executed", "control_hash", "initial_hash"]:
        assert pairs.groupby("trial_id")[c].nunique(dropna=False).eq(1).all()
    pairs.to_csv("TABLES/new_checks.csv", index=False)
    p = pairs[pairs.executed.eq(1)].pivot(
        index=["object_id", "trial_id"], columns="group", values="Y2"
    )
    flips = p[["P1", "P2"]].ne(p.P0, axis=0)
    r = flips.groupby(level=0).mean()
    r["n"] = flips.groupby(level=0).size()
    r["eligible"] = (
        (r.n >= 10)
        & (r[["P1", "P2"]].max(axis=1) <= 0.20)
        & (flips.mean().max() <= 0.10)
    )
    print("Numerical check", r.to_string(), flips.mean().to_dict())
    r.to_csv("TABLES/numerical.csv")
    s["num_flip"] = s.trial_id.map(flips.any(axis=1).droplevel(0))
    s["numerical"] = (
        s.executed.eq(1) & s.initial_hash.isna()
        | s.iter_cap_steps.gt(0)
        | s.newton_unfinished.gt(0)
        | (s.Y2.eq(1) & s.air_force_balance_N.gt(0.05))
    )
    flags = ["deep_pre", "self_pre", "wrist_pre", "high_N", "vel_pre", "numerical"]
    hit = s[flags].eq(1).any(axis=1)
    s["review_class"] = np.select(
        [s.executed.eq(0), hit, s.num_flip.eq(False)], ["reject", "A", "B"], default="D"
    )
    s["explore"] = (
        s.executed.eq(1)
        & ~hit
        & ~s.num_flip.eq(True)
        & s.object_id.map(r.eligible).eq(True)
    )
    s.to_csv(D / "trials.csv", index=False)
    g = s[s.executed == 1]
    assert (
        np.isfinite(g[["Y1", "Y2", "Y3", "Y4", "depth_mm_max", "max100_N"]]).all().all()
    )
    assert s.loc[s.executed.eq(0), ["Y1", "Y2", "Y3", "Y4"]].isna().all().all()
    assert g.groupby(["object_id", "scene"]).initial_hash.nunique().eq(1).all()
    q = g[g.explore]
    z = pd.DataFrame(index=s.candidate.unique())
    for role, v in [("exec", g), ("screen", q)]:
        by = v.groupby("candidate")
        z[role + "_n"] = by.size()
        z[role + "_quality"] = by.Y2.mean()
    z.index.name = "candidate"
    z.to_csv(D / "quality.csv")
    rows = []
    for k in ["all", *sorted(s.object_id.unique())]:
        b = s[(s.object_id == k) | (k == "all")]
        ex = b[b.executed == 1]
        h = ex[ex.explore]
        row = dict(
            object_id=k,
            grid=len(b),
            executed=len(ex),
            nominal=sum(ex.mm == 0),
            candidates=ex.candidate.nunique(),
            complete=sum(ex.groupby("candidate").size() == 5),
            eligible=len(h),
            eligible_id=h.candidate.nunique(),
            eligible_success=int(h.Y2.sum()),
            eligible_fail=int((h.Y2 == 0).sum()),
            mixed=sum(ex.groupby("candidate").Y2.nunique() == 2),
        )
        row.update(
            {
                c: int(ex[c].sum())
                for c in [
                    "Y1",
                    "Y2",
                    "Y3",
                    "Y4",
                    "peak5",
                    "long5",
                    "selfhit",
                    "wrist",
                    *flags,
                ]
            }
        )
        row.update({c: sum(ex.review_class == c) for c in "ABD"})
        rows.append(row)
    tab = pd.DataFrame(rows)
    print(tab.to_string(index=False))
    tab.to_csv("TABLES/coverage.csv", index=False)
    print(s[s.executed == 0].failure_reason.value_counts())
    g.groupby(["object_id", "mm"])[["Y2", "Y3", "Y4"]].agg(["size", "mean"]).to_csv(
        "TABLES/error.csv"
    )
    ok = (
        q.candidate.nunique() >= 100
        and q.object_id.nunique() == 5
        and q.Y2.nunique() == 2
        and q.Y2.value_counts().min() >= 20
    )
    Path("TABLES/ml_gate.json").write_text(json.dumps(dict(passed=bool(ok))))


if __name__ == "__main__":
    X = features(read(D / "candidates.csv"))
    outcomes()
