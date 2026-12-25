"""One baseline per candidate. Never duplicate baseline rows in the data."""

from gate import *
from freeze import read, raw


def summary(d, by):
    rows = []
    for group, w in d.groupby(by, dropna=False):
        if not isinstance(group, tuple):
            group = (group,)
        s = w[w.executed == 1]
        r = dict(zip(by, group))
        r.update(
            n_grid=len(w),
            n_plans=s.trial_id.nunique(),
            executed=len(s),
            rejected=len(w) - len(s),
        )
        for y in ["Y2", "Y3"]:
            v = s[y]
            u = s["base_" + y]
            lost = int(((u == 1) & (v == 0)).sum())
            gain = int(((u == 0) & (v == 1)).sum())
            basepos = int(u.sum())
            baseneg = len(s) - basepos
            r.update(
                {
                    y + "_success": int(v.sum()),
                    y + "_rate": v.mean(),
                    y + "_per_grid": v.sum() / len(w),
                    y + "_basepos": basepos,
                    y + "_baseneg": baseneg,
                    y + "_loss": lost,
                    y + "_gain": gain,
                    y + "_net": gain - lost,
                    y + "_flip_rate": (gain + lost) / len(v) if len(v) else None,
                    y + "_degrade": lost / basepos if basepos else None,
                    y + "_recover": gain / baseneg if baseneg else None,
                    y + "_matched_delta": (v - u).mean(),
                    y + "_macro": s.groupby("trial_id")[y].mean().mean(),
                }
            )
        rows.append(r)
    return pd.DataFrame(rows)


def analyze():
    ids = read("CANDIDATES.csv")
    c = read("CONTACT_ANALYSIS.csv")
    z = c[c.trial_id.isin(ids.parent)].copy()
    assert len(z) == 25 and z.mm.eq(0).all() and z.executed.eq(1).all()
    e = loadlog("direction")
    assert len(e) == 1000 and e.mm.gt(0).all() and set(e.trial_id) == set(ids.parent)
    assert not e.duplicated(["trial_id", "mm", "angle_deg"]).any()
    assert set(e.mm) == {3, 5, 10, 15, 20} and set(e.angle_deg) == set(
        range(0, 360, 45)
    )
    assert e.groupby(["trial_id", "mm"]).size().eq(8).all()
    assert np.allclose(e.dx_mm, e.mm * np.cos(np.deg2rad(e.angle_deg))) and np.allclose(
        e.dy_mm, e.mm * np.sin(np.deg2rad(e.angle_deg))
    )
    z = z[e.columns].copy()
    z["group"] = "E_base"
    z["angle_deg"] = np.nan
    d = pd.concat([z, e], ignore_index=True)
    d[["candidate_id", "scene_id"]] = d[["candidate_id", "scene_id"]].astype(int)
    assert d.groupby("trial_id").initial_hash.nunique().eq(1).all()
    assert d.loc[d.executed.eq(0), ys].isna().all().all()
    d["row_key"] = [
        f"{u}_{mm}_{int(deg) if mm else 'base'}"
        for u, mm, deg in zip(d.trial_id, d.mm, d.angle_deg)
    ]
    d["truth"] = d.trial_id.map(raw().set_index("trial_id").ground_truth_object_pose)
    d["estimate"] = [
        json.dumps(
            (np.array(json.loads(p)) + [x * 0.001, y * 0.001, 0, 0, 0, 0, 0]).tolist()
        )
        for p, x, y in zip(d.truth, d.dx_mm, d.dy_mm)
    ]
    for y in ys:
        d["base_" + y] = d.trial_id.map(z.set_index("trial_id")[y])
        d["change_" + y] = d[y] - d["base_" + y]
    d = d.sort_values(["object_id", "candidate_id", "mm", "angle_deg"])
    d.to_csv("PERTURBATION_RESULTS.csv", index=False)
    for f, b, positive_only in [
        ("magnitude", ["mm"], False),
        ("orientation", ["angle_deg"], True),
        ("vector", ["mm", "angle_deg"], True),
        ("shape", ["object_id", "mm"], False),
        ("configuration", ["candidate_id", "mm"], False),
        ("candidate", ["trial_id", "mm"], False),
        ("object_direction", ["object_id", "angle_deg"], True),
    ]:
        r = summary(d[d.mm > 0] if positive_only else d, b)
        r.to_csv("TABLES/perturb_" + f + ".csv", index=False)
        if f in ["magnitude", "orientation", "shape"]:
            print(r.iloc[:, :16].round(4).to_string(index=False))
    # Same directions, same candidates for all magnitudes, conditional on feasibility throughout.
    p = d[d.mm > 0].copy()
    keep = p.groupby(["trial_id", "angle_deg"]).executed.transform("min").eq(1)
    matched = p[keep]
    r = summary(matched, ["mm"])
    r.to_csv("TABLES/perturb_fixed_paths.csv", index=False)
    print("matched paths", r.iloc[:, :16].round(4).to_string(index=False))
    # Candidate-level changes, then equally average within five fixed objects.
    m = matched.groupby(["object_id", "trial_id", "mm"])["change_Y2"].mean().unstack()
    m.to_csv("TABLES/candidate_change.csv")
    print("complete path candidates", m.shape, "all fixed", m.mean().round(4).to_dict())
    print("candidate drop / gain", m.lt(0).sum().to_dict(), m.gt(0).sum().to_dict())
    print("by object", m.groupby(level=0).mean().round(4).to_string())
    print("leave one object out")
    loo = pd.DataFrame(
        {
            k: m[m.index.get_level_values(0) != k].mean()
            for k in sorted(d.object_id.unique())
        }
    )
    print(loo.round(4))
    loo.to_csv("TABLES/leave_one_out.csv")
    print("nominal Y2 success", int(z.Y2.sum()), "nominal Y3", int(z.Y3.sum()))
    print("rejects", d[d.executed == 0].failure_reason.value_counts().to_dict())
    print(
        "directional delta",
        summary(matched, ["angle_deg"])[
            ["angle_deg", "Y2_loss", "Y2_gain", "Y2_matched_delta"]
        ]
        .round(4)
        .to_string(index=False),
    )
    print(
        "repeated Y2 failures after nominal success",
        d[(d.base_Y2 == 1) & (d.Y2 == 0)].groupby("object_id").size(),
    )
    print(
        "new successes", d[(d.base_Y2 == 0) & (d.Y2 == 1)].groupby("object_id").size()
    )
    return d


if __name__ == "__main__":
    analyze()
