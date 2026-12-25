"""Integrity and independent accounting checks, no simulation or changes to source trials."""

from pathlib import Path
import numpy as np, pandas as pd, json, csv, re
from freeze import read, raw, S
from gate import groups, ys, loadlog

a = raw()
b = read("CONTACT_ANALYSIS.csv")
c = read("PARAMETER_SENSITIVITY.csv")
e = read("PERTURBATION_RESULTS.csv")
labels = read("LABELS.csv")
flips = read("LABEL_FLIP_ANALYSIS.csv")
assert (
    len(a) == len(labels) == 1250
    and len(b) == 1171
    and len(c) == 600
    and len(e) == 1025
)
assert labels.loc[labels.executed.eq(0), ys].isna().all().all()
p = labels[labels.executed.eq(1)].set_index("trial_id").sort_index()
old = a[a.executed.eq(1)].set_index("trial_id").sort_index()
assert (
    p[ys].to_numpy()
    == old[
        ["grasp_success", "lift_success", "transport_success", "controlled_place"]
    ].to_numpy()
).all()
assert (p[ys].sum().values == [974, 739, 737, 356]).all()
assert b.exact_trace.eq(1).all() and b.trial_id.is_unique
print("Baseline: 1171 exact replays, 79 masked rejects, 4 labels unchanged")
for d in [b, c, e]:
    s = d[d.executed == 1]
    assert (
        s.warning.eq(0).all()
        and np.isfinite(
            s[
                ys
                + [
                    "depth_mm_max",
                    "normal_N_max",
                    "tangent_N_max",
                    "hold_slip_mm",
                    "air_hand_z_N",
                ]
            ]
        )
        .all()
        .all()
    )
    assert (np.diff(s[ys], axis=1) <= 0).all()
    assert (
        (s.longest5_s <= s.over5_s + 1e-6).all()
        and (s.over5_s <= s.over3_s).all()
        and (s.over3_s <= s.over1_s).all()
    )
    assert s.groupby("trial_id").initial_hash.nunique().max() == 1
assert c.groupby("object_id").trial_id.nunique().eq(20).all()
assert c.groupby("trial_id").control_hash.nunique().eq(1).all()
assert set(c.trial_id) == set(read("CASES.csv").trial_id)
for y in ys:
    u = c.pivot(index="trial_id", columns="group", values=y)
    for g in groups:
        f = flips[
            (flips.label == y) & (flips.group == g) & (flips.object_id == "all")
        ].iloc[0]
        assert f.loss == int((u.P0 > u[g]).sum()) and f.gain == int((u.P0 < u[g]).sum())
    assert p[y + "_confidence"].notna().all()
print(
    "Paired: 100 identities x 6 settings, references matched, all flip counts checked"
)
assert json.load(open("evidence/gate.json"))["passed"]
assert (
    e.row_key.is_unique
    and e.groupby("trial_id").size().eq(41).all()
    and e.mm.eq(0).sum() == 25
)
assert (e[e.mm > 0].groupby(["trial_id", "angle_deg"]).size() == 5).all()
assert e.loc[e.executed.eq(0), ys].isna().all().all()
for r in e.itertuples():
    v = (np.array(json.loads(r.estimate)) - np.array(json.loads(r.truth))) * 1000
    assert np.allclose(v, [r.dx_mm, r.dy_mm, 0, 0, 0, 0, 0]) and np.isclose(
        np.linalg.norm(v), r.mm
    )
    assert r.base_Y2 == p.loc[r.trial_id, "Y2"]
print(
    "Directions: 25 unique baselines, 1000 nonzero vectors, geometry, masks and labels checked"
)
for r in b.itertuples():
    with np.load("runs/" + r.trial_id + ".npz") as z:
        v = z["signal"]
    assert v.shape == (5200, 32) and np.isfinite(v).all()
    assert np.allclose(v[:, 1:7].sum(1), v[:, 11], atol=1e-5)
    assert np.allclose(v[:, 12:15].sum(1), v[:, 11], atol=1e-5)
    assert np.isclose(v[:, 8].max(), r.depth_mm_max)
    assert np.isclose(v[2840:3280, 10].mean(dtype="d"), r.air_hand_z_N, atol=0.00002)
print("Signals: 1171 x 5200 steps, partition and force summaries matched")
for md in Path(".").glob("*.md"):
    for link in re.findall(r"\]\(([^)]+)\)", md.read_text()):
        if not link.startswith("http"):
            assert Path(link).exists(), (md, link)
print("PASS: files and local document links validated")
