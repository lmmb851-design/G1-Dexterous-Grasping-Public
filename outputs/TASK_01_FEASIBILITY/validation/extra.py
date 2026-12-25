import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis_day1 import *

d = augmented("GRASP_RESULTS.csv", "audit_batch.csv")
q = groups(d)
full = q[q.n_exec.eq(5)]
v = d.merge(full[["object_id", "scene_id", "candidate_id"]])
print(
    "matched\n", read(tables / "matched_error.csv").iloc[:, :7].to_string(index=False)
)
print("transport examples")
print(
    v.groupby(["object_id", "scene_id", "candidate_id"])
    .transport_success.mean()
    .unstack()
    .groupby(level=0)
    .head(1)
    .to_string()
)
print(
    v.groupby(["object_id", "scene_id", "candidate_id"])
    .controlled_place.mean()
    .unstack()
    .groupby(level=0)
    .head(1)
    .to_string()
)
for k in ("transport_success", "controlled_place"):
    a = v.pivot(index=["object_id", "scene_id", "candidate_id"], columns="mm", values=k)
    print(k, pd.crosstab(a[0], a[10]))
    print(a[(a[0] == 1) & (a[10] == 0)].head().to_string())
e = d[d.executed == 1]
print("strict + raw", e.groupby("object_id")[stages].mean().round(3).to_string())
print(e.groupby("object_id").outcome.value_counts().unstack().to_string())
print(
    "unique feature combos",
    len(
        np.unique(
            np.concatenate(
                [
                    a.reshape(len(e), -1)
                    for name, a in np.load(path / "inputs.npz").items()
                    if name != "object_point_cloud"
                ],
                1,
            ),
            axis=0,
        )
    ),
)
print(e.pair.value_counts().head(6))
print(
    e[e.controlled_place == 1][
        [
            "air_min_mm",
            "carry_min_mm",
            "travel_mm",
            "error_mm",
            "end_move_mm",
            "end_rotation_deg",
        ]
    ].agg(["min", "max"])
)
print(
    "counts #moved fail per k",
    e[e.grasp_success.eq(1) & e.transport_success.eq(0)].groupby("object_id").size(),
)
