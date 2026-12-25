"""Keep all raw outcomes. Derive a separate release-order audit and feature whitelist."""

from pathlib import Path
import numpy as np, pandas as pd, json
from collections import Counter

path = Path("DATASET")
tables = Path("TABLES")
tables.mkdir(exist_ok=True)
stages = [
    "grasp_success",
    "lift_success",
    "transport_success",
    "place_success",
    "controlled_place",
]


def read(name):
    return pd.read_csv(name, dtype={"object_id": str})


def augmented(name, audit):
    raw = read(name)
    a = read(audit)
    assert len(a) == raw.executed.sum()
    d = raw.merge(
        a.drop(columns=["place_success"]),
        how="left",
        on=["trial_id", "object_id"],
        validate="1:1",
    )
    assert d.loc[d.executed == 1, "sample_peak_depth_mm"].notna().all()
    d["controlled_place"] = np.where(
        d.executed == 1,
        (
            d.place_success.eq(1) & d.first_table_s.le(10) & d.hand_N_at_table.gt(0.1)
        ).astype(int),
        np.nan,
    )
    d["outcome"] = np.select(
        [
            d.ik_success.eq(0),
            d.executed.eq(0),
            d.grasp_success.eq(0),
            d.transport_success.eq(0),
            d.place_success.eq(0),
            d.controlled_place.eq(0),
        ],
        [
            "IK_rejected",
            "planning_collision",
            "grasp_failed",
            "grasped_transport_failed",
            "placement_failed",
            "release_order",
        ],
        default="controlled_success",
    )
    return d


def stats(d, key, file):
    g = d.groupby(key)
    out = g[stages].sum().astype(int)
    out.insert(0, "executed", g.executed.sum())
    out.insert(0, "attempts", g.size())
    for col in stages:
        out[col + "_rate"] = out[col] / out.executed
    out.to_csv(tables / file)
    return out.iloc[:, :7]


def groups(w):
    c = w.groupby(["object_id", "scene_id", "candidate_id"])
    q = c[stages].mean()
    q["n_exec"] = c.executed.sum()
    q["trials"] = c.size()
    q["nominal_executable"] = c.apply(
        lambda s: int(s.loc[s.mm == 0, "executed"].iloc[0])
    )
    return q.reset_index()


def audit_metrics(d):
    e = d[d.executed == 1]
    q = groups(d)
    assert (
        len(q) == 250
        and (q.trials == 5).all()
        and len(d) == 1250
        and d.random_seed.nunique() == 1250
    )
    assert d.loc[d.executed.eq(0), stages].isna().all().all()
    assert (e.groupby(["object_id", "scene_id"]).initial_hash.nunique() == 1).all()
    assert (np.diff(e[stages].values, axis=1) <= 0).all()
    assert len(set(e.trace)) == len(e)
    for f in d.object_point_cloud.unique():
        a = np.load(f)["object_point_cloud"]
        assert a.shape == (2048, 3) and np.isfinite(a).all()
    q.to_csv(tables / "quality.csv", index=False)
    full = q[q.n_exec == 5]
    by = full.groupby(["object_id", "scene_id"])
    coverage = by[stages].agg(lambda x: x.max() - x.min())
    coverage.to_csv(tables / "within_scene_spread.csv")
    print(
        "independent",
        q.n_exec.value_counts().to_dict(),
        "nominal",
        q.nominal_executable.sum(),
    )
    print(
        "range>0",
        coverage.gt(0).sum().to_dict(),
        "range>=0.4",
        coverage.ge(0.39999).sum().to_dict(),
    )
    for col in stages:
        print(col, full[col].value_counts().sort_index().to_dict())
    full_keys = full[["object_id", "scene_id", "candidate_id"]]
    common = d.merge(full_keys)
    stats(common, "mm", "matched_error.csv")
    for key, name in [
        ("object_id", "objects"),
        ("candidate_id", "variants"),
        ("mm", "error"),
    ]:
        print(stats(d, key, name + ".csv").to_string())
    print("counts", d.outcome.value_counts().to_dict())
    print("failure", d.failure_reason.value_counts().to_dict())
    print("distribution", d[stages].sum().to_dict())
    for k in ["failure_reason", "outcome", "pair"]:
        d[k].value_counts().to_csv(tables / (k + ".csv"))
    print(
        "timing",
        e.execution_time.mean(),
        e.planning_time.mean(),
        d.planning_time.mean(),
        (d.planning_time + d.execution_time).mean(),
    )
    print(
        "quality",
        e[
            [
                "sample_peak_depth_mm",
                "peak_coupling_rad",
                "limit_over_rad",
                "peak_thumb_N",
            ]
        ]
        .max()
        .to_dict(),
    )
    print(
        "controlled",
        e[e.controlled_place == 1]
        .groupby("object_id")[
            ["sample_peak_depth_mm", "air_normal_N", "limit_over_rad"]
        ]
        .agg(["median", "max"])
        .round(4)
        .to_string(),
    )
    print(
        "wall",
        sum(
            json.load(open(path / (p + "_check.json")))["seconds"]
            for p in ["pilot", "remainder"]
        ),
    )
    print("alt", d[(d.place_success == 1) & (d.hand_N_at_table <= 0.1)].shape)
    # No object/scene index, seed, absolute position or evaluation data enter this array.
    order = np.random.default_rng(410).permutation(len(e))
    s = e.iloc[order].reset_index(drop=True)
    features = {
        col: np.array(s[col].map(json.loads).to_list(), dtype="f")
        for col in [
            "palm_relative_pose",
            "approach_direction",
            "hand_pregrasp_6d",
            "hand_close_6d",
        ]
    }
    features["pregrasp_distance"] = s.pregrasp_distance.to_numpy("f")
    clouds = {
        f: np.load(f)["object_point_cloud"] for f in s.object_point_cloud.unique()
    }
    features["object_point_cloud"] = np.stack([clouds[f] for f in s.object_point_cloud])
    assert all(np.isfinite(x).all() for x in features.values())
    np.savez_compressed(path / "inputs.npz", **features)
    s[["trial_id"] + stages].to_csv(path / "labels.csv", index_label="row_id")
    s[
        [
            "trial_id",
            "object_id",
            "scene_id",
            "candidate_id",
            "estimated_object_pose",
            "ground_truth_object_pose",
            "random_seed",
            "position_perturbation",
            "final_pose",
            "failure_reason",
            "trace",
        ]
    ].to_csv(path / "audit_only.csv", index_label="row_id")
    d[
        [
            "trial_id",
            "executed",
            "outcome",
            "controlled_place",
            "first_table_s",
            "hand_N_at_table",
            "sample_peak_depth_mm",
        ]
    ].to_csv(tables / "review.csv", index=False)


if __name__ == "__main__":
    o = augmented("ORACLE.csv", "audit_oracle.csv")
    print(stats(o, "object_id", "oracle.csv").to_string())
    d = augmented("GRASP_RESULTS.csv", "audit_batch.csv")
    audit_metrics(d)
