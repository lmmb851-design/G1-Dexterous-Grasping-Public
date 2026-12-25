"""Contact statistics for the exact original trajectories; do not modify TASK_01."""

from gate import *
from freeze import S, read, raw
from pathlib import Path
from collections import defaultdict


def full():
    d = loadlog("paired")
    out = pd.concat([d[d.group.eq("P0")], loadlog("original")], ignore_index=True)
    a = raw()
    assert (
        out.exact_trace.eq(1).all()
        and len(out) == 1171
        and set(out.trial_id) == set(a[a.executed.eq(1)].trial_id)
    )
    out = out.merge(
        a[
            [
                "trial_id",
                "sample_peak_depth_mm",
                "trace",
                "ground_truth_object_pose",
                "estimated_object_pose",
                "position_perturbation",
            ]
        ],
        on="trial_id",
        validate="1:1",
    )
    return out.sort_values("trial_id").reset_index(drop=True)


def longest(v):
    x = np.flatnonzero(np.diff(np.r_[False, v, False].astype("i")))
    return 0.0025 * max(x[1::2] - x[::2], default=0)


def details(d):
    geoms = read("TABLES/geoms.csv")
    gmap = {int(r.id): r.name for r in geoms.itertuples() if r.scope == "common"}
    per = []
    extra = []
    pooled = []
    for k, g in d.groupby("object_id"):
        all_steps = []
        for r in g.itertuples():
            with np.load("runs/" + r.trial_id + ".npz") as z:
                b = z["signal"]
                a = z["by_geom"]
            assert b.shape == (5200, 32) and np.isfinite(b).all()
            all_steps.append(b[:, [8, 11, 9, 10, 15]].copy())
            for gi in np.where(a[:, 1] > 0)[0]:
                per.append([r.trial_id, k, r.Y2, gmap[gi], *a[gi]])
            rec = dict(trial_id=r.trial_id)
            with np.load(S / r.trace) as state:
                speed = np.linalg.norm(state["speed"][:, :3], axis=1)
            for y, stop in zip(ys, [2520, 3280, 3720, 5200]):
                w = b[:stop]
                flags = {
                    "penetration": longest(w[:, 8] > 5) >= 0.10
                    or longest(w[:, 8] > 3) >= 0.50,
                    "wrist": (w[:, 16] > 0.01).any(),
                    "self": (w[:, 17] > 0.01).any(),
                    "velocity": speed[:stop].max() > 0.8,
                    "force": longest(w[:, 11] > 250) >= 0.05,
                    "numerical": r.warning > 0
                    or r.iter_cap_steps > 0
                    or (y != "Y1" and r.Y2 and r.air_force_balance_N > 0.05),
                }
                rec.update({y + "_" + key: int(value) for key, value in flags.items()})
            for title, j in [("pad", 12), ("nonpad", 13), ("palm", 14)]:
                rec[title + "_impulse_Ns"] = np.sum(b[:, j], dtype=float) * 0.0025
                rec[title + "_air_N"] = np.mean(b[2840:3280, j], dtype=float)
            rec["first_gt5_s"] = (
                np.flatnonzero(b[:, 8] > 5)[0] * 0.0025 if (b[:, 8] > 5).any() else None
            )
            rec["wrist_air_peak_N"] = b[2840:3280, 16].max()
            rec["self_air_peak_N"] = b[2840:3280, 17].max()
            rec["Y2_over5_s"] = np.sum(b[:3280, 8] > 5) * 0.0025
            rec["Y2_air_gt5_s"] = np.sum(b[2840:3280, 8] > 5) * 0.0025
            rec["lift_min_hand_z_N"] = b[2840:3280, 10].min()
            rec["lift_max_hand_z_N"] = b[2840:3280, 10].max()
            rec["air_hand_z_over_weight"] = r.air_hand_z_N / r.weight_N
            rec["slip_mm"] = r.slip_distance * 1000
            extra.append(rec)
        w = np.vstack(all_steps)
        for subgroup, select in [("all", w), ("hand_loaded", w[w[:, 1] > 0.01])]:
            for j, n in enumerate(
                ["depth_mm", "normal_N", "tangent_N", "hand_z_N", "all_contact_z_N"]
            ):
                pooled.append(
                    [
                        k,
                        subgroup,
                        len(select),
                        n,
                        *np.percentile(select[:, j], [0, 50, 95, 99, 100]),
                    ]
                )
    pd.DataFrame(
        pooled, columns="object_id window steps metric min p50 p95 p99 max".split()
    ).to_csv("TABLES/pooled_steps.csv", index=False)
    pd.DataFrame(
        per,
        columns="trial_id object_id Y2 geom max_depth_mm normal_impulse_Ns tangent_impulse_Ns max_normal_N z_impulse_Ns air_z_impulse_Ns".split(),
    ).to_csv("TABLES/contact_pairs.csv", index=False)
    return d.merge(pd.DataFrame(extra), on="trial_id", validate="1:1")


def flag(d):
    paired = loadlog("paired")
    status = []
    for lab in ys:
        p = paired.pivot(index="trial_id", columns="group", values=lab)
        f = p.ne(p.P0, axis=0)
        for col, groups in [
            ("num_flip", ["P1", "P2"]),
            ("model_flip", ["P3"]),
            ("friction_flip", ["P4L", "P4H"]),
        ]:
            d[lab + "_" + col] = d.trial_id.map(
                f[groups].any(axis=1).astype(int)
            ).astype("Int64")
        flags = [
            lab + "_" + x
            for x in [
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
        ]
        suspect = d[flags].fillna(0).max(axis=1) > 0
        d[lab + "_confidence"] = np.where(
            suspect, "review", np.where(d.trial_id.isin(p.index), "higher", "unknown")
        )
        for k in ["all"] + sorted(d.object_id.unique()):
            g = d if k == "all" else d[d.object_id.eq(k)]
            for y in [0, 1]:
                sub = g[g[lab].eq(y)]
                status.append(
                    [
                        k,
                        lab,
                        y,
                        len(sub),
                        *(
                            sum(sub[lab + "_confidence"].eq(n))
                            for n in ["higher", "review", "unknown"]
                        ),
                    ]
                )
    status = pd.DataFrame(
        status,
        columns="object_id label original_value count higher review unknown".split(),
    )
    status.to_csv("TABLES/confidence_counts.csv", index=False)
    print(
        status[(status.label == "Y2") | (status.object_id == "all")].to_string(
            index=False
        )
    )
    d["uncalibrated_physics"] = 1
    a = raw()[
        [
            "trial_id",
            "object_id",
            "executed",
            "failure_reason",
            "grasp_success",
            "lift_success",
            "transport_success",
            "place_success",
            "controlled_place",
        ]
    ]
    cols = [n for n in d if n.startswith(tuple(ys))] + ["uncalibrated_physics"]
    result = a.merge(d[["trial_id"] + cols], on="trial_id", how="left", validate="1:1")
    result.to_csv("LABELS.csv", index=False)
    return d


def summarize(d):
    m = [
        "depth_mm_max",
        "active_p95_mm",
        "active_p99_mm",
        "over1_s",
        "over3_s",
        "over5_s",
        "longest0_s",
        "longest1_s",
        "longest3_s",
        "longest5_s",
        "pad_s",
        "nonpad_s",
        "palm_s",
        "wrist_s",
        "self_s",
        "normal_N_max",
        "tangent_N_max",
        "max_single_normal_N",
        "hand_z_N_max",
        "air_hand_z_N",
        "air_hand_normal_N",
        "air_tangent_N",
        "air_hand_z_over_weight",
        "air_force_balance_N",
        "air_net_z_N",
        "air_depth_mean_mm",
        "lift_speed_m_s_max",
        "lift_accel_m_s2_max",
        "slip_mm",
        "hold_slip_mm",
        "pad_air_N",
        "nonpad_air_N",
        "palm_air_N",
        "air_wrist_z_N",
    ]
    out = []
    for k in ["all"] + sorted(d.object_id.unique()):
        g = d if k == "all" else d[d.object_id == k]
        for title, v in [
            ("all", g),
            ("Y2_pass", g[g.Y2 == 1]),
            ("Y2_fail", g[g.Y2 == 0]),
            ("Y4_pass", g[g.Y4 == 1]),
        ]:
            if not len(v):
                continue
            for key in m:
                out.append(
                    [
                        k,
                        title,
                        len(v),
                        key,
                        v[key].mean(),
                        *np.percentile(v[key], [0, 50, 95, 99, 100]),
                    ]
                )
            print(
                k,
                title,
                len(v),
                "peak5",
                sum(v.depth_mm_max > 5),
                "long5",
                sum(v.longest5_s >= 0.1),
                "hold5",
                sum(v.Y2_air_gt5_s >= 0.1),
                "wrist/self",
                sum(v.wrist_s > 0),
                sum(v.self_s > 0),
                "depth median",
                round(v.depth_mm_max.median(), 3),
                "depth max",
                round(v.depth_mm_max.max(), 3),
            )
    pd.DataFrame(
        out,
        columns="object_id subset trials metric mean min median p95 p99 max".split(),
    ).to_csv("TABLES/contact_summary.csv", index=False)
    d.groupby(["object_id", "peak_geom"]).size().rename("n").to_csv(
        "TABLES/peak_pairs.csv"
    )
    cols = [
        "Y2_" + n
        for n in [
            "penetration",
            "force",
            "velocity",
            "wrist",
            "self",
            "numerical",
            "model_flip",
            "num_flip",
            "friction_flip",
        ]
    ]
    print(d.groupby(["Y2", "object_id"])[cols].sum().to_string())
    print(
        "count Y4 old/new >5",
        sum((d.Y4 == 1) & (d.sample_peak_depth_mm > 5)),
        sum((d.Y4 == 1) & (d.depth_mm_max > 5)),
    )
    print(
        "lift support",
        d[d.Y2 == 1][
            [
                "air_hand_z_over_weight",
                "air_force_balance_N",
                "wrist_air_peak_N",
                "self_air_peak_N",
            ]
        ]
        .agg(["min", "max", "median"])
        .to_string(),
    )


if __name__ == "__main__":
    d = flag(details(full()))
    d.to_csv("CONTACT_ANALYSIS.csv", index=False)
    summarize(d)
