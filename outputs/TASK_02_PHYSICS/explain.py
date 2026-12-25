from freeze import read
import pandas as pd, numpy as np

a = read("CONTACT_ANALYSIS.csv").copy()
s = read("PARAMETER_SENSITIVITY.csv")
a["phase"] = pd.cut(
    a.peak_time_s,
    [-1, 2.6, 6.3, 7.1, 8.2, 9.3, 10, 13.1],
    right=False,
    labels=["approach", "close", "lift", "hold", "transport", "lower", "release"],
)
subsets = {
    "Y2": a[a.Y2 == 1],
    "Y4": a[a.Y4 == 1],
    "Y2_gt5": a[(a.Y2 == 1) & (a.depth_mm_max > 5)],
    "Y4_gt5": a[(a.Y4 == 1) & (a.depth_mm_max > 5)],
}
for key, d in subsets.items():
    print(key)
    print(pd.crosstab(d.object_id, d.phase).to_string())
    print(d.peak_geom.value_counts().head().to_dict())
    print(
        "n, >5mm, 100ms through Y2, hold 100ms(total), >3 sustained, Y2 flag",
        len(d),
        sum(d.depth_mm_max > 5),
        sum(d.through_Y2_longest5_s >= 0.1),
        sum(d.Y2_air_gt5_s >= 0.1),
        sum(d.through_Y2_longest3_s >= 0.5),
        sum(d.Y2_penetration),
    )
    print(
        "by object",
        d.groupby("object_id")
        .through_Y2_longest5_s.apply(lambda v: (v >= 0.1).sum())
        .to_dict(),
    )
a.groupby(["object_id", "Y2", "Y4", "phase", "peak_geom"], observed=True).size().rename(
    "n"
).to_csv("TABLES/peak_phases.csv")
for sub in [a, subsets["Y2"]]:
    print(
        sub.groupby("object_id")[
            [
                "depth_mm_max",
                "longest5_s",
                "over5_s",
                "air_depth_mean_mm",
                "normal_N_max",
                "tangent_N_max",
                "air_hand_normal_N",
                "air_hand_z_N",
                "air_hand_normal_z_N",
                "air_tangential_z_N",
                "pad_air_N",
                "nonpad_air_N",
                "palm_air_N",
                "hold_slip_mm",
                "lift_speed_m_s_max",
                "lift_accel_m_s2_max",
            ]
        ]
        .median()
        .round(3)
        .to_string()
    )
print(
    a.nlargest(3, "depth_mm_max")[
        [
            "trial_id",
            "Y2",
            "peak_time_s",
            "peak_geom",
            "depth_mm_max",
            "longest5_s",
            "normal_N_max",
        ]
    ].to_string()
)
print("peak over time statistics")
print(
    read("TABLES/pooled_steps.csv")
    .query("metric=='depth_mm'")
    .round(2)
    .to_string(index=False)
)
p = s.pivot(index="trial_id", columns="group", values="Y2")
t = a[a.trial_id.isin(p.index)].set_index("trial_id")
z = p.ne(p.P0, axis=0)
print(
    "any flip",
    z.any(axis=1).sum(),
    "Y2positive flip",
    sum(z.any(axis=1) & p.P0.eq(1)),
    "f4",
    z[["P4L", "P4H"]].any(axis=1).sum(),
)
for n, cond in [("deep", t.depth_mm_max > 5), ("all", t.depth_mm_max >= 0)]:
    idx = t[cond & t.Y2.eq(1)].index
    print(n, len(idx), p.loc[idx].sum().to_dict())
    print(
        "P3 by object",
        s[(s.trial_id.isin(idx)) & s.group.isin(["P0", "P3"])]
        .groupby(["object_id", "group"])[["Y2", "depth_mm_max", "normal_N_max"]]
        .agg(
            {
                "Y2": ["sum", "size"],
                "depth_mm_max": ["median"],
                "normal_N_max": ["median"],
            }
        )
        .round(3)
        .to_string(),
    )
print(
    "nominal high", t[t.Y2_confidence == "higher"].groupby(["object_id", "Y2"]).size()
)
print(
    "Y2 active hand contact",
    subsets["Y2"]
    .groupby("object_id")[
        [
            "air_pad_fraction",
            "air_palm_fraction",
            "pad_air_N",
            "nonpad_air_N",
            "palm_air_N",
        ]
    ]
    .mean()
    .round(3),
)
print("max base residual", a.air_force_balance_N.max())
