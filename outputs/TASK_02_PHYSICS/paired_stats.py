from gate import *


def analyze():
    d = loadlog("paired")
    base = d[d.group.eq("P0")].set_index("trial_id")
    d["depth_delta_mm"] = d.depth_mm_max - d.trial_id.map(base.depth_mm_max)
    d["load_delta_N"] = d.normal_N_max - d.trial_id.map(base.normal_N_max)
    d["held_delta_mm"] = d.air_depth_mean_mm - d.trial_id.map(base.air_depth_mean_mm)
    d["base_y2"] = d.trial_id.map(base.Y2)
    summary = []
    for key in ["all"] + sorted(d.object_id.unique()):
        for g in groups:
            s = d[d.group == g]
            if key != "all":
                s = s[s.object_id.eq(key)]
            row = dict(object_id=key, group=g, n=len(s), **{k: s[k].sum() for k in ys})
            for col in [
                "depth_mm_max",
                "active_p95_mm",
                "longest5_s",
                "over5_s",
                "normal_N_max",
                "tangent_N_max",
                "max_single_normal_N",
                "air_hand_normal_N",
                "air_tangent_N",
                "air_hand_z_N",
                "air_depth_mean_mm",
                "hold_slip_mm",
                "depth_delta_mm",
                "load_delta_N",
                "iterations_mean",
                "iterations_max",
                "air_force_balance_N",
            ]:
                for suffix, quant in [
                    ("p50", 0.5),
                    ("p95", 0.95),
                    ("p99", 0.99),
                    ("max", 1.0),
                ]:
                    row[col + "_" + suffix] = s[col].quantile(quant)
            row["cap_trials"] = sum(s.iter_cap_steps > 0)
            row["among_P0_lift_median_hold_depth_mm"] = s[
                s.base_y2 == 1
            ].air_depth_mean_mm.median()
            row["matched_both_lift"] = sum((s.base_y2 == 1) & (s.Y2 == 1))
            row["among_both_lift_delta_mm"] = s[
                (s.base_y2 == 1) & (s.Y2 == 1)
            ].held_delta_mm.median()
            summary.append(row)
    s = pd.DataFrame(summary)
    s.to_csv("TABLES/parameter_distributions.csv", index=False)
    print(
        s.head(6)[
            [
                "group",
                "Y1",
                "Y2",
                "Y3",
                "Y4",
                "depth_mm_max_p50",
                "depth_mm_max_p95",
                "normal_N_max_p50",
                "normal_N_max_p95",
                "tangent_N_max_p50",
                "iterations_max_max",
                "matched_both_lift",
                "among_both_lift_delta_mm",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )
    f = flip(d)
    print(f[(f.object_id == "all") & (f.label != "Y1")].to_string(index=False))
    print(
        f[f.label == "Y2"]
        .pivot(index="object_id", columns="group", values="flipped")
        .to_string()
    )
    print("N substep only", sum(d.substep_extra_hit))
    d.to_csv("TABLES/paired_changes.csv", index=False)


if __name__ == "__main__":
    analyze()
