from dataset import *

a = read(D / "trials.csv")
u = a[a.executed == 0]
u.groupby(["object_id", "failure_reason"]).size().rename("n").to_csv(
    "TABLES/rejected.csv"
)
s = a[a.executed == 1].copy()
s["stage"] = np.select(
    [s.Y1.eq(0), s.Y2.eq(0), s.Y3.eq(0), s.Y4.eq(0)],
    ["Y1", "Y2", "Y3", "Y4"],
    default="ok",
)
s.groupby(["object_id", "stage", "failure_reason"], dropna=False).size().rename(
    "n"
).to_csv("TABLES/stages.csv")
s[s.self_pre == 1].groupby(
    ["object_id", "unexpected_pair"], dropna=False
).size().rename("n").to_csv("TABLES/self_pairs.csv")
out = s[s.long5 == 1].copy()
out["phase"] = pd.cut(
    out.peak_time_s,
    [-1, 2.6, 6.3, 7.1, 8.2, 9.3, 10, 11.25, 13.1],
    right=False,
    labels=[
        "approach",
        "close",
        "lift",
        "hold",
        "transport",
        "lower",
        "release",
        "withdraw",
    ],
)
out[
    [
        "trial_id",
        "object_id",
        "peak_time_s",
        "phase",
        "peak_geom",
        "depth_mm_max",
        "longest5_s",
        "through_Y2_longest5_s",
        "deep_pre",
        "Y2",
        "Y4",
    ]
].to_csv("TABLES/lasting.csv", index=False)
print(out.groupby(["object_id", "peak_geom", "phase"], observed=True).size())
print(
    "long5 pre",
    sum(out.through_Y2_longest5_s >= 0.10),
    "through Y2 rule",
    out.deep_pre.sum(),
)
