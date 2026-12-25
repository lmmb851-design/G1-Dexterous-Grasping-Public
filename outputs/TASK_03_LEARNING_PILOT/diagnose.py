import numpy as np, pandas as pd, glob, json

f = pd.DataFrame(map(json.loads, open("runs/frozen.jsonl")))
print(
    f[(f["split"] == "debug") & (f.group == "P0")]
    .groupby(["mode", "object_id"])[
        [
            "Y2",
            "peak5",
            "long5",
            "deep_pre",
            "air_hand_normal_N",
            "max100_N",
            "sat_hold",
            "ns_unfinished",
        ]
    ]
    .mean()
    .round(2)
    .to_string()
)
for p in sorted(glob.glob("runs/*_F*.npz")):
    z = np.load(p)
    t = slice(2840, 3280)
    q = z["states"][t][:, [8, 7, 10, 12, 14, 16]]
    h = z["ctrl"][t, :6]
    e = z["extra"][t]
    print(
        p,
        "err",
        (h - q).mean(0).round(3),
        "tau",
        e[:, :6].mean(0).round(2),
        "raw",
        e[:, 12:18].mean(0).round(1),
        "constraint",
        e[:, :8].mean(0)[6:].round(3),
    )
