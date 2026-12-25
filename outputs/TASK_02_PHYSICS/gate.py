from pathlib import Path
import pandas as pd, numpy as np, json

groups = ["P0", "P1", "P2", "P3", "P4L", "P4H"]
ys = ["Y1", "Y2", "Y3", "Y4"]


def loadlog(n):
    return pd.DataFrame(map(json.loads, open("runs/" + n + ".jsonl")))


def flip(d):
    allrows = []
    for name in ["all", *sorted(d.object_id.unique())]:
        f = d if name == "all" else d[d.object_id == name]
        a = f[f.group == "P0"].set_index("trial_id")
        for g in groups:
            b = f[f.group == g].set_index("trial_id").loc[a.index]
            for y in ys:
                loss = int(((a[y] == 1) & (b[y] == 0)).sum())
                gain = int(((a[y] == 0) & (b[y] == 1)).sum())
                allrows.append(
                    dict(
                        object_id=name,
                        group=g,
                        label=y,
                        n=len(a),
                        P0_success=a[y].sum(),
                        success=b[y].sum(),
                        rate=b[y].mean(),
                        loss=loss,
                        gain=gain,
                        flipped=loss + gain,
                        flip_rate=(loss + gain) / len(a),
                    )
                )
    return pd.DataFrame(allrows)


def gate():
    d = loadlog("paired")
    assert (
        len(d) == 600
        and len(d.trial_id.unique()) == 100
        and set(d.group) == set(groups)
        and not d.duplicated(["trial_id", "group"]).any()
    )
    assert (
        d.groupby("trial_id")[
            ["initial_hash", "control_hash", "seed", "mm", "dx_mm", "dy_mm"]
        ]
        .nunique()
        .eq(1)
        .all()
        .all()
    )
    assert d[d.group == "P0"].exact_trace.eq(1).all() and d.warning.max() == 0
    d.sort_values(["trial_id", "group"]).to_csv(
        "PARAMETER_SENSITIVITY.csv", index=False
    )
    f = flip(d)
    f.to_csv("LABEL_FLIP_ANALYSIS.csv", index=False)
    n = f[(f.label == "Y2") & f.group.isin(["P1", "P2"])].pivot(
        index="object_id", columns="group", values="flip_rate"
    )
    ok = n.loc["all"].le(0.2).all() and n.drop("all").le(0.2).all(axis=1).sum() >= 2
    print(n)
    print(f.loc[(f.object_id == "all") & (f.label == "Y2")].to_string(index=False))
    Path("evidence/gate.json").write_text(
        json.dumps(
            dict(
                passed=bool(ok), Y2_flip=n.to_dict(), verified_original=100, paired=600
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    gate()
