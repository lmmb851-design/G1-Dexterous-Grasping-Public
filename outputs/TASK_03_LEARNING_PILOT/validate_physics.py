from freeze import *

f = pd.DataFrame(map(json.loads, open("runs/frozen.jsonl"))).sort_values(
    ["trial_id", "mode", "group"]
)
assert len(f) == 600 and not f.duplicated(["trial_id", "mode", "group"]).any()
assert (
    f.groupby("trial_id")[["initial_hash", "control_hash"]].nunique().eq(1).all().all()
)
base = (
    read("../TASK_02_PHYSICS/PARAMETER_SENSITIVITY.csv")
    .query("group=='P0'")
    .set_index("trial_id")
)
orig = f.query("mode=='F0'").set_index("trial_id")
for c in ["initial_hash", "control_hash", "Y1", "Y2", "Y3", "Y4"]:
    assert base.loc[orig.index, c].eq(orig[c]).all()
f["condition"] = np.where(f["mode"] == "F0", "F0", f.group)
f["ns_fraction"] = f.ns_unfinished / f.island_steps
f["pad_hit"] = f.pad_s.gt(0)
f["prox_hit"] = f.prox_s.gt(0)
f["palm_hit"] = f.palm_s.gt(0)
f.to_csv("CONTACT_VALIDATION.csv", index=False)
f.query("group=='P0'").to_csv("BEFORE_AFTER.csv", index=False)
r = []
changes = []
for split in ["test", "debug", "all"]:
    for k in ["all", *sorted(f.object_id.unique())]:
        s = f[
            (f.split.eq(split) | (split == "all")) & (f.object_id.eq(k) | (k == "all"))
        ]
        for g, v in s.groupby("condition"):
            z = dict(split=split, object_id=k, condition=g, n=len(v))
            z.update(
                v[
                    "Y1 Y2 Y3 Y4 peak5 long5 deep_pre selfhit wrist pad_hit prox_hit palm_hit high_N sat_hold ns_fraction newton_unfinished".split()
                ].mean()
            )
            for c in "depth_mm_max normal_N_max air_hand_normal_N max100_N tau_abs_max tau_hold_avg ns_res95 prox_air_N pad_air_N palm_air_N".split():
                for h in [50, 95, 99, 100]:
                    z[c + "_" + str(h)] = np.percentile(v[c], h)
            r.append(z)
            for y in ["Y1", "Y2", "Y3", "Y4"]:
                u = s.pivot(index="trial_id", columns="condition", values=y)
                ref = "F0" if g == "P0" else "P0"
                if g == "F0":
                    continue
                d = u[g] - u[ref]
                changes.append(
                    dict(
                        split=split,
                        object_id=k,
                        condition=g,
                        reference=ref,
                        label=y,
                        n=len(d),
                        loss=sum(d < 0),
                        gain=sum(d > 0),
                        flip=d.abs().mean(),
                    )
                )
r = pd.DataFrame(r)
h = pd.DataFrame(changes)
r.to_csv("TABLES/groups.csv", index=False)
h.to_csv("TABLES/flips.csv", index=False)
t = r.query("split=='test' and object_id=='all'").set_index("condition")
a = h.query("split=='test' and label=='Y2'").pivot(
    index="object_id", columns="condition", values="flip"
)
print(t.iloc[:, :20].round(4).T.to_string())
print(a)
ok = (
    t.loc["P0", "long5"] <= 0.05
    and t.loc["P0", "max100_N_50"] <= 2 / 3 * t.loc["F0", "max100_N_50"]
    and f.newton_unfinished.max() == 0
    and a.loc["all", ["P1", "P2"]].max() <= 0.10
)
print("gate", ok)
Path("TABLES/gate.json").write_text(
    json.dumps(dict(passed=bool(ok), test=80, debug=20))
)
