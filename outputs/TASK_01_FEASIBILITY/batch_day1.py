from oracle import *
import csv

# azimuth, vertical offset, axial/lateral offset, opposition, preshape, distance
offsets = [
    (0, 0, 0, 0, 0, 0, 75),
    (3, 2, -2, 3, 0.03, 0.02, 70),
    (-4, 4, 2, 5, -0.04, 0.05, 80),
    (6, -3, 4, -4, 0.05, 0.025, 74),
    (-7, 6, -4, 6, -0.07, 0.06, 73),
    (9, 9, 0, -8, 0.09, 0.09, 80),
    (-10, -6, 5, 9, -0.06, 0.07, 65),
    (1, 12, -8, -12, -0.1, 0.1, 85),
    (17, 3, 7, 12, 0.12, 0.11, 82),
    (-19, -8, -5, 10, -0.09, 0.04, 75),
]
errors = [0, 3, 5, 8, 10]


def variant(k, i):
    a, z, x, y, aux, spread, dist = offsets[i]
    kw = nominal(k)
    for key, value in zip(
        ("a", "z", "x", "y", "aux", "spread"), (a, z, x, y, aux, spread)
    ):
        kw[key] = kw.get(key, 0) + value
    kw["dist"] = dist
    return kw


def task(args):
    k, j, i, mm = args
    seed = 12000000 + int(k) * 10000 + j * 1000 + i * 10 + errors.index(mm)
    return trial(k, j, i, variant(k, i), mm, seed, "DATASET/traces")


def check(df):
    assert df.trial_id.is_unique
    assert (
        df.groupby(["object_id", "scene_id", "candidate_id"])
        .mm.apply(lambda x: sorted(x) == errors)
        .all()
    )
    ex = df[df.executed == 1]
    assert ex.groupby(["object_id", "scene_id"]).initial_hash.nunique().max() == 1
    assert ex.place_success.nunique() == 2
    assert (
        not ex[
            [
                "grasp_success",
                "lift_success",
                "transport_success",
                "place_success",
                "slip_distance",
                "failure_reason",
                "trace",
            ]
        ]
        .isna()
        .any()
        .any()
    )
    assert all(Path(p).exists() for p in ex.trace)
    assert np.allclose(
        np.linalg.norm(np.stack(df.position_perturbation), axis=1) * 1000, df.mm
    )


if __name__ == "__main__":
    o = pd.read_csv("ORACLE.csv")
    assert (o.groupby("object_id").place_success.sum() >= 2).sum() >= 2
    jobs = [
        (k, j, i, mm)
        for j in range(5)
        for i in [0, 3, 6, 8, 1, 2, 4, 5, 7, 9]
        for k in meta
        for mm in errors
    ]
    path = Path("DATASET")
    mode = sys.argv[1]
    if mode == "resume":
        assert json.load(open(path / "pilot_check.json"))["checks_passed"]
        pilot = pd.DataFrame([json.loads(l) for l in open(path / "pilot.jsonl")])
        check(pilot)
    else:
        (path / "traces").mkdir()
    Path("timing.json").write_text(
        json.dumps(
            dict(
                seconds=timing,
                close_rad_s=(np.array(hand["close"]["slew_rate_rad_s"]) * 2.2).tolist(),
                open_rad_s=hand["preshape"]["slew_rate_rad_s"],
                dt=dt,
            ),
            indent=2,
        )
    )
    warm()
    with mp.Pool(12) as pool:
        for name, part in [("pilot", jobs[:100]), ("remainder", jobs[100:])]:
            if name == "pilot" and mode == "resume":
                continue
            if name == "remainder" and mode == "pilot":
                break
            start = perf_counter()
            rows = []
            with open(path / (name + ".jsonl"), "x") as out:
                for row in pool.imap_unordered(task, part):
                    rows.append(row)
                    print(json.dumps(row, allow_nan=False), file=out, flush=True)
                    if len(rows) % 50 == 0:
                        print(
                            name,
                            len(rows),
                            round(perf_counter() - start, 2),
                            flush=True,
                        )
            df = pd.DataFrame(rows)
            sec = perf_counter() - start
            df.to_csv(path / (name + ".csv"), index=False)
            check(df)
            print(df.groupby(["object_id", "failure_reason"]).size(), flush=True)
            (path / (name + "_check.json")).write_text(
                json.dumps(
                    dict(
                        trials=len(df),
                        seconds=sec,
                        executed=int(df.executed.sum()),
                        success=int(df.place_success.sum()),
                        checks_passed=True,
                    ),
                    indent=2,
                )
            )
            if name == "pilot":
                pilot = df
            else:
                pd.concat([pilot, df]).sort_values(
                    ["object_id", "scene_id", "candidate_id", "mm"]
                ).to_csv("GRASP_RESULTS.csv", index=False)
