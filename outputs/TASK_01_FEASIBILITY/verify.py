"""Recompute scores from saved arrays, sample contact penetration, check identity and seeds."""

from execute import *
import csv, sys, time as wall


def verify(row):
    k = row["object_id"]
    uid = row["trial_id"]
    p, e, v = [
        np.array(json.loads(row[x]) if isinstance(row[x], str) else row[x])
        for x in [
            "ground_truth_object_pose",
            "estimated_object_pose",
            "position_perturbation",
        ]
    ]
    assert np.allclose(p[:3] + v, e[:3]) and np.array_equal(p[3:], e[3:])
    a = np.random.default_rng(int(row["random_seed"])).uniform(-np.pi, np.pi)
    assert np.allclose(
        v, float(row["mm"]) * 0.001 * np.array([np.cos(a), np.sin(a), 0])
    )
    if not int(row["executed"]):
        assert row.get("place_success") in ("", None)
        return
    with np.load(row["trace"]) as z:
        s = {n: z[n] for n in z.files}
    assert all(np.isfinite(v).all() and len(v) == 5200 for v in s.values())
    assert np.allclose(s["q"][0, 18:], p)
    res = score(k, s)
    for key, val in res.items():
        if key == "failure_reason":
            assert val == row[key]
        elif key != "final_pose":
            assert np.isclose(float(row[key]), val)
    m = model(k)
    d = mj.MjData(m)
    hand = m.body("target").id
    depth = 0
    pad = set()
    for i in range(960, 4800, 20):
        d.qpos[:] = s["q"][i]
        mj.mj_fwdPosition(m, d)
        for contact in d.contact:
            x, y = contact.geom
            if m.geom_bodyid[x] == hand:
                x, y = y, x
            if m.geom_bodyid[y] != hand or not m.geom(x).name.startswith("revo_right"):
                continue
            depth = max(depth, -contact.dist)
            if 2840 <= i < 3720 and "touch" in m.geom(x).name:
                pad.add(m.geom(x).name.split("_")[2])
    qs = s["q"]
    f = s["forces"]
    deviation = np.abs(
        qs[:, [9, 11, 13, 15, 17]]
        - qs[:, [8, 10, 12, 14, 16]] * [1, 1.155, 1.155, 1.155, 1.155]
    )
    touch = np.flatnonzero(f[3720:, 0] > 0.01)
    return dict(
        trial_id=uid,
        object_id=k,
        place_success=res["place_success"],
        sample_peak_depth_mm=depth * 1000,
        touch_in_air="+".join(sorted(pad)),
        peak_coupling_rad=deviation.max(),
        air_normal_N=f[2840:3720, 1:7].sum(1).mean(),
        first_table_s=(touch[0] + 3720) * dt if len(touch) else None,
        hand_N_at_table=f[3720 + touch[0], 1:7].sum() if len(touch) else None,
    )


def allrows():
    if "live" not in sys.argv:
        yield from csv.DictReader(open("GRASP_RESULTS.csv"))
        return
    for name, count in [("pilot", 100), ("remainder", 1150)]:
        with open("DATASET/" + name + ".jsonl") as f:
            for _ in range(count):
                line = ""
                while not line.endswith("\n"):
                    line += f.readline()
                    if not line.endswith("\n"):
                        wall.sleep(1)
                yield json.loads(line)


if __name__ == "__main__":
    for name, rows in [
        ("oracle", csv.DictReader(open("ORACLE.csv"))),
        ("batch", allrows()),
    ]:
        with open("audit_" + name + ".csv", "w") as f:
            writer = None
            n = 0
            for row in rows:
                s = verify(row)
                n += 1
                if s:
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=list(s))
                        writer.writeheader()
                    writer.writerow(s)
                    f.flush()
            print(name, n, "verified", flush=True)
