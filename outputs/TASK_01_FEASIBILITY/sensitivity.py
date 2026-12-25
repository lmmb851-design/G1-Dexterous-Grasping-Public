"""One paired solver check per object. Never mixed with the dataset."""

from oracle import *
from verify import verify
import csv
import copy


def diagnostic():
    rows = []
    dest = Path("diagnostic")
    dest.mkdir()
    examples = list(csv.DictReader(open("ORACLE.csv")))
    for k in meta:
        r = next(
            row
            for row in examples
            if row["object_id"] == k and row["place_success"] == "1"
        )
        p = np.array(json.loads(r["ground_truth_object_pose"]))
        m = model(k)
        cmd, why = plan(
            m,
            p,
            {
                key: json.loads(r[key])
                for key in [
                    "palm_relative_pose",
                    "approach_direction",
                    "hand_close_6d",
                    "hand_pregrasp_6d",
                    "pregrasp_distance",
                ]
            },
        )
        assert not why
        for ref in [0.020, 0.006]:
            test = copy.copy(m)
            for g in range(m.ngeom):
                if m.geom(g).name.startswith("revo_right_"):
                    test.geom_solref[g, 0] = ref
            evidence = {}
            s = simulate(test, p, cmd, evidence)
            measures = score(k, s)
            if ref == 0.020:
                with np.load(r["trace"]) as orig:
                    assert all(np.array_equal(orig[n], s[n]) for n in s)
                path = r["trace"]
            else:
                path = str(dest / (k + ".npz"))
                np.savez(path, **s)
            extra = verify(dict(r, **measures, **evidence, **{"trace": path}))
            rows.append({**extra, **measures, "hand_solref_s": ref, "trace": path})
            print(
                k,
                ref,
                extra["sample_peak_depth_mm"],
                measures["failure_reason"],
                flush=True,
            )
    pd.DataFrame(rows).to_csv(dest / "pairs.csv", index=False)


if __name__ == "__main__":
    diagnostic()
