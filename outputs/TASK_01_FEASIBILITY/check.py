from analysis_day1 import *
from verify import verify
import csv


def main():
    d = augmented("GRASP_RESULTS.csv", "audit_batch.csv")
    assert d.trial_id.nunique() == len(d) == 1250
    assert d.groupby(["object_id", "scene_id", "candidate_id"]).size().eq(5).all()
    ex = d[d.executed == 1]
    labels = read(path / "labels.csv")
    assert len(labels) == len(ex)
    joined = labels.merge(ex, on="trial_id", validate="1:1", suffixes=["", "_raw"])
    assert len(joined) == len(ex)
    with np.load(path / "inputs.npz") as data:
        assert set(data.files) == {
            "object_point_cloud",
            "palm_relative_pose",
            "approach_direction",
            "pregrasp_distance",
            "hand_pregrasp_6d",
            "hand_close_6d",
        }
        xyz = data["object_point_cloud"]
        assert xyz.shape == (len(labels), 2048, 3)
        for k, x in joined.groupby("object_id"):
            assert (
                xyz[x.row_id] == np.load(path / (k + ".npz"))["object_point_cloud"]
            ).all()
        for key in stages:
            assert joined[key].eq(joined[key + "_raw"]).all()
        for key in set(data.files) - {"object_point_cloud", "pregrasp_distance"}:
            assert np.allclose(
                data[key][joined.row_id], np.stack(joined[key].map(json.loads))
            )
        assert np.allclose(
            data["pregrasp_distance"][joined.row_id], joined.pregrasp_distance
        )
    raw = list(csv.DictReader(open("GRASP_RESULTS.csv")))
    for k in d.object_id.unique():
        row = next(r for r in raw if r["object_id"] == k and r["executed"] == "1")
        verify(row)
    print(
        "PASS: trial identities, labels, input isolation, point clouds and five trace spot checks"
    )


if __name__ == "__main__":
    main()

if __name__ == "__main__":
    import itertools

    a = {r["trial_id"]: r for r in csv.DictReader(open("GRASP_RESULTS.csv"))}
    seen = set()
    for line in itertools.chain(
        open("DATASET/pilot.jsonl"), open("DATASET/remainder.jsonl")
    ):
        r = json.loads(line)
        k = r["trial_id"]
        assert k not in seen
        seen.add(k)
        for field, v in r.items():
            x = a[k][field]
            if isinstance(v, (float, int)):
                assert float(x) == v, (k, field)
            elif isinstance(v, list):
                assert json.loads(x) == v
            elif v is None:
                assert not x
            else:
                assert x == v
    assert len(a) == len(seen) == 1250
    print("PASS: 1250 rows, every logged value matched")
