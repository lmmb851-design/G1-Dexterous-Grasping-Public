"""Only observations and candidate parameters are read. No stepping or outcome access."""

from common import *

os.chdir(U)
from plan_day1 import plan, model
from time import perf_counter
import multiprocessing as mp

c = read(D / "candidates.csv")


def one(row):
    k = row["object_id"]
    with np.load(D / row["observation"]) as z:
        est = np.r_[z["center"], 1.0, 0, 0, 0]
    c = {
        n: json.loads(row[n])
        for n in [
            "palm_relative_pose",
            "hand_pregrasp_6d",
            "hand_close_6d",
            "approach_direction",
        ]
    }
    c["pregrasp_distance"] = row["pregrasp_distance"]
    t = perf_counter()
    cmd, why = plan(model(k), est, c)
    return dict(
        candidate=row["candidate"],
        pool=int(cmd is not None),
        reason=why,
        plan_ms=(perf_counter() - t) * 1000,
    )


if __name__ == "__main__":
    for k in c.object_id.unique():
        model(k)
    with mp.Pool(8) as p:
        rows = p.map(one, c.to_dict("records"))
    output(rows, root / "TABLES/nominal_plan.csv")
    print(len(rows), sum(v["pool"] for v in rows))
