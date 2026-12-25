from execute import *
import multiprocessing as mp, pandas as pd, sys

positions = [
    (0.315, -0.27),
    (0.30, -0.28),
    (0.325, -0.26),
    (0.31, -0.29),
    (0.33, -0.275),
]


def start_pose(k, j):
    p = settle(k, 0.001)[-1, 1:8].copy()
    p[:2] = positions[j]
    return p


def nominal(k):
    return {
        "005": dict(a=80, z=83, roll=7, y=-17, x=-2, scale=0.84),
        "013": dict(a=80, z=43, pitch=85, y=-17, x=-2, scale=0.84),
        "017": dict(a=80, z=43, pitch=85, y=-17, x=-2, scale=0.84),
        "009": dict(a=80, z=74, roll=10),
        "006": dict(a=80, z=124, y=-17, x=-2, scale=0.84),
    }[k]


def run(args):
    k, j, i = args
    kw = nominal(k)
    kw["a"] += (-1 if i == 0 else 1) + [0, 1, -1, -2, 2][j]
    return trial(k, j, i, kw, 0, 0, "oracle")


def trial(k, j, i, kw, mm, seed, folder):
    p = start_pose(k, j)
    theta = np.random.default_rng(seed).uniform(-np.pi, np.pi)
    err = mm * 0.001 * np.array([np.cos(theta), np.sin(theta), 0])
    est = p.copy()
    est[:3] += err
    m = model(k)
    tic = perf_counter()
    c = candidate(k, est, **kw)
    cmd, why = plan(m, est, c)
    name = f"{k}_{j}_{i}_{mm}"
    row = dict(
        trial_id=name,
        object_id=k,
        scene_id=j,
        candidate_id=i,
        random_seed=seed,
        object_point_cloud=f"DATASET/{k}.npz",
        estimated_object_pose=est.tolist(),
        ground_truth_object_pose=p.tolist(),
        position_perturbation=err.tolist(),
        mm=mm,
        **c,
        closing_schedule="timing.json",
        ik_success=int(not why.startswith(("ik", "joint", "branch"))),
        collision_free=int(not why)
        if not why.startswith(("ik", "joint", "branch"))
        else None,
        planning_time=perf_counter() - tic,
        execution_time=0.0,
        failure_reason=why,
        executed=int(not why),
    )
    if not why:
        tic = perf_counter()
        s = simulate(m, p, cmd, row)
        row["execution_time"] = perf_counter() - tic
        row.update(score(k, s))
        row["trace"] = f"{folder}/{name}.npz"
        np.savez(row["trace"], **s)
    return row


def warm():
    for k in meta:
        model(k)
        settle(k, 0.001)


if __name__ == "__main__":
    warm()
    folder = Path("oracle")
    folder.mkdir()
    with mp.Pool(10) as pool:
        df = pd.DataFrame(
            pool.map(run, [(k, j, i) for k in meta for j in range(5) for i in range(2)])
        )
    df.to_csv("ORACLE.csv", index=False)
    print(
        df[
            [
                "trial_id",
                "failure_reason",
                "air_min_mm",
                "hold_slip_mm",
                "travel_mm",
                "error_mm",
                "end_move_mm",
                "end_support_N",
            ]
        ]
        .round(2)
        .to_string(index=False)
    )
