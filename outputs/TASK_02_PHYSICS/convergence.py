"""Diagnostic of separate Newton and projected NoSlip stopping, 1 fixed pair per shape."""

from experiment import *
import pandas as pd


def checkone(uid, g):
    r = rows[uid]
    k = r["object_id"]
    m, _ = config(k, g)
    c = {
        n: json.loads(r[n])
        for n in [
            "palm_relative_pose",
            "approach_direction",
            "pregrasp_distance",
            "hand_pregrasp_6d",
            "hand_close_6d",
        ]
    }
    (Q, V, H), _ = plan(model(k), np.array(json.loads(r["estimated_object_pose"])), c)
    d, _ = init(m, np.array(json.loads(r["ground_truth_object_pose"])), Q[0])
    B = Q - V * m.actuator_biasprm[6:, 2] / m.actuator_gainprm[6:, 0]
    stats = []
    for t in range(5200):
        d.ctrl[:6] = H[t]
        d.ctrl[6:] = B[t] + d.qfrc_bias[:7] / m.actuator_gainprm[6:, 0]
        mj.mj_step(m, d)
        for a in range(max(1, d.nisland)):
            n = d.solver_niter[a]
            if n == 0:
                continue
            assert n <= mj.mjNSOLVER
            start = a * mj.mjNSOLVER
            count = 0
            for j in range(n - 1, -1, -1):
                stat = d.solver[start + j]
                if (
                    stat.gradient != 0
                    or stat.neval
                    or stat.lineslope != 0
                    or stat.nupdate
                ):
                    break
                count += 1
            newton = n - count
            term = d.solver[start + max(0, newton - 1)]
            last = d.solver[start + n - 1]
            stats.append(
                [t, a, newton, count, term.gradient, term.improvement, last.improvement]
            )
    v = np.array(stats)
    assert v[:, 3].max() <= m.opt.noslip_iterations
    np.savez_compressed(f"evidence/solver_{k}_{g}.npz", stats=v)
    return dict(
        trial_id=uid,
        group=g,
        island_steps=len(v),
        max_Newton=int(v[:, 2].max()),
        Newton_cap=int(sum(v[:, 2] >= m.opt.iterations)),
        Newton_no_tol=int(
            sum(
                (v[:, 2] > 0)
                & (v[:, 4] >= m.opt.tolerance)
                & (v[:, 5] >= m.opt.tolerance)
            )
        ),
        NoSlip_cap=int(sum(v[:, 3] >= m.opt.noslip_iterations)),
        NoSlip_cap_above_tol=int(
            sum(
                (v[:, 3] >= m.opt.noslip_iterations)
                & (v[:, 6] >= m.opt.noslip_tolerance)
            )
        ),
        NoSlip_last_p95=np.percentile(v[v[:, 3] > 0, 6], 95),
        NoSlip_last_max=max(v[:, 6]),
    )


if __name__ == "__main__":
    print(mj.mjNSOLVER)
    for k in meta:
        model(k)
    with mp.Pool(2) as p:
        out = p.starmap(
            checkone,
            [
                (next(u for u in cases if u.startswith(k)), g)
                for k in meta
                for g in ["P0", "P2"]
            ],
        )
        print(pd.DataFrame(out).to_string(index=False))
        pd.DataFrame(out).to_csv("TABLES/solver_checks.csv", index=False)
