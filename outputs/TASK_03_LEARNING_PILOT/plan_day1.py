from world import *
from scipy.interpolate import CubicSpline
from route import via

hand = json.load(open("hand.json"))
base = hand["T_object_palm_nominal_before_gravity_settle"]
goal = np.array([0.36, -0.16])


def candidate(
    k, est, a=88, z=71, x=0, y=0, roll=0, pitch=0, aux=0, spread=0, dist=75, scale=1
):
    A = rot(a) @ rot(roll, "x") @ rot(pitch, "y")
    r = A @ mat(base["WXYZ"])
    p = A @ (np.array(base["xyz_m"]) + [x * 0.001, y * 0.001, 0]) + [
        0,
        0,
        z * 0.001 + table_z - est[2],
    ]
    pre = np.array([0, 0.11775, 0, 0, 0, 0]) + [
        0,
        aux / 2,
        spread,
        spread,
        spread,
        spread,
    ]
    close = np.array(hand["close"]["target_rad"]) * scale
    close[1] += aux
    obj = mat(est[3:]).T
    return dict(
        palm_relative_pose=np.r_[obj @ p, quat(obj @ r)].tolist(),
        approach_direction=(obj @ A[:, 0]).tolist(),
        pregrasp_distance=dist / 1000,
        hand_pregrasp_6d=pre.tolist(),
        hand_close_6d=close.tolist(),
        angle=a,
    )


def ik(m, points, r):
    d = mj.MjData(m)
    idx = m.body("right_base_link").id
    q = d.qpos[:7]
    q[:] = [-0.5, -0.4, 0, 0, 0, 0.1, 0]
    J = np.zeros((6, m.nv))
    qs = []
    lo, hi = m.jnt_range[:7].T
    for j, p in enumerate(points):
        for target in [p] if j == 0 else np.linspace(points[j - 1], p, 13)[1:]:
            for _ in range(75):
                mj.mj_kinematics(m, d)
                mj.mj_comPos(m, d)
                err = np.r_[
                    target - d.xpos[idx],
                    R.from_matrix(r @ d.xmat[idx].reshape(3, 3).T).as_rotvec(),
                ]
                if np.linalg.norm(err) < 0.00008:
                    break
                mj.mj_jacBody(m, d, J[:3], J[3:], idx)
                jac = J[:, :7]
                dq = jac.T @ np.linalg.solve(jac @ jac.T + 0.00015 * np.eye(6), err)
                q[:] = np.clip(
                    q + dq / max(1, np.max(abs(dq)) / 0.28), lo + 0.001, hi - 0.001
                )
            else:
                return None, "ik_" + str(j)
            if qs and max(abs(q - qs[-1])) > 0.18:
                return None, "branch_jump"
            qs.append(q.copy())
    return np.array(qs), ""


def sm(s):
    t = np.clip(s, 0, 1)
    return t * t * (3 - 2 * t)


dt = 0.0025
time = np.arange(0, 13, dt)
timing = dict(
    pre=1.3,
    approach=1.5,
    close=2.6,
    hold=5.8,
    lift=6.3,
    air=7.1,
    carry=8.2,
    lower=9.3,
    release=10.0,
    withdraw=11.25,
    rest=12.0,
)


def commands(q, c):
    t = time
    Q = CubicSpline(np.arange(61), q)(
        12
        * sum(
            sm((t - u) / (v - u))
            for u, v in [(1.5, 2.4), (6.3, 7.1), (8.2, 9.2), (9.3, 10), (11.25, 12)]
        )
    )
    start = via(q[0])[-2]
    Q[t < 1.3] = start + sm(t[t < 1.3, None] / 1.3) * (q[0] - start)
    pre = np.array(c["hand_pregrasp_6d"])
    close = np.array(c["hand_close_6d"])
    rate = np.array(hand["close"]["slew_rate_rad_s"]) * 2.2
    H = sm((t[:, None] - 1.3) / 0.9) * pre + np.minimum(
        np.maximum(t[:, None] - 2.6, 0) * rate, close - pre
    )
    H -= np.minimum(
        np.maximum(t[:, None] - 10, 0) * np.array(hand["preshape"]["slew_rate_rad_s"]),
        close,
    )
    assert H.min() > -1e-6 and np.all(H.max(0) <= np.array([1.03, 1.57] + [1.41] * 4))
    return Q, np.gradient(Q, dt, axis=0), H


def plan(m, est, c):
    o = mat(est[3:])
    rel = c["palm_relative_pose"]
    p = est[:3] + o @ rel[:3]
    r = o @ mat(rel[3:])
    v = o @ c["approach_direction"] * c["pregrasp_distance"]
    up = np.array([0, 0, 0.075])
    g = p + np.r_[goal - est[:2] + np.array([0.020, -0.008]), -0.002]
    q, why = ik(m, [p - v, p, p + up, g + up, g, g - v], r)
    if q is None:
        return None, why
    Q, V, H = commands(q, c)
    if (Q < m.jnt_range[:7, 0]).any() or (Q > m.jnt_range[:7, 1]).any():
        return None, "joint_limit"
    d = reset(m, est)
    obj = m.body("target").id
    for n in range(0, len(Q), 12):
        if 2.4 < time[n] < 6.3 or 7.1 < time[n] < 8.2 or 10 < time[n] < 11.25:
            continue
        d.qpos[:7] = Q[n]
        mj.mj_fwdPosition(m, d)
        for con in d.contact:
            if con.dist > 0:
                continue
            ids = m.geom_bodyid[con.geom]
            if obj in ids and (
                time[n] >= 1.5 or m.geom("scene_task2_table_top").id in con.geom
            ):
                continue
            return None, "collision:" + "+".join(m.body(i).name for i in ids)
    return (Q, V, H), ""


if __name__ == "__main__":
    for k in meta:
        m = model(k)
        est = settle(k, 0.001)[-1, 1:8]
        for a in [68, 78, 88, 98, 108]:
            for pitch in [0, 80]:
                cmd, why = plan(
                    m,
                    est,
                    candidate(k, est, a, pitch=pitch, z=71 if pitch == 0 else 38),
                )
                print(k, a, pitch, why if why else cmd[0][600].round(2))
        if k == "005":
            break
