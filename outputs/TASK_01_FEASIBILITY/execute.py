from plan_day1 import *
from time import perf_counter
import hashlib


def simulate(m, start, cmd, log):
    Q, V, H = cmd
    d = reset(m, start)
    d.qpos[:7] = Q[0]
    d.ctrl[6:] = Q[0]
    mj.mj_forward(m, d)
    state = np.empty(mj.mj_stateSize(m, mj.mjtState.mjSTATE_INTEGRATION))
    mj.mj_getState(m, d, state, mj.mjtState.mjSTATE_INTEGRATION)
    log["initial_hash"] = hashlib.sha256(state.tobytes()).hexdigest()
    palm = m.body("right_base_link").id
    obj = m.body("target").id
    table = m.geom("scene_task2_table_top").id
    types = {"base": 1, "thumb": 2, "index": 3, "middle": 4, "ring": 5, "pinky": 6}
    mapping = [
        types[g.split("_")[2]] if g.startswith("revo_right_") else -1
        for g in (m.geom(i).name for i in range(m.ngeom))
    ]
    kp = m.actuator_gainprm[6:, 0]
    B = Q - V * m.actuator_biasprm[6:, 2] / kp
    q = np.empty((len(Q), 25))
    handpose = np.empty((len(Q), 12))
    speed = np.empty((len(Q), 6))
    forces = np.zeros((len(Q), 8))
    force = np.zeros(6)
    for i in range(len(Q)):
        d.ctrl[:6] = H[i]
        d.ctrl[6:] = B[i] + d.qfrc_bias[:7] / kp
        q[i] = d.qpos
        speed[i] = d.qvel[18:]
        mj.mj_step(m, d)
        handpose[i, :3] = d.xpos[palm]
        handpose[i, 3:] = d.xmat[palm]
        for j, con in enumerate(d.contact):
            if con.efc_address < 0:
                continue
            g, h = con.geom
            if m.geom_bodyid[g] == obj:
                g, h = h, g
            tag = (0 if g == table else mapping[g]) if m.geom_bodyid[h] == obj else -1
            mj.mj_contactForce(m, d, j, force)
            if tag < 0 and force[0] > 0.01:
                log.setdefault(
                    "pair",
                    m.body(m.geom_bodyid[g]).name + "+" + m.body(m.geom_bodyid[h]).name,
                )
                log.setdefault("hit_s", time[i])
            forces[i, tag] += force[0]
    assert (
        not d.warning.number.any() and abs(d.time - 13) < 1e-6 and np.isfinite(q).all()
    )
    return dict(q=q, speed=speed, forces=forces, palm=handpose)


@lru_cache(None)
def vertices(k):
    m = model(k)
    out = []
    for j in range(meta[k]["parts"]):
        g = m.geom(f"proxy{j}")
        i = g.dataid[0]
        a = m.mesh_vertadr[i]
        out.append(m.mesh_vert[a : a + m.mesh_vertnum[i]] @ mat(g.quat).T + g.pos)
    return np.vstack(out)


def clearance(k, q):
    z = R.from_quat(q[:, [4, 5, 6, 3]]).as_matrix()[:, 2, :]
    dims = np.array(meta[k]["dims"]) / 2
    if k == "005":
        below = dims[2] * abs(z[:, 2]) + dims[0] * np.linalg.norm(z[:, :2], axis=1)
    elif k == "009":
        below = abs(z) @ dims
    else:
        below = np.concatenate(
            [(-x @ vertices(k).T).max(1) for x in np.array_split(z, 12)]
        )
    return (q[:, 2] - table_z - below) * 1000


def score(k, s):
    q = s["q"][:, 18:]
    f = s["forces"]
    hp = s["palm"]
    v = s["speed"]
    hold = slice(2400, 2520)
    air = slice(2840, 3280)
    move = slice(3280, 3720)
    both = slice(2840, 3720)
    end = slice(4800, None)
    gap = clearance(k, q[both])
    tab = f[:, 0]
    hand = f[:, 1:7].sum(1)
    hit = f[:, 7] > 0.01
    rel = np.einsum(
        "nji,nj->ni", hp[both, 3:].reshape(-1, 3, 3), q[both, :3] - hp[both, :3]
    )
    slip = np.linalg.norm(rel - rel[0], axis=1)
    travel = np.linalg.norm(q[3719, :2] - q[3280, :2]) * 1000
    error = np.linalg.norm(q[end, :2] - goal, axis=1).max() * 1000
    wander = np.linalg.norm(q[end, :3] - q[-1, :3], axis=1).max() * 1000
    angle = np.degrees(2 * np.arccos(np.clip(abs(q[end, 3:] @ q[-1, 3:]), 0, 1))).max()
    vmax = np.linalg.norm(v[end, :3], axis=1).max() * 1000
    wmax = np.linalg.norm(v[end, 3:], axis=1).max()
    stable = (
        wander <= 2 and angle <= 3 and tab[end].min() > 0.01 and hand[end].max() < 0.01
    )
    clamp = np.minimum(f[hold, 2], f[hold, 3:7].sum(1)).min()
    grasp = clamp > 0.1 and not hit[:2520].any()
    lift = (
        grasp
        and gap[:440].min() >= 30
        and hand[air].min() > 0.1
        and tab[air].max() < 0.01
        and slip[:440].max() <= 0.005
        and not hit[:3280].any()
    )
    transport = (
        lift
        and gap.min() >= 30
        and travel >= 80
        and hand[move].min() > 0.1
        and tab[move].max() < 0.01
        and not hit[:3720].any()
    )
    place = transport and stable and error <= 30 and not hit.any()
    why = "ok"
    if not place:
        if hit[
            : (
                2520
                if not grasp
                else 3280
                if not lift
                else 3720
                if not transport
                else len(time)
            )
        ].any():
            why = "unexpected_collision"
        elif not grasp:
            why = "no_opposition"
        elif not lift:
            why = "lift_or_hold"
        elif not transport:
            why = "short_travel" if travel < 80 else "lost_in_transit"
        elif not stable:
            why = "unstable_or_contact"
        else:
            why = "goal_error"
    qs = s["q"][:, 7:18]
    lo, hi = model(k).jnt_range[7:18].T
    return dict(
        grasp_success=int(grasp),
        lift_success=int(lift),
        transport_success=int(transport),
        place_success=int(place),
        failure_reason=why,
        min_opposition_N=clamp,
        air_min_mm=gap[:440].min(),
        carry_min_mm=gap[440:].min(),
        hold_slip_mm=slip[:440].max() * 1000,
        slip_distance=slip.max(),
        travel_mm=travel,
        error_mm=error,
        end_move_mm=wander,
        end_rotation_deg=angle,
        end_speed_mm_s=vmax,
        end_omega=wmax,
        end_hand_N=hand[end].max(),
        end_support_N=tab[end].min(),
        peak_unexpected_N=f[:, 7].max(),
        limit_over_rad=max(0, (lo - qs).max(), (qs - hi).max()),
        peak_thumb_N=f[:, 2].max(),
        final_pose=q[-1].tolist(),
    )
