"""Local MuJoCo placement experiment with ideal object-pose feedback.

The controller writes only arm and hand actuator targets in the live simulation.
The predicted rigid hand-object transforms are used in a separate IK probe.
"""
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation, Slerp


@dataclass(frozen=True)
class PlacementConfig:
    upright_tolerance_deg: float = 5.0
    correction_limit_deg: float = 15.0
    max_joint_step_rad: float = 0.18
    wrist_clearance_m: float = 0.002
    minimum_air_clearance_mm: float = 25.0
    target_air_clearance_mm: float = 40.0
    touchdown_clearances_mm: tuple = (-1.5, -0.5, 0.0)
    descent_lean_angles_deg: tuple = (0.0, 1.0, 2.0, 3.0)
    contact_weight_fraction: float = 0.5
    support_window_s: float = 0.05
    support_fraction: float = 0.9


def object_tilt_deg(rotations):
    """Angle between the object's local +Z and world +Z, in degrees."""
    return np.degrees(np.arccos(np.clip(rotations[..., 2, 2], -1.0, 1.0)))


def upright_rotation(rotation, limit_deg):
    """Apply the shortest world-frame rotation towards an upright object."""
    up = np.array([0.0, 0.0, 1.0])
    axis_z = rotation[:, 2]
    axis = np.cross(axis_z, up)
    sine = np.linalg.norm(axis)
    cosine = np.clip(axis_z @ up, -1.0, 1.0)
    if sine < 1e-10:
        if cosine >= 0.0:
            return rotation.copy()
        axis = rotation[:, 0]
    else:
        axis /= sine
    angle = min(np.arctan2(sine, cosine), np.deg2rad(limit_deg))
    return Rotation.from_rotvec(axis * angle).as_matrix() @ rotation


def support_ready(contacts, tilt, weight_n, cfg):
    table = contacts[:, 0]
    hand = contacts[:, 1:7].sum(axis=1)
    return bool(
        len(table)
        and np.mean(table > 0.01) >= cfg.support_fraction
        and np.median(table) >= cfg.contact_weight_fraction * weight_n
        and hand[-1] > 0.1
        and np.max(tilt) <= cfg.upright_tolerance_deg
    )


class PlacementPlanner:
    def __init__(self, runtime, model, object_id, config):
        self.b = runtime
        self.mj = runtime.mj
        self.m = model
        self.k = object_id
        self.cfg = config
        self.palm = model.body('right_base_link').id
        self.obj = model.body('target').id
        self.table = model.geom('scene_task2_table_top').id
        self.oq = int(model.joint('object_free').qposadr[0])
        actuator_joints = model.actuator_trnid[6:13, 0]
        self.arm = model.jnt_qposadr[actuator_joints]
        self.dofs = model.jnt_dofadr[actuator_joints]
        self.limits = model.jnt_range[actuator_joints]
        self.classes = runtime.classes(model)[:model.ngeom]
        self.wrist = [i for i in range(model.ngeom)
                      if model.body(int(model.geom_bodyid[i])).name.startswith('right_wrist_')
                      and (model.geom_contype[i] or model.geom_conaffinity[i])]
        assert self.wrist
        self.mesh_vertices = {}
        for geom in self.wrist:
            if model.geom_type[geom] == runtime.mj.mjtGeom.mjGEOM_MESH:
                mesh = int(model.geom_dataid[geom])
                start = int(model.mesh_vertadr[mesh])
                count = int(model.mesh_vertnum[mesh])
                self.mesh_vertices[geom] = model.mesh_vert[start:start + count]
        self.probe = runtime.mj.MjData(model)

    def observation(self, live):
        # Refresh kinematics in the isolated probe, not in the dynamics state.
        self.probe.qpos[:] = live.qpos
        self.mj.mj_kinematics(self.m, self.probe)
        object_position = self.probe.qpos[self.oq:self.oq + 3].copy()
        object_rotation = self.b.ex.mat(self.probe.qpos[self.oq + 3:self.oq + 7])
        palm_position = self.probe.xpos[self.palm].copy()
        palm_rotation = self.probe.xmat[self.palm].reshape(3, 3).copy()
        return object_position, object_rotation, palm_position, palm_rotation

    def clearance_mm(self, position, rotation):
        q = np.r_[position, self.b.ex.quat(rotation)]
        return float(self.b.ex.clearance(self.k, q[None, :])[0])

    def landing_orientations(self, live):
        op, orn, pp, _ = self.observation(live)
        upright = upright_rotation(orn, self.cfg.correction_limit_deg)
        delta = pp - op
        # A small rotation about this horizontal axis raises the palm relative
        # to the object centre, within the declared upright tolerance.
        axis = np.array([delta[1], -delta[0], 0.0])
        norm = np.linalg.norm(axis)
        if norm < 1e-8:
            return [(0.0, upright)]
        axis /= norm
        return [(angle, Rotation.from_rotvec(np.deg2rad(angle) * axis).as_matrix() @ upright)
                for angle in self.cfg.descent_lean_angles_deg]

    def target_height(self, position, rotation, clearance_mm):
        gap_mm = self.clearance_mm(position, rotation)
        return position[2] + (clearance_mm - gap_mm) / 1000.0

    def _solve(self, position, rotation):
        d, m, mj = self.probe, self.m, self.mj
        jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        lo, hi = self.limits.T
        for _ in range(90):
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            dp = position - d.xpos[self.palm]
            dr = Rotation.from_matrix(rotation @ d.xmat[self.palm].reshape(3, 3).T).as_rotvec()
            if np.linalg.norm(dp) <= 0.00015 and np.linalg.norm(dr) <= 0.001:
                return d.qpos[self.arm].copy()
            mj.mj_jacBody(m, d, jacp, jacr, self.palm)
            j = np.vstack((jacp[:, self.dofs], jacr[:, self.dofs]))
            dq = j.T @ np.linalg.solve(j @ j.T + 0.00015 * np.eye(6), np.r_[dp, dr])
            dq /= max(1.0, np.max(np.abs(dq)) / 0.18)
            d.qpos[self.arm] = np.clip(d.qpos[self.arm] + dq, lo + 0.001, hi - 0.001)
        return None

    def _wrist_gaps(self):
        # Same extended table-plane clearance as TASK_19/32's geomgap,
        # evaluated on the articulated waist and current hand configuration.
        m, d, gtypes = self.m, self.probe, self.mj.mjtGeom
        top = d.geom_xpos[self.table, 2] + m.geom_size[self.table, 2]
        gaps = []
        for geom in self.wrist:
            z = d.geom_xmat[geom].reshape(3, 3)[2]
            size = m.geom_size[geom]
            shape = m.geom_type[geom]
            if geom in self.mesh_vertices:
                offset = np.min(self.mesh_vertices[geom] @ z)
            elif shape == gtypes.mjGEOM_BOX:
                offset = -(np.abs(z) @ size)
            elif shape == gtypes.mjGEOM_SPHERE:
                offset = -size[0]
            elif shape == gtypes.mjGEOM_CAPSULE:
                offset = -size[0] - size[1] * abs(z[2])
            elif shape == gtypes.mjGEOM_CYLINDER:
                offset = -size[0] * np.linalg.norm(z[:2]) - size[1] * abs(z[2])
            elif shape == gtypes.mjGEOM_ELLIPSOID:
                offset = -np.linalg.norm(size * z)
            else:
                raise ValueError(f'unsupported wrist geometry: {shape}')
            gaps.append(d.geom_xpos[geom, 2] + offset - top)
        return np.asarray(gaps)

    def _check(self, object_position, object_rotation, attached, allow_table, wrist_floor):
        d, m, mj = self.probe, self.m, self.mj
        d.qpos[self.oq:self.oq + 7] = np.r_[object_position, self.b.ex.quat(object_rotation)]
        mj.mj_fwdPosition(m, d)
        for con in d.contact:
            if con.dist >= -0.0005:
                continue
            x, y = (int(self.classes[i]) for i in con.geom)
            if y == 7:
                x, y = y, x
            if x == 7 and y == 0 and allow_table:
                continue
            if x == 7 and 1 <= y <= 6 and attached and con.dist >= -0.003:
                continue
            return 'probe_collision:' + '+'.join(m.geom(int(i)).name for i in con.geom)
        if np.any(self._wrist_gaps() < wrist_floor - 0.00005):
            return 'probe_wrist_clearance'
        return ''

    def _trajectory(self, live, count, palm_at, object_at, attached, allow_table, retreat=False):
        if count < 2:
            return None, 'segment_too_short'
        self.probe.qpos[:] = live.qpos
        self.mj.mj_fwdPosition(self.m, self.probe)
        clearance = self.cfg.wrist_clearance_m
        initial_gaps = np.clip(self._wrist_gaps(), 0.0, clearance) if retreat else np.full(len(self.wrist), clearance)

        def floor(fraction):
            # A retreat from a close but non-penetrating actual pose must regain
            # the original 2 mm planning margin without getting closer to the table.
            return initial_gaps + min(fraction / 0.2, 1.0) * (clearance - initial_gaps)

        joints = [live.qpos[self.arm].copy()]
        times = np.linspace(0.0, (count - 1) * self.b.DT, max(10, int(np.ceil(count * self.b.DT / 0.04)) + 1))
        for time in times[1:]:
            fraction = float(self.b.sm(time / times[-1]))
            p, r = palm_at(fraction)
            q = self._solve(p, r)
            if q is None:
                return None, 'feedback_ik'
            if np.max(np.abs(q - joints[-1])) > self.cfg.max_joint_step_rad:
                return None, 'feedback_branch_jump'
            op, orientation = object_at(fraction)
            why = self._check(op, orientation, attached, allow_table, floor(fraction))
            if why:
                return None, why
            joints.append(q)
        spline = CubicSpline(times, np.asarray(joints), bc_type='clamped')
        t = np.arange(count) * self.b.DT
        q, dq = spline(t), spline(t, 1)
        if (q < self.limits[:, 0]).any() or (q > self.limits[:, 1]).any():
            return None, 'feedback_joint_limit'
        # Check the joint interpolation as well as its Cartesian IK knots.
        for idx in np.unique(np.r_[np.arange(0, count, 8), count - 1]):
            if idx == 0:
                continue
            fraction = float(self.b.sm(t[idx] / times[-1]))
            self.probe.qpos[self.arm] = q[idx]
            op, orientation = object_at(fraction)
            why = self._check(op, orientation, attached, allow_table, floor(fraction))
            if why:
                return None, 'interpolation:' + why
        # Match the original arm_plan conversion to position-servo targets.
        kp = self.m.actuator_gainprm[6:13, 0]
        kv = self.m.actuator_biasprm[6:13, 2]
        return np.ascontiguousarray(q - dq * kv / kp), ''

    def attached_segment(self, live, count, target_position, target_rotation, *, allow_table=False):
        """Keep the measured hand-object transform while rotating/translating the target."""
        op, orn, pp, pr = self.observation(live)
        offset = pr.T @ (op - pp)
        relative_rotation = pr.T @ orn
        interp = Slerp([0, 1], Rotation.from_matrix([orn, target_rotation]))

        def object_at(f):
            return op + f * (target_position - op), interp(f).as_matrix()

        def palm_at(f):
            position, rotation = object_at(f)
            palm_rotation = rotation @ relative_rotation.T
            return position - palm_rotation @ offset, palm_rotation

        return self._trajectory(live, count, palm_at, object_at, True, allow_table)

    def retreat_segment(self, live, count, displacement, *, lift_first=False):
        op, orn, pp, pr = self.observation(live)
        if not lift_first:
            def palm_at(f):
                return pp + f * displacement, pr
        else:
            rise = np.array([0.0, 0.0, 0.025])
            outward = displacement.copy()
            outward[2] = max(0.0, outward[2])

            def palm_at(f):
                return (pp + self.b.sm(f / .35) * rise
                        + self.b.sm((f - .35) / .65) * outward, pr)

        return self._trajectory(live, count, palm_at,
                                lambda f: (op, orn), False, True, retreat=True)
