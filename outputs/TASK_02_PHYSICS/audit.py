"""Extract compiled parameters and compare the collision envelope with visual surfaces."""

from world import *
import pandas as pd, trimesh
from scipy.spatial import ConvexHull
from experiment import config, groups, S


def aslist(v):
    return np.asarray(v).tolist()


def mesh(m, i):
    x = m.geom_dataid[i]
    va = m.mesh_vertadr[x]
    fa = m.mesh_faceadr[x]
    v = m.mesh_vert[va : va + m.mesh_vertnum[x]] @ mat(m.geom_quat[i]).T + m.geom_pos[i]
    return trimesh.Trimesh(v, m.mesh_face[fa : fa + m.mesh_facenum[x]], process=False)


def signed(m, i, p):
    g = m.geom(i)
    v = (p - g.pos) @ mat(g.quat)
    if g.type[0] == mj.mjtGeom.mjGEOM_BOX:
        h = abs(v) - g.size
        return np.linalg.norm(np.maximum(h, 0), axis=1) + np.minimum(h.max(1), 0)
    if g.type[0] == mj.mjtGeom.mjGEOM_CYLINDER:
        h = np.c_[
            np.linalg.norm(v[:, :2], axis=1) - g.size[0], abs(v[:, 2]) - g.size[1]
        ]
        return np.linalg.norm(np.maximum(h, 0), axis=1) + np.minimum(h.max(1), 0)
    eq = ConvexHull(mesh(m, i).vertices).equations
    return np.concatenate(
        [(a @ eq[:, :3].T + eq[:, 3]).max(1) for a in np.array_split(p, 32)]
    )


def deviation(m, body, vis, coll):
    t = trimesh.util.concatenate([mesh(m, i) for i in vis])
    p = trimesh.sample.sample_surface(t, 4096, seed=508)[0]
    dist = np.min([signed(m, i, p) for i in coll], axis=0) * 1000
    return dict(
        link=body,
        visual_ids=vis,
        collision_ids=coll,
        median_signed_mm=np.median(dist),
        p95_abs_mm=np.percentile(abs(dist), 95),
        p99_abs_mm=np.percentile(abs(dist), 99),
        max_inside_mm=max(-dist.min(), 0),
        max_outside_mm=max(dist.max(), 0),
        inside_3mm=(dist < -3).mean(),
    )


def collect():
    geoms = []
    geomerr = []
    eff = []
    muscles = []
    for k in meta:
        m = model(k)
        if k == "005":
            Path("evidence/options.txt").write_text(
                str(m.opt) + "\nMuJoCo " + mj.__version__
            )
            for j in range(18):
                jj = m.joint(j)
                ac = np.where(m.actuator_trnid[:, 0] == j)[0]
                rec = {
                    "name": jj.name,
                    "angle_range": aslist(jj.range),
                    "torque_Nm": aslist(m.jnt_actfrcrange[j]),
                    "damping": m.dof_damping[j],
                    "armature": m.dof_armature[j],
                    "frictionloss": m.dof_frictionloss[j],
                    "stiffness": m.jnt_stiffness[j],
                }
                if len(ac):
                    i = int(ac[0])
                    rec.update(
                        actuator=i,
                        kp=m.actuator_gainprm[i, 0],
                        kv=-m.actuator_biasprm[i, 2],
                        ctrl_limited=m.actuator_ctrllimited[i],
                        ctrlrange=aslist(m.actuator_ctrlrange[i]),
                    )
                muscles.append(rec)
            equality = [
                dict(
                    joint1=m.joint(i).name,
                    joint2=m.joint(j).name,
                    coefs=aslist(m.eq_data[h, :5]),
                    solref=aslist(m.eq_solref[h]),
                    solimp=aslist(m.eq_solimp[h]),
                )
                for h, (i, j) in enumerate(zip(m.eq_obj1id, m.eq_obj2id))
            ]
            Path("evidence/couplings.json").write_text(json.dumps(equality, indent=2))
        for i in range(m.ngeom):
            g = m.geom(i)
            body = m.body(m.geom_bodyid[i]).name
            if k != "005" and body != "target":
                continue
            if not (body == "target" or i >= 102):
                continue
            if g.name.startswith("revo_right_") or (
                body.startswith("right_wrist") and g.group[0] == 0
            ):
                vis = [
                    z
                    for z in range(m.ngeom)
                    if m.geom_bodyid[z] == m.geom_bodyid[i]
                    and m.geom_group[z] in [1, 2]
                ]
                geomerr.append(deviation(m, body, vis, [i]))
            geoms.append(
                dict(
                    scope=k if body == "target" else "common",
                    id=i,
                    body=body,
                    name=g.name,
                    geom_type=mj.mjtGeom(g.type[0]).name,
                    **{
                        n: aslist(getattr(m, "geom_" + n)[i])
                        for n in [
                            "size",
                            "contype",
                            "conaffinity",
                            "group",
                            "solref",
                            "solimp",
                            "priority",
                            "solmix",
                            "condim",
                            "margin",
                            "gap",
                            "friction",
                        ]
                    },
                )
            )
        geomerr.append(
            deviation(
                m,
                k,
                [m.geom("surface").id],
                [m.geom("proxy" + str(j)).id for j in range(max(1, meta[k]["parts"]))],
            )
        )
        for group in groups:
            m2, idx = config(k, group)
            d = mj.MjData(m2)
            uid = {
                "005": "005_0_0_0",
                "013": "013_0_0_0",
                "017": "017_0_0_0",
                "006": "006_0_0_0",
                "009": "009_0_0_0",
            }[k]
            with np.load(S / ("DATASET/traces/" + uid + ".npz")) as f:
                q = f["q"]
            found = set()
            for step in [0, 2800, 2450, 3200, 3500, 1800, 2000]:
                d.qpos[:] = q[step]
                mj.mj_fwdPosition(m2, d)
                for c in d.contact:
                    x, y = c.geom
                    if idx[x] == 7:
                        x, y = y, x
                    if idx[y] != 7 or idx[x] < 0:
                        continue
                    contact = "table" if idx[x] == 0 else "hand"
                    if contact in found:
                        continue
                    found.add(contact)
                    eff.append(
                        dict(
                            object_id=k,
                            group=group,
                            kind=contact,
                            other=m2.geom(x).name,
                            dim=c.dim,
                            solref=aslist(c.solref),
                            solimp=aslist(c.solimp),
                            friction=aslist(c.friction),
                            includemargin=c.includemargin,
                        )
                    )
            assert len(found) == 2
    for name, data in [
        ("geoms", geoms),
        ("geometry_difference", geomerr),
        ("effective_contacts", eff),
        ("joints", muscles),
    ]:
        pd.DataFrame(data).to_csv("TABLES/" + name + ".csv", index=False)
    print(
        pd.DataFrame(geomerr)[["link", "p95_abs_mm", "max_inside_mm", "max_outside_mm"]]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    collect()
