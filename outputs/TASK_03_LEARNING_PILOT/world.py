import numpy as np, mujoco as mj, json, xml.etree.ElementTree as ET
from pathlib import Path
from functools import lru_cache
from scipy.spatial.transform import Rotation as R
from route import HOME

meta = json.load(open("assets/metadata.json"))


def vec(x):
    return " ".join(map(str, x))


def rot(a, axis="z"):
    return R.from_euler(axis, a, degrees=True).as_matrix()


def quat(r):
    return np.roll(R.from_matrix(r).as_quat(), 1)


def mat(q):
    return R.from_quat(np.roll(q, -1)).as_matrix()


table_z = 0.84


@lru_cache(None)
def model(k):
    x = ET.parse("template.xml")
    a = x.find("asset")
    w = x.find("worldbody")
    c = x.find("contact")
    c.remove(c.find("pair"))
    w.remove(w.find('body[@name="plain_cylinder"]'))
    w.remove(w.find('site[@name="goal"]'))
    info = meta[k]
    dims = np.array(info["dims"])
    b = ET.SubElement(
        w, "body", name="target", pos=vec([0.315, -0.27, table_z + dims[2] / 2 + 0.002])
    )
    ET.SubElement(b, "freejoint", name="object_free")
    I = np.array(info["inertia"])
    ET.SubElement(
        b,
        "inertial",
        pos=vec(info["com"]),
        mass=str(info["mass"]),
        fullinertia=vec([*np.diag(I), I[0, 1], I[0, 2], I[1, 2]]),
    )
    ET.SubElement(a, "mesh", name="scan", file=f"assets/{k}.obj")
    ET.SubElement(a, "texture", type="2d", file=f"assets/{k}.png", name="texture")
    ET.SubElement(a, "material", texture="texture", name="label", specular=".12")
    ET.SubElement(
        b,
        "geom",
        type="mesh",
        mesh="scan",
        material="label",
        contype="0",
        conaffinity="0",
        group="2",
        name="surface",
    )
    for i in range(max(info["parts"], 1)):
        name = f"proxy{i}"
        if k == "005":
            shape = dict(type="cylinder", size=vec(dims[[0, 2]] / 2))
        elif k == "009":
            shape = dict(type="box", size=vec(dims / 2))
        else:
            ET.SubElement(a, "mesh", name=name, file=f"assets/{k}_{i}.stl")
            shape = dict(type="mesh", mesh=name)
        ET.SubElement(
            b,
            "geom",
            name=name,
            contype="2",
            conaffinity="3",
            condim="4",
            friction=".35 .005 .0001",
            solref=".008 1",
            solimp=".9 .98 .001",
            group="5",
            rgba=".08 .64 .64 1",
            **shape,
        )
        ET.SubElement(
            c,
            "pair",
            geom1=name,
            geom2="scene_task2_table_top",
            condim="6",
            friction=".35 .35 .003 .0005 .0005",
            solref=".006 1",
            solimp=".90 .98 .001",
        )
    m = mj.MjModel.from_xml_string(ET.tostring(x.getroot(), encoding="unicode"))
    assert (
        m.nq == 25
        and m.nu == 13
        and m.neq == 5
        and np.all(m.eq_type == mj.mjtEq.mjEQ_JOINT)
    )
    return m


def reset(m, start):
    d = mj.MjData(m)
    d.qpos[:7] = HOME
    d.ctrl[6:] = HOME
    d.qpos[18:] = start
    mj.mj_forward(m, d)
    return d


@lru_cache(None)
def settle(k, h=0.03, seconds=3.0):
    m = model(k)
    q = m.qpos0[18:].copy()
    q[2] += h - 0.002
    d = reset(m, q)
    dt = m.opt.timestep
    rows = []
    for i in range(round(seconds / dt)):
        d.ctrl[6:] = HOME + d.qfrc_bias[:7] / m.actuator_gainprm[6:, 0]
        mj.mj_step(m, d)
        rows.append([d.time, *d.qpos[18:], *d.qvel[18:], d.ncon])
    assert not d.warning.number.any()
    return np.array(rows)


if __name__ == "__main__":
    import pandas as pd

    rows = []
    for k in meta:
        for h in [0.03, 0.001]:
            t = settle(k, h)
            v = t[-400:]
            print(k, h, t[-1, :8], np.max(abs(v[:, 8:14]), 0))
            np.savez_compressed(f"assets/drop_{k}_{h}.npz", trace=t)
            rows.append(
                [
                    k,
                    h,
                    t[:, 10].min(),
                    np.ptp(v[:, 1:4], axis=0).max() * 1000,
                    np.linalg.norm(v[:, 8:11], axis=1).max() * 1000,
                    np.linalg.norm(v[:, 11:14], axis=1).max(),
                    v[:, 14].min(),
                    *t[-1, 1:8],
                ]
            )
    pd.DataFrame(
        rows,
        columns="object_id height_m min_vz last_range_mm speed_mm_s omega_rad_s min_contacts x y z w qx qy qz".split(),
    ).to_csv("drop.csv", index=False)
