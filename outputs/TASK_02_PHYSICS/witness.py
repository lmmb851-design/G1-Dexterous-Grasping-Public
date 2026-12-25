"""Localize the deepest contact on each recorded pose, with a visual surface check."""

from audit import mesh
from experiment import *
from scipy.spatial import cKDTree
import trimesh, pandas as pd


@lru_cache(None)
def surface(k, body):
    m = model(k)
    visual = trimesh.util.concatenate(
        [
            mesh(m, i)
            for i in range(m.ngeom)
            if m.geom_bodyid[i] == body and m.geom_group[i] == 2
        ]
    )
    p = trimesh.sample.sample_surface(visual, 120000, seed=20261217)[0]
    return cKDTree(np.vstack((p, visual.vertices)))


def local(d, body, x):
    return (x - d.xpos[body]) @ d.xmat[body].reshape(3, 3)


def snap(k, uid, d, xpos, i, phase, m, idx):
    d.qpos[:] = xpos
    mj.mj_fwdPosition(m, d)
    depth = 0
    rec = None
    for c in d.contact:
        g, h = c.geom
        sign = 1
        if idx[g] == 7:
            g, h = h, g
            sign = -1
        if idx[h] != 7 or not (1 <= idx[g] <= 6) or c.dist >= -depth:
            continue
        depth = -c.dist
        n = sign * c.frame[:3]
        bh = m.geom_bodyid[g]
        bo = m.geom_bodyid[h]
        hp = local(d, bh, c.pos + depth * n / 2)
        op = local(d, bo, c.pos - depth * n / 2)
        dh = surface("005", bh).query(hp)[0]
        do = surface(k, bo).query(op)[0]
        rec = dict(
            trial_id=uid,
            object_id=k,
            phase=phase,
            time_s=i * dt,
            geom=m.geom(g).name,
            proxy=m.geom(h).name,
            depth_mm=depth * 1000,
            visual_hand_distance_mm=dh * 1000,
            visual_object_distance_mm=do * 1000,
            hand_local_mm=(hp * 1000).tolist(),
            obj_local_mm=(op * 1000).tolist(),
        )
    return rec


if __name__ == "__main__":
    out = []
    for k in meta:
        m, idx = config(k, "P0")
        d = mj.MjData(m)
        for uid, r in rows.items():
            if r["object_id"] != k:
                continue
            with np.load(S / r["trace"]) as z:
                q = z["q"]
            for phase, i in [("peak", 0), ("hold", 3040)]:
                if phase == "peak":
                    # Re-evaluate after full traces are available, no dynamic re-integration.
                    if not Path("runs/" + uid + ".npz").exists():
                        continue
                    with np.load("runs/" + uid + ".npz") as z:
                        i = z["signal"][:, 8].argmax()
                item = snap(k, uid, d, q[i], i, phase, m, idx)
                if item:
                    out.append(dict(item, Y2=int(float(r["lift_success"]))))
    df = pd.DataFrame(out)
    df.to_csv("TABLES/witness.csv", index=False)
    for tag, v in df[df.Y2.eq(1)].groupby("phase"):
        print(
            tag,
            v.groupby("object_id")[
                ["depth_mm", "visual_hand_distance_mm", "visual_object_distance_mm"]
            ]
            .median()
            .round(3)
            .to_string(),
        )
        print(v.groupby(["object_id", "geom"]).size().to_string())
