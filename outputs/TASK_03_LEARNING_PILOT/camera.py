from poses import *
from scipy.spatial import cKDTree
import trimesh, pandas as pd
from style import *

D = Path("CANDIDATE_DATASET")
width, height = 1280, 720


def observe(k):
    m = model(k)
    cam = m.cam("head_rgbd").id
    opt = mj.MjvOption()
    opt.geomgroup[5] = 0
    opt.sitegroup[:] = 0
    f = height / 2 / np.tan(np.radians(m.cam_fovy[cam] / 2))
    cx = (width - 1) / 2
    cy = (height - 1) / 2
    mesh = trimesh.load(f"assets/{k}.obj", process=False)
    full = trimesh.sample.sample_surface(mesh, 100000, seed=508)[0]
    tree = cKDTree(full)
    with mj.Renderer(m, height=height, width=width) as r:
        for j in range(5):
            true = start_pose(k, j)
            d = reset(m, true)
            r.update_scene(d, "head_rgbd", scene_option=opt)
            rgb = r.render().copy()
            r.enable_depth_rendering()
            depth = r.render().copy()
            r.disable_depth_rendering()
            r.enable_segmentation_rendering()
            seg = r.render().copy()
            r.disable_segmentation_rendering()
            mask = (seg[:, :, 0] == m.geom("surface").id) & (
                seg[:, :, 1] == int(mj.mjtObj.mjOBJ_GEOM)
            )
            v, u = np.where(mask)
            z = depth[v, u].astype(float)
            assert len(z) > 0
            rotcam = d.cam_xmat[cam].reshape(3, 3)
            pos = d.cam_xpos[cam]
            pc = np.c_[(u - cx) * z / f, (cy - v) * z / f, -z] @ rotcam.T + pos
            low, high = pc.min(0), pc.max(0)
            center = (low + high) / 2
            center[2] = (high[2] + table_z) / 2
            idx = np.random.default_rng(330 + j).choice(
                len(pc), 1024, replace=len(pc) < 1024
            )
            rel = (pc[idx] - center).astype("f")
            np.savez_compressed(
                D / f"obs_{k}_{j}.npz",
                cloud=rel,
                center=center,
                cam_pos=pos,
                cam_rot=rotcam,
                K=[[f, 0, cx], [0, f, cy], [0, 0, 1]],
                mask=mask,
                depth=depth,
                rgb=rgb,
            )
            # simulator truth only used below for post-render diagnostics
            local = (pc - true[:3]) @ mat(true[3:])
            dist = tree.query(local)[0] * 1000
            back = (pc - pos) @ rotcam
            err = np.hypot(
                cx - f * back[:, 0] / back[:, 2] - u,
                cy + f * back[:, 1] / back[:, 2] - v,
            )
            yield dict(
                object_id=k,
                scene=j,
                pixels=len(z),
                distinct=len(np.unique(idx)),
                p95_mm=np.percentile(dist, 95),
                reproject_px=err.max(),
                dx_mm=(center[0] - true[0]) * 1000,
                dy_mm=(center[1] - true[1]) * 1000,
                dz_mm=(center[2] - true[2]) * 1000,
                observed_size_mm=(high - low) * 1000,
            )
            if not j:
                np.savez_compressed(
                    "TABLES/full_" + k + ".npz", full=full[:4096], visible=local[idx]
                )


if __name__ == "__main__":
    out = []
    for k in sorted(meta):
        out.extend(list(observe(k)))
        print(out[-5], flush=True)
    pd.DataFrame(out).to_csv("TABLES/cameras.csv", index=False)
