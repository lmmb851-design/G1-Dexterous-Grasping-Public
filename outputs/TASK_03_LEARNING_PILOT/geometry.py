from experiment import *
from style import *
import trimesh, glob
from scipy.spatial import cKDTree, ConvexHull


def mesh(m, i):
    x = m.geom_dataid[i]
    va = m.mesh_vertadr[x]
    fa = m.mesh_faceadr[x]
    v = m.mesh_vert[va : va + m.mesh_vertnum[x]] @ mat(m.geom_quat[i]).T + m.geom_pos[i]
    return trimesh.Trimesh(
        v * 1000, m.mesh_face[fa : fa + m.mesh_facenum[x]], process=False
    )


def outline(ax, p, xy, c):
    v = p[:, xy]
    idx = ConvexHull(v).vertices
    w = v[np.r_[idx, idx[0]]]
    ax.plot(*w.T, color=c, lw=1.2)


def tree(m):
    return cKDTree(trimesh.sample.sample_surface(m, 120000, seed=508)[0])


m, idx = config("005", "P0")
d = mj.MjData(m)
thumb = m.geom("revo_right_thumb_proximal_link_col").id
visual = m.geom("right_thumb_proximal_link_visual_0").id
geom = mesh(m, thumb)
vis = mesh(m, visual)
hull = geom.convex_hull
tv = tree(vis)
tg = tree(geom)
pd.DataFrame(
    [
        dict(
            mesh=n,
            low=v.bounds[0].tolist(),
            high=v.bounds[1].tolist(),
            vertices=len(v.vertices),
            p95_distance_to_visual=np.percentile(
                tv.query(trimesh.sample.sample_surface(v, 10000, seed=508)[0])[0], 95
            ),
        )
        for n, v in [("visual", vis), ("collision", geom), ("hull", hull)]
    ]
).to_csv("TABLES/thumb.csv", index=False)
for i, num in [(visual, "05"), (thumb, "06")]:
    raw = trimesh.load(glob.glob("assets/g1/" + num + "_*")[0], process=False)
    print(
        "source to compiled max mm",
        cKDTree(mesh(m, i).vertices).query(raw.vertices * 1000)[0].max(),
    )
assert sum((m.geom_bodyid == m.geom_bodyid[thumb]) & (m.geom_contype > 0)) == 1
fig, axs = plt.subplots(1, 2, figsize=(11, 5))
d.qpos[:] = np.load("runs/005_3_4_8_F0.npz")["states"][1700, :25]
mj.mj_forward(m, d)
palm = m.body("right_base_link").id
for i in range(m.ngeom):
    if not (
        m.geom(i).name.startswith("right_")
        and "_visual_" in m.geom(i).name
        or 1 <= idx[i] <= 6
    ):
        continue
    if "wrist" in m.geom(i).name:
        continue
    b = m.geom_bodyid[i]
    p = (
        mesh(m, i).vertices @ d.xmat[b].reshape(3, 3).T
        + 1000 * (d.xpos[b] - d.xpos[palm])
    ) @ d.xmat[palm].reshape(3, 3)
    for ax, xy in zip(axs, [[0, 2], [1, 2]]):
        if idx[i] >= 1:
            outline(ax, p, xy, red)
        else:
            ax.scatter(*p[::3, xy].T, s=0.08, c=teal, alpha=0.55)
for ax, name in zip(axs, ["掌系 XZ", "掌系 YZ"]):
    ax.set_aspect("equal")
    ax.set_title(name + "  / mm")
fig.suptitle("右手闭合中途   ·   绿色为视觉网格，红线为各凸碰撞体投影", fontsize=15)
fig.tight_layout()
fig.savefig("FIGURES/overlay.png", dpi=155)
plt.close()
fig, axs = plt.subplots(1, 5, figsize=(15, 4.4))
pts = []
data = []
for ax, uid in zip(axs, sorted(examples)):
    k = uid[:3]
    m, idx = config(k, "P0")
    d = mj.MjData(m)
    z = np.load("runs/" + uid + "_F0.npz")
    s = z["states"]
    sig = z["signal"]
    e = z["extra"]
    c = z["ctrl"]
    for t in range(1040, 3280, 10):
        d.qpos[:] = s[t, :25]
        mj.mj_fwdPosition(m, d)
        for con in d.contact:
            g, h = con.geom
            sign = 1
            if idx[g] == 7:
                g, h = h, g
                sign = -1
            if idx[h] != 7 or not 1 <= idx[g] <= 6 or con.dist >= 0:
                continue
            local = (con.pos - d.xpos[palm]) @ d.xmat[palm].reshape(3, 3) * 1000
            pt = dict(
                uid=uid,
                time=t / 400,
                geom=m.geom(g).name,
                depth=-con.dist * 1000,
                x=local[0],
                y=local[1],
                z=local[2],
            )
            if g == thumb:
                b = m.geom_bodyid[g]
                a = (
                    (con.pos - sign * con.dist * con.frame[:3] / 2 - d.xpos[b])
                    @ d.xmat[b].reshape(3, 3)
                    * 1000
                )
                pts.append(a)
                pt.update(
                    visual_gap=tv.query(a)[0],
                    raw_gap=tg.query(a)[0],
                    local_mm=a.tolist(),
                )
            data.append(pt)
    w = pd.DataFrame(data).query("uid==@uid")
    sc = ax.scatter(w.y, w.z, c=w.depth, s=10, cmap="viridis", vmin=0, vmax=8)
    ax.set(title=names[k], xlabel="掌系 Y / mm", xlim=(-90, 95), ylim=(-30, 170))
    ax.set_aspect("equal")
axs[0].set_ylabel("掌系 Z / mm")
fig.colorbar(sc, ax=axs, label="穿入 / mm", shrink=0.7)
fig.suptitle("闭合至保持结束   ·   每 25 ms 取样，含失败过程", fontsize=16)
fig.savefig("FIGURES/contacts.png", bbox_inches="tight", dpi=155)
plt.close()
w = pd.DataFrame(data)
w.to_csv("TABLES/points.csv", index=False)
print(w[w.depth > 5].groupby("uid")[["visual_gap", "raw_gap"]].quantile([0.5, 0.95]))
fig, axs = plt.subplots(1, 2, figsize=(11, 4))
for ax, xy in zip(axs, [[1, 2], [1, 0]]):
    for v, col, label in [(vis, teal, "视觉"), (geom, blue, "碰撞原网格")]:
        ax.scatter(*v.vertices[:, xy].T, s=0.4, c=col, alpha=0.5, label=label)
    outline(ax, hull.vertices, xy, red)
    ax.scatter(*np.array(pts)[:, xy].T, s=3, c=gold, label="估计接触面点")
    ax.set_aspect("equal")
    ax.set_title(
        "近节局部 Y" + "ZXY"[xy[1] if xy[1] != 2 else 0] + " / mm"
        if xy[1] == 2
        else "近节局部 YX / mm"
    )
axs[1].legend(markerscale=4, fontsize=9)
fig.suptitle("拇指近节   ·   红线为碰撞凸包外轮廓", fontsize=16)
fig.tight_layout()
fig.savefig("FIGURES/thumb.png", dpi=160)
plt.close()
