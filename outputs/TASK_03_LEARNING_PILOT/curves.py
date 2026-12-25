from style import *

split = read("SPLIT.csv")
rows = []
fig, axs = plt.subplots(5, 4, figsize=(16, 12), sharex=True)
for n, r in enumerate(split.query("example==1").sort_values("object_id").itertuples()):
    for mode, col in [("F0", red), ("F1", teal)]:
        z = np.load("runs/" + r.trial_id + "_" + mode + ".npz")
        s = z["states"]
        b = z["signal"]
        e = z["extra"]
        c = z["ctrl"]
        t = np.arange(len(s)) / 400
        x = s[:, [8, 7, 10, 12, 14, 16]]
        a = axs[n]
        hold = slice(2840, 3280)
        for j in range(6):
            rows.append(
                dict(
                    trial_id=r.trial_id,
                    mode=mode,
                    channel=j,
                    q=x[hold, j].mean(),
                    target=c[hold, j].mean(),
                    raw=e[hold, 12 + j].mean(),
                    torque=e[hold, j].mean(),
                    constraint=e[hold, 6 + j].mean(),
                    passive_minus_bias=e[hold, 18 + j].mean(),
                    balance_mean=e[hold, [j, 6 + j, 18 + j]].sum(1).mean(),
                    thumb_mimic_max=abs(s[:, 9] - s[:, 8]).max(),
                    other_mimic_max=abs(s[:, 11:18:2] - s[:, 10:17:2] * 1.155).max(),
                    peak_depth=b[:, 8].max(),
                    hold_normal=b[hold, 11].mean(),
                )
            )
        for ax, y in zip(a, [b[:, 8], x[:, 0], b[:, 11], e[:, 0]]):
            ax.plot(t, y, color=col, lw=0.9, label=mode)
        if mode == "F1":
            a[1].plot(t, c[:, 0], color=ink, ls="--", lw=1, label="目标")
            for ax in a:
                ax.grid(axis="y")
                ax.axvspan(7.1, 8.2, color=gray, alpha=0.1)
                ax.set_xlim(2.4, 11.5)
            a[0].set_ylabel(names[r.object_id])
for j, h in enumerate(
    ["最深穿入 / mm", "拇指屈曲 / rad", "法向力之和 / N", "拇屈驱动力矩 / N m"]
):
    axs[0, j].set_title(h)
    axs[-1, j].set_xlabel("时间 / s")
fig.suptitle(
    "五个调试案例   ·   红色 F0，绿色 F1，虚线为目标，阴影为保持段", fontsize=17
)
fig.tight_layout()
fig.savefig("FIGURES/curves.png", dpi=140)
plt.close()
pd.DataFrame(rows).to_csv("TABLES/torque.csv", index=False)
fig, axs = plt.subplots(3, 5, figsize=(15, 8))
for j, k in enumerate(sorted(names)):
    z = np.load("TABLES/full_" + k + ".npz")
    o = np.load("CANDIDATE_DATASET/obs_" + k + "_0.npz")
    v, u = np.where(o["mask"])
    a = axs[0, j]
    a.imshow(o["rgb"])
    a.set(xlim=(min(u) - 25, max(u) + 25), ylim=(max(v) + 25, min(v) - 25))
    a.axis("off")
    a.set_title(names[k])
    for i, cloud in enumerate(["full", "visible"]):
        xyz = z[cloud] * 1000
        ax = axs[i + 1, j]
        ax.scatter(
            xyz[:, 0] + 0.35 * xyz[:, 1],
            xyz[:, 2] + 0.18 * xyz[:, 1],
            c=xyz[:, 1],
            cmap="viridis",
            s=1,
        )
        ax.set_aspect("equal")
        ax.set(xlim=(-68, 68), ylim=(-110, 110))
        if j == 0:
            ax.set_ylabel(["完整扫描", "可见点"][i] + " / mm")
fig.suptitle(
    "场景 0   ·   RGB 裁剪与同尺度点云斜投影（仅对照图使用真值对齐）", fontsize=16
)
fig.tight_layout()
fig.savefig("FIGURES/rgbd.png", dpi=150)
