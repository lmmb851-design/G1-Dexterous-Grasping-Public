import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import PercentFormatter
from matplotlib.colors import LinearSegmentedColormap
from freeze import read
import pandas as pd, numpy as np, sys
from pathlib import Path

font_manager.fontManager.addfont(
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
)
ink = "#172f46"
teal = "#047c79"
gray = "#587184"
purple = "#534d9f"
red = "#bf4e2e"
gold = "#bf7b13"
blue = "#386eb4"
colors = [teal, red, blue, gold, purple]
plt.rcParams.update(
    {
        "font.family": ["Noto Sans CJK JP", "DejaVu Sans"],
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "axes.axisbelow": True,
        "axes.labelcolor": ink,
        "text.color": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.unicode_minus": False,
        "grid.color": "#dce6e8",
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
        "axes.titlepad": 12,
    }
)
objects = ["005", "013", "009", "017", "006"]
names = dict(zip(objects, ["汤罐", "苹果", "果冻粉盒", "橙子", "芥末瓶"]))
group = ["P0", "P1", "P2", "P3", "P4L", "P4H"]


def finish(fig, name, title, sub):
    fig.text(0.045, 0.94, title, fontsize=19, weight="bold")
    fig.text(0.045, 0.877, sub, color=gray, fontsize=11)
    fig.savefig(
        "FIGURES/" + name + ".png",
        dpi=160,
        facecolor="white",
        bbox_inches="tight",
        pad_inches=0.25,
    )
    plt.close(fig)


def paired():
    stats = read("LABEL_FLIP_ANALYSIS.csv")
    q = stats[stats.object_id == "all"]
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(12, 5.9), gridspec_kw={"width_ratios": [1.05, 1]}
    )
    fig.subplots_adjust(left=0.17, right=0.98, bottom=0.12, top=0.73, wspace=0.18)
    x = np.arange(6)
    lab = [
        "P0  原始",
        "P1  半步长",
        "P2  提高精度",
        "P3  较硬接触",
        "P4L  低摩擦",
        "P4H  高摩擦",
    ]
    y2 = q[q.label.eq("Y2")].set_index("group").loc[group]
    a.barh(x, y2.success, color=[ink, blue, blue, teal, teal, teal], height=0.55)
    a.set_yticks(x, lab)
    a.invert_yaxis()
    a.set_xlim(0, 100)
    a.grid(axis="x")
    for j, v in enumerate(y2.success):
        a.text(v + 2, j, f"{v}%", va="center")
    a.set_title("稳定抬升通过率")
    b.set_title("相对 P0 的标签变化（个）")
    b.barh(x, -y2.loss, color=red, height=0.52, label="成功转失败")
    b.barh(x, y2.gain, color=teal, height=0.52, label="失败转成功")
    for j, (neg, pos) in enumerate(zip(y2.loss, y2.gain)):
        b.text(-neg - 0.6, j, str(neg), ha="right", va="center", color=red)
        b.text(pos + 0.6, j, str(pos), ha="left", va="center", color=teal)
    b.axvline(0, color=gray, lw=1)
    b.set_xlim(-15, 15)
    b.set_xticks([])
    b.set_yticks([])
    b.set_ylim(a.get_ylim())
    b.legend(ncol=2, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.01))
    finish(
        fig,
        "paired",
        "同一批案例下，区分数值变化和摩擦假设",
        "每组 100 条分层案例，蓝色为数值检查，绿色为接触与材料假设。按相同初态和 400 Hz 参考指令配对。",
    )
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 6))
    fig.subplots_adjust(left=0.10, right=0.97, bottom=0.16, top=0.73, wspace=0.30)
    for ax, col, unit in [
        (a, "depth_mm_max", "峰值穿入 / mm"),
        (b, "normal_N_max", "峰值法向力和 / N"),
    ]:
        data = read("PARAMETER_SENSITIVITY.csv")
        vals = [data[data.group == g][col] for g in group]
        bp = ax.boxplot(
            vals,
            showfliers=True,
            patch_artist=True,
            widths=0.56,
            medianprops={"color": ink, "linewidth": 2},
            flierprops={"markersize": 3, "markeredgecolor": gray},
        )
        for box, c in zip(bp["boxes"], [ink, blue, blue, teal, teal, teal]):
            box.set_facecolor(c)
            box.set_alpha(0.36)
        ax.set_xticks(np.arange(1, 7), group)
        ax.set_title(unit)
        ax.grid(axis="y")
    finish(
        fig,
        "depth_force",
        "接触变硬后，穿入与挤压力变化不同",
        "每点对应一次试验的全程峰值。箱体为四分位距，须线延伸至 1.5 倍四分位距范围内的最远观测值。",
    )


def contact():
    d = read("CONTACT_ANALYSIS.csv")
    p = d[d.Y2.eq(1)]
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    fig.subplots_adjust(left=0.09, right=0.97, bottom=0.17, top=0.72, wspace=0.25)
    for k, c in zip(objects, colors):
        g = p[p.object_id.eq(k)]
        axes[0].scatter(
            g.depth_mm_max, g.longest5_s, s=13, color=c, alpha=0.55, label=names[k]
        )
        axes[1].scatter(g.air_hand_normal_N, g.air_hand_z_N, s=12, color=c, alpha=0.55)
    axes[0].set_title("穿入峰值与连续超过 5 mm 的最长时长")
    axes[0].set(xlabel="穿入峰值 / mm", ylabel="连续时长 / s")
    axes[1].set_title("保持时的挤压力与竖直支撑")
    axes[1].set(xlabel="手物法向力和均值 / N", ylabel="手对物体的竖直合力均值 / N")
    for ax in axes:
        ax.grid()
    fig.legend(ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.02), frameon=False)
    finish(
        fig,
        "contact",
        "穿入峰值、持续时间和支撑力要分别看",
        f"原始稳定抬升通过的 {len(p)} 条轨迹。横向挤压可互相抵消，法向力相加并非物体净受力。",
    )
    fig, axs = plt.subplots(3, 1, figsize=(11.8, 8.2), sharex=True)
    fig.subplots_adjust(top=0.785, bottom=0.14, left=0.105, right=0.97, hspace=0.22)
    ex = []
    for k, c in zip(objects, colors):
        w = p[p.object_id == k]
        r = w.loc[(w.depth_mm_max - w.depth_mm_max.median()).abs().idxmin()]
        ex.append(r.trial_id)
        s = np.load("runs/" + r.trial_id + ".npz")["signal"]
        t = np.arange(5200) / 400
        for ax, z in zip(axs, [s[:, 8], s[:, 11], s[:, 10] / r.weight_N]):
            ax.plot(t, z, lw=1.15, color=c, label=names[k] + " " + r.trial_id)
    for a, y in zip(axs, ["最大穿入 / mm", "法向力和 / N", "竖直支撑 / 重力"]):
        a.set_ylabel(y)
        a.grid()
        a.axvspan(7.1, 8.2, alpha=0.09, color=teal)
        a.set_xlim(2, 11.5)
    axs[-1].set_ylim(-2, 4)
    axs[-1].axhline(1, color=ink, ls="--", lw=0.8)
    axs[-1].set_xlabel("仿真时间 / s")
    fig.legend(
        *axs[0].get_legend_handles_labels(),
        ncol=3,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.01),
        fontsize=9,
        frameon=False,
    )
    finish(
        fig,
        "traces",
        "从闭合到释放的接触过程",
        "每类取 Y2 成功中穿入峰值最接近该类中位数的一条。底图仅显示 −2 到 4 倍重力范围，底色标出空中保持窗。",
    )


def direction():
    r = read("TABLES/perturb_magnitude.csv")
    v = read("TABLES/perturb_vector.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 6))
    fig.subplots_adjust(top=0.72, left=0.085, right=0.975, bottom=0.17, wspace=0.21)
    for ax in (a, b):
        ax.grid(axis="y")
    for col, c, l in [
        ("Y2_rate", teal, "稳定抬升"),
        ("Y3_rate", blue, "搬运"),
        ("Y2_per_grid", gray, "抬升（含规划拒绝）"),
    ]:
        a.plot(
            r.mm, r[col], marker="o", color=c, ls="--" if c == gray else "-", label=l
        )
    a.set_xticks(r.mm)
    a.set_ylim(0, 1)
    a.set_title("按幅值汇总的通过率")
    a.set_xlabel("误差幅值 / mm")
    a.yaxis.set_major_formatter(PercentFormatter(1))
    a.legend(loc="lower left", frameon=False, fontsize=9)
    p = r[r.mm.gt(0)]
    j = np.arange(len(p))
    b.bar(j - 0.17, p.Y2_loss, 0.33, color=red, label="成功转失败")
    b.bar(j + 0.17, p.Y2_gain, 0.33, color=teal, label="失败转成功")
    for u, x, y in zip(j, p.Y2_loss, p.Y2_gain):
        b.text(u - 0.17, x + 0.4, str(x), ha="center", fontsize=10)
        b.text(u + 0.17, y + 0.4, str(y), ha="center", fontsize=10)
    b.set_xticks(j, p.mm)
    b.set_xlabel("误差幅值 / mm")
    b.set_title("与 0 mm 配对的 Y2 翻转次数")
    b.legend(frameon=False, fontsize=9, ncol=2)
    b.set_ylim(0, max(p.Y2_loss.max(), p.Y2_gain.max()) * 1.3 + 3)
    finish(
        fig,
        "errors",
        "单看总通过率可能遗漏双向翻转",
        "基准每候选一次，非零幅值按八方向测试。实线和柱图限实际执行记录，虚线以全部计划为分母。15、20 mm 为压力测试。",
    )
    fig, ax = plt.subplots(figsize=(11.8, 6.3))
    fig.subplots_adjust(top=0.75, bottom=0.17, left=0.1, right=0.955)
    mat = v.pivot(index="angle_deg", columns="mm", values="Y2_matched_delta") * 100
    u = max(abs(mat.values).max(), 1)
    cm = LinearSegmentedColormap.from_list("div", ["#a83c23", "#faf6ef", "#007e77"])
    ax.imshow(mat, cmap=cm, vmin=-u, vmax=u, aspect="auto")
    ax.set_xticks(range(5), [f"{int(n)} mm" for n in mat.columns])
    ax.xaxis.tick_top()
    ax.set_yticks(range(8), [f"{int(n)}°" for n in mat.index])
    for i, j in np.ndindex(mat.shape):
        x = mat.iloc[i, j]
        ax.text(
            j,
            i,
            f"{x:+.1f}",
            ha="center",
            va="center",
            color="white" if abs(x) > 0.57 * u else ink,
        )
    finish(
        fig,
        "directions",
        "不同方向下稳定抬升通过率的配对变化",
        "单位为百分点。估计减真值，世界 +X 为 0°，逆时针为正。红色表示相对同一批候选的名义结果下降。",
    )


if __name__ == "__main__":
    for x in sys.argv[1:]:
        {"paired": paired, "contact": contact, "direction": direction}[x]()
