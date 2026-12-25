from analysis_day1 import *
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.font_manager import fontManager
from matplotlib.colors import LinearSegmentedColormap

fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
ink = "#142a42"
teal = "#007e79"
rust = "#bf512e"
plt.rcParams.update(
    {
        "font.family": ["Noto Sans CJK JP", "DejaVu Sans"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "axes.axisbelow": True,
        "axes.labelcolor": ink,
        "text.color": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "font.size": 12,
        "grid.color": "#d6dfe3",
        "xtick.major.size": 0,
        "ytick.major.size": 0,
    }
)
d = augmented("GRASP_RESULTS.csv", "audit_batch.csv")
names = {
    "005": "汤罐",
    "013": "苹果",
    "009": "果冻粉盒",
    "017": "橙子",
    "006": "芥末瓶",
}
obj = list(names)
titles = ["对掌接触", "抬升并保持", "搬运", "末段通过", "受控放置"]
palette = ["#486eab", "#60aea9", teal, "#d59d44", rust]


def export(fig, name):
    fig.savefig(
        "FIGURES/" + name + ".png", dpi=155, bbox_inches="tight", pad_inches=0.25
    )
    plt.close(fig)


def top(fig, title, sub):
    fig.text(0.05, 0.94, title, fontsize=21, weight="bold")
    fig.text(0.05, 0.88, sub, fontsize=12, color="#496279")


def base(title, sub):
    fig, ax = plt.subplots(figsize=(11, 5.9))
    fig.subplots_adjust(left=0.105, bottom=0.14, top=0.75, right=0.98)
    top(fig, title, sub)
    ax.grid(axis="y")
    return fig, ax


fig, ax = base(
    "同一批可执行试次的分阶段通过率",
    "每个物体均安排 250 次。标签分母为已执行次数，受控放置另要求松手前已着桌。",
)
s = read(tables / "objects.csv").set_index("object_id").loc[obj]
for j, c in enumerate(stages):
    y = s[c + "_rate"]
    xx = np.arange(5) + (j - 2) * 0.163
    ax.bar(xx, y, width=0.15, color=palette[j], label=titles[j])
    for x, v in zip(xx, y):
        ax.text(x, v + 0.017, f"{v * 100:.0f}", fontsize=9, ha="center")
ax.set_xticks(range(5), [f"{names[k]}\nn = {s.loc[k, 'executed']}" for k in obj])
ax.yaxis.set_major_formatter(PercentFormatter(1))
ax.set_ylim(0, 1.1)
ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=5, frameon=False)
export(fig, "stages")
w = read(tables / "matched_error.csv")
fig, ax = base(
    "定位误差与各阶段结局",
    f"固定五档均可执行的 {w.executed.iloc[0]} 个场景候选。每档仅采一个方向，折线只连接观测值。",
)
for j, c in enumerate(stages):
    ax.plot(w.mm, w[c + "_rate"], color=palette[j], label=titles[j], lw=2.3, marker="o")
ax.set_xticks(w.mm)
ax.set_xlabel("平面定位误差  /  mm")
ax.set_ylim(0, 1.04)
ax.yaxis.set_major_formatter(PercentFormatter(1))
ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=5, frameon=False)
export(fig, "errors")
reasons = {
    "no_opposition": "对掌接触不足",
    "lift_or_hold": "抬升或持稳失败",
    "unexpected_collision": "非预期碰撞",
    "lost_in_transit": "搬运中失去支撑或净空",
    "short_travel": "水平位移不足",
    "unstable_or_contact": "释放后未稳定或仍有接触",
    "goal_error": "中心误差超限",
    "release_order": "末段通过但着桌顺序未通过",
    "planning_collision": "规划碰撞",
    "IK_rejected": "逆解或路径拒绝",
}
counts = (
    d.loc[d.outcome.ne("controlled_success")]
    .apply(
        lambda r: (
            r.outcome
            if r.outcome in ["planning_collision", "IK_rejected", "release_order"]
            else r.failure_reason
        ),
        axis=1,
    )
    .value_counts()
    .sort_values()
)
fig, ax = base(
    "未通过受控放置的主要原因",
    "按每次试验首要失败归类。灰色为规划拒绝，单独保留在任务日志中。",
)
fig.subplots_adjust(left=0.28, top=0.82, bottom=0.08)
ax.grid(False)
ax.grid(axis="x")
ax.barh(
    [reasons.get(v, v) for v in counts.index],
    counts,
    color=[
        "#95a6b4"
        if c in ["IK_rejected", "planning_collision"]
        else rust
        if c == "release_order"
        else teal
        for c in counts.index
    ],
    height=0.6,
)
for i, c in enumerate(counts):
    ax.text(c + 2, i, str(c), va="center")
ax.set_xlim(0, counts.max() * 1.14)
export(fig, "failures")
a = read(tables / "quality.csv")
v = a[a.n_exec.eq(5)]
fig, axes = plt.subplots(1, 2, figsize=(13, 10))
fig.subplots_adjust(top=0.79, wspace=0.22)
top(
    fig,
    "同一物体、同一摆位下的候选差异",
    "每格为五档扰动中通过的次数。灰格表示存在规划拒绝，不按零分处理。每行对应一个场景，列为构型编号。",
)
for ax, key, title in zip(
    axes, ["transport_success", "controlled_place"], ["完成搬运", "受控放置"]
):
    mat = (
        v.pivot(index=["object_id", "scene_id"], columns="candidate_id", values=key)
        .reindex(pd.MultiIndex.from_product([obj, range(5)]))
        .reindex(columns=range(10))
        * 5
    )
    cmap = LinearSegmentedColormap.from_list("q", ["#fff5dc", "#88c9c0", "#006260"])
    cmap.set_bad("#d9dfe4")
    ax.imshow(mat, cmap=cmap, vmin=0, vmax=5, aspect="auto")
    ax.set_xticks(range(10), [f"C{i}" for i in range(10)])
    ax.xaxis.tick_top()
    ax.set_title(title, fontsize=16, pad=16)
    ax.set_yticks(
        range(25),
        [f"{names[k]}  {j}" if j == 0 else f"{j}" for k in obj for j in range(5)],
        fontsize=10,
    )
    for i, j in np.ndindex(mat.shape):
        x = mat.iloc[i, j]
        if np.isfinite(x):
            ax.text(
                j,
                i,
                str(round(x)),
                va="center",
                ha="center",
                color="white" if x > 3 else ink,
                fontsize=10,
            )
    for i in range(4):
        ax.axhline(4.5 + i * 5, color="white", linewidth=3)
export(fig, "quality")
