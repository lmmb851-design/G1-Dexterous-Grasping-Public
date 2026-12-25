from common import *
from theme import plt, teal, ink, gray, blue, red, gold, colors
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

e = read("ROBUSTNESS_BY_ERROR.csv")


def export(f, filename, title, note):
    f.suptitle(title, x=0.06, y=0.975, ha="left", fontsize=18, fontweight="bold")
    f.text(0.06, 0.882, note, color=gray, fontsize=11)
    f.tight_layout(rect=(0.04, 0.03, 0.99, 0.835), w_pad=3)
    f.savefig("FIGURES/" + filename + ".png", dpi=170)
    plt.close(f)


fig, ax = plt.subplots(1, 2, figsize=(12, 5.1))
for a, exp, title in zip(
    ax, ["CV", "LOO"], ["构型分组  ·  125 个候选池", "整物体留出  ·  25 个候选池"]
):
    for m, col, marker, ls in [
        ("A", gray, "o", "-"),
        ("B", gold, "D", "-"),
        ("C-LR", blue, "o", "-"),
        ("D-LR", red, "x", "--"),
    ]:
        g = e[
            (e.experiment == exp) & (e.method == m) & ~e.band.isin(["nonzero", "all"])
        ]
        a.plot(
            g.band.astype(int),
            g.Y2,
            label=m,
            color=col,
            marker=marker,
            ls=ls,
            ms=8,
            lw=2.2,
        )
    a.set_title(title)
    a.set_xticks([0, 3, 5, 8, 10])
    a.set_ylim(0.38, 1.02)
    a.set_xlabel("额外注入误差 / mm")
    a.yaxis.set_major_formatter(PercentFormatter(1))
    a.grid(axis="y")
    a.legend(frameon=False, ncol=4, loc="lower left", fontsize=9)
export(
    fig,
    "first",
    "四种方法的首选稳定抬升率",
    "A 随机，B 几何评分，C-LR 名义训练，D-LR 混合扰动训练。右图 C 与 D 的五个点均重合。",
)
fig, axes = plt.subplots(1, 2, figsize=(12, 5.4))
r = read("TABLES/ranking.csv")
for a, exp, title in zip(axes, ["CV", "LOO"], ["构型分组", "整物体留出"]):
    t = r[(r.band == "nonzero") & (r.experiment == exp)]
    w = t.groupby(["method", "object_id"]).chosen_y.mean().unstack().T
    upper = t.groupby("object_id").upper_fixed.mean()
    for i, (series, color, m) in enumerate(
        [(w["C-LR"], blue, "C-LR"), (w["D-LR"], red, "D-LR"), (upper, teal, "事后上限")]
    ):
        h = np.arange(5) + (i - 1) * 0.22
        a.barh(h, series, height=0.21, label=m, color=color)
        for y, v in zip(h, series):
            a.text(v + 0.013, y, f"{v * 100:.0f}%", va="center", fontsize=9)
    a.set_yticks(range(5), ["汤罐", "芥末瓶", "包装盒", "苹果", "橙子"])
    a.invert_yaxis()
    a.set_xlim(0, 1.17)
    a.grid(axis="x")
    a.xaxis.set_major_formatter(PercentFormatter(1))
    a.set_title(title)
    a.legend(
        frameon=False,
        ncol=3,
        fontsize=9,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.23),
    )
export(
    fig,
    "ceiling",
    "包装盒有改进空间，但留出测试中两种模型选出了相同抓姿",
    "仅统计 3–10 mm。上限是在每个池内事后选择一个固定候选，未参与训练或选取。",
)
fig, axes = plt.subplots(1, 2, figsize=(12, 5.3))
v = read("TABLES/variant_summary.csv")
ci = read("TABLES/paired_ci.csv")
for a, exp, title in zip(axes, ["CV", "LOO"], ["构型分组", "整物体留出"]):
    for i, key in enumerate(
        ["primary", "screen", "angle_block", "one_per_id", "fixed_budget"]
    ):
        if i == 0:
            delta = ci[(ci.band == "nonzero") & (ci.experiment == exp)].delta.item()
        else:
            delta = v[
                (v.band == "nonzero")
                & (v.experiment == exp)
                & (v.variant == key)
                & (v.method == "D-LR")
            ].delta.item()
        x = delta * 100
        a.barh(i, x, height=0.55, color=teal if x >= 0 else red)
        a.text(
            x + 0.16 * (1 if x >= 0 else -1),
            i,
            f"{x:+.2f}",
            va="center",
            ha="left" if x >= 0 else "right",
            fontsize=10,
        )
    a.set_yticks(
        range(5), ["主对照", "旧筛查规则", "隔离方向", "每构型一次", "等预算多重复"]
    )
    a.axvline(0, color=ink, lw=0.8)
    a.set_xlim(-7, 9)
    a.invert_yaxis()
    a.set_title(title)
    a.set_xlabel("D − C / 百分点")
export(
    fig,
    "sensitivity",
    "扰动训练的收益随训练覆盖范围变化",
    "非零误差。最后两项各用 20 次预算分配的平均值。隔离方向同时减少了训练场景。",
)
