from style import *
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter


def save(f, name, headline, sub):
    f.suptitle(headline, ha="left", x=0.055, y=0.98, fontsize=19, fontweight="bold")
    f.text(0.055, 0.895, sub, color=gray, fontsize=11)
    f.tight_layout(rect=(0.035, 0.04, 0.985, 0.84), w_pad=3)
    f.savefig("FIGURES/" + name + ".png", dpi=160)
    plt.close(f)


def physics():
    d = read("BEFORE_AFTER.csv").query("split=='test'")
    fig, ax = plt.subplots(1, 3, figsize=(14, 5))
    for j, (c, t) in enumerate(
        [
            ("depth_mm_max", "峰值穿入 / mm"),
            ("max100_N", "100 ms 窗口最大法向和 / N"),
            ("Y2", "各物体稳定抬升率"),
        ]
    ):
        a = ax[j]
        p = d.pivot(index="trial_id", columns="mode", values=c)
        if j < 2:
            for v in p.values:
                a.plot(
                    [0, 1], v, color=teal if v[0] >= v[1] else red, alpha=0.26, lw=0.9
                )
            a.plot([0, 1], p.median(), color=ink, lw=3, marker="o", ms=8)
            for i, v in enumerate(p.median()):
                a.text(
                    i + (-0.05 if not i else 0.05),
                    v,
                    f"{v:.2f}",
                    ha="right" if not i else "left",
                    weight="bold",
                )
            a.set(
                xticks=[0, 1],
                xticklabels=["F0 原始", "F1 限矩"],
                xlim=(-0.35, 1.35),
                ylim=(0, p.max().max() * 1.1),
            )
        else:
            v = d.groupby(["object_id", "mode"]).Y2.mean().unstack()
            x = np.arange(5)
            for i, m in enumerate(["F0", "F1"]):
                a.bar(
                    x + (i - 0.5) * 0.38,
                    v[m],
                    width=0.36,
                    label=m,
                    color=[gray, teal][i],
                )
            a.set(xticks=x, xticklabels=[names[k] for k in v.index], ylim=(0, 1.25), yticks=[0,.25,.5,.75,1])
            a.legend(ncol=2, frameon=False)
            a.yaxis.set_major_formatter(PercentFormatter(1))
        a.grid(axis="y")
        a.set_title(t)
    save(
        fig,
        "pairs",
        "限矩降低穿入与持续夹持力，抬升结果因物体而异",
        "独立复验 80 例，每类 16 例。细线连接同一试次，绿色表示下降，红色表示上升，粗线为中位数。",
    )


def results():
    d = read("ML_BASELINE_RESULTS.csv")
    q = read("TABLES/fold_macro.csv").query("scope == 'transfer'")
    f, axs = plt.subplots(1, 3, figsize=(14, 5))
    for j, (c, title) in enumerate(
        [
            ("roc_auc", "五折平均 ROC-AUC"),
            ("brier", "Brier 分数（低为佳）"),
            ("top1", "同场景 Top-1 抬升率"),
        ]
    ):
        a = axs[j]
        for i, m in enumerate(["M0", "M1", "M2"]):
            b = q[q.model == m].sort_values("experiment")
            x = np.array([0, 1]) + (i - 1) * 0.25
            a.bar(
                x,
                b[c],
                0.22,
                label=["常数", "逻辑回归", "随机森林"][i],
                color=[gray, teal, blue][i],
            )
            for xx, v in zip(x, b[c]):
                a.text(xx, v + 0.014, f"{v:.2f}", ha="center", fontsize=9)
        a.set(
            xticks=[0, 1],
            xticklabels=["构型分组", "留出物体"],
            ylim=(0, 1.13 if c != "brier" else max(0.55, q.brier.max() + 0.12)),
        )
        a.grid(axis="y")
        a.set_title(title)
        if j == 2:
            a.yaxis.set_major_formatter(PercentFormatter(1))
    axs[0].legend(loc="upper center", frameon=False, ncol=3, fontsize=8)
    save(
        f,
        "baseline",
        "预测与选择效果   ·   筛查训练，全部可执行记录测试",
        "同候选重复不跨折。两种划分的 Top-1 候选池大小不同，比较时以各自的常数基线为准。",
    )
    q = d[(d.scope == "transfer") & d.subset.isin(names)]
    f, axs = plt.subplots(1, 2, figsize=(12, 5))
    for e, a in zip("AB", axs):
        for i, m in enumerate(["M1", "M2"]):
            w = q[(q.model == m) & (q.experiment == e)].sort_values("subset")
            a.barh(
                np.arange(5) + (i - 0.5) * 0.36,
                w.gain * 100,
                height=0.335,
                color=[teal, blue][i],
                label=["逻辑回归", "随机森林"][i],
            )
        a.set(
            yticks=np.arange(5),
            yticklabels=[names[k] for k in w.subset],
            xlabel="比同场景随机选择高出的百分点",
        )
        a.set_title("构型分组" if e == "A" else "留出物体")
        a.axvline(0, color=ink, lw=0.8)
        a.grid(axis="x")
        a.legend(frameon=False, fontsize=9)
    save(
        f,
        "selection",
        "同物体内部的抓姿选择收益",
        "每个场景与测试折至少两个可比较构型。筛查训练，恢复所有执行记录测试，负值表示未超过随机选择。",
    )


if __name__ == "__main__":
    physics()
    if Path("ML_BASELINE_RESULTS.csv").exists():
        results()
