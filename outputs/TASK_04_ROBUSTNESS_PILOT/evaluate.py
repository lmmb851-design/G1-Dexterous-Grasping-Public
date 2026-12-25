"""Only called after predictions and one candidate for each policy have been saved."""

from common import *
from itertools import product
from scipy.stats import spearmanr
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    auc,
)

sel = read("TOP1_SELECTION.csv")
pred = read("TABLES/scores.csv")
s = read(D / "trials.csv")[
    [
        "trial_id",
        "object_id",
        "scene",
        "candidate",
        "mm",
        "executed",
        "Y2",
        "Y3",
        "Y4",
        "failure_reason",
        "review_class",
        "explore",
    ]
]
s = s.merge(
    read(D / "audit_only.csv")[["trial_id", "injection_mm", "total_xy_mm", "seed"]],
    on="trial_id",
    validate="1:1",
)
assert s[s.executed == 0].Y2.isna().all()
for y in ["Y2", "Y3", "Y4"]:
    s["first_" + y] = s[y].fillna(0).astype(int)


def lookup(v):
    return v.merge(
        s.rename(columns={"candidate": "choice"}),
        on=["object_id", "scene", "choice"],
        validate="many_to_many",
    )


p = lookup(sel)
assert len(p) == 3000 and not p.duplicated(["pool_key", "method", "mm"]).any()
assert (
    p.groupby(["pool_key", "mm"])[["injection_mm", "total_xy_mm"]]
    .nunique()
    .eq(1)
    .all()
    .all()
)
p.to_csv("PAIRED_RESULTS.csv", index=False)
z = pred.merge(s, on=["candidate", "object_id", "scene"])


def bands(v):
    yield "all", v
    yield "nonzero", v[v.mm != 0]
    for mm, q in v.groupby("mm"):
        yield str(mm), q


def summary(p, by):
    out = []
    for key, v in p.groupby(["experiment", "method", *by]):
        for band, g in bands(v):
            if len(g) == 0:
                continue
            row = dict(zip(["experiment", "method", *by], key))
            row.update(
                band=band,
                pools=g.pool_key.nunique(),
                conditions=len(g),
                executed=g.executed.sum(),
                rejected=sum(g.executed == 0),
                reject_rate=1 - g.executed.mean(),
            )
            for y in ["Y2", "Y3", "Y4"]:
                row[y + "_n"] = int(g["first_" + y].sum())
                row[y] = g["first_" + y].mean()
                row[y + "_executed"] = g[y].mean()
            out.append(row)
    return pd.DataFrame(out)


def pair_table(p):
    keys = ["experiment", "object_id", "scene", "pool_key", "mm"]
    v = p.pivot(
        index=keys,
        columns="method",
        values=["choice", "first_Y2", "executed", "first_Y3", "first_Y4"],
    )
    r = v.index.to_frame(index=False)
    for name, m in [("C", "C-LR"), ("D", "D-LR")]:
        for col in ["choice", "first_Y2", "executed", "first_Y3", "first_Y4"]:
            r[name + "_" + col] = v[col, m].to_numpy()
    r["same"] = r.C_choice == r.D_choice
    c = r.C_first_Y2.astype(int)
    d = r.D_first_Y2.astype(int)
    r["delta"] = d - c
    r["D_only"] = d > c
    r["C_only"] = c > d
    r["both_pass"] = c + d == 2
    r["both_fail"] = c + d == 0
    r["both_execute"] = r.C_executed + r.D_executed == 2
    assert r[r.same].delta.eq(0).all()
    return r


def mechanism(r):
    out = []
    for e, b in r.groupby("experiment"):
        for k in ["all", *sorted(b.object_id.unique())]:
            v = b if k == "all" else b[b.object_id == k]
            for band, f in bands(v):
                same = f.drop_duplicates("pool_key").same
                row = dict(
                    experiment=e,
                    object_id=k,
                    band=band,
                    pools=len(same),
                    same=sum(same),
                    different=sum(~same),
                    n=len(f),
                    delta=f.delta.mean(),
                    delta_diff=f[~f.same].delta.mean(),
                    joint_n=int(f.both_execute.sum()),
                    joint_delta=f[f.both_execute].delta.mean(),
                )
                for n in ["D_only", "C_only", "both_pass", "both_fail"]:
                    row[n] = int(f[n].sum())
                for y in ["Y2", "Y3", "Y4"]:
                    row["diff_" + y] = (f["D_first_" + y] - f["C_first_" + y]).mean()
                out.append(row)
    return pd.DataFrame(out)


def intervals(r):
    out = []
    rng = np.random.default_rng(404)
    for e, h in r.groupby("experiment"):
        for band, g in bands(h):
            x = g.groupby(["object_id", "scene"]).delta.mean().unstack().to_numpy()
            assert x.shape == (5, 5) and np.isfinite(x).all()
            t = x.mean(1)
            d = t[rng.integers(5, size=(20000, 5))].mean(1)
            # Keep each object's 5 scenes together for object draws; separately resample scenes stratified by object.
            v = x[
                np.arange(5)[None, :, None], rng.integers(5, size=(20000, 5, 5))
            ].mean((1, 2))
            signs = np.array(list(product([-1, 1], repeat=5)))
            test = np.mean(abs(signs @ t / 5) >= abs(t.mean()) - 1e-12)
            loo = (t.sum() - t) / 4
            out.append(
                dict(
                    experiment=e,
                    band=band,
                    delta=t.mean(),
                    object_low=np.quantile(d, 0.025),
                    object_high=np.quantile(d, 0.975),
                    scene_low=np.quantile(v, 0.025),
                    scene_high=np.quantile(v, 0.975),
                    sign_p=test,
                    loo_min=loo.min(),
                    loo_max=loo.max(),
                )
            )
    return pd.DataFrame(out)


def rank_table(z):
    out = []
    for key, v in z.groupby(
        ["experiment", "method", "pool_key", "object_id", "scene", "fold"]
    ):
        nominal = v[v.mm == 0].set_index("candidate").first_Y2
        for band, g in bands(v):
            q = g.groupby("candidate").agg(
                y=("first_Y2", "mean"),
                score=("score", "first"),
                chosen=("chosen", "first"),
            )
            top = q.loc[q.chosen == 1, "y"].item()
            x = q.score.values
            y = q.y.values
            d = nominal.loc[q.index].values
            i, j = np.where(y[:, None] > y[None, :])
            diff = x[i] - x[j]
            npos = y[d == 1]
            spread = np.ptp(npos) if len(npos) >= 2 else np.nan
            row = dict(
                zip(
                    ["experiment", "method", "pool_key", "object_id", "scene", "fold"],
                    key,
                )
            )
            row.update(
                band=band,
                n=len(y),
                has_signal=len(i) > 0,
                chosen_y=top,
                expected_random=y.mean(),
                upper_fixed=y.max(),
                upper_condition=g.groupby("mm").first_Y2.max().mean(),
                regret=y.max() - top,
                rho=spearmanr(x, y).statistic
                if np.ptp(x) > 0 and np.ptp(y) > 0
                else None,
                pairs=len(i),
                pair_acc=np.mean((diff > 0) + 0.5 * (diff == 0)) if len(diff) else None,
                nominal_positive=len(npos),
                positive_spread=spread,
                all_spread=np.ptp(y),
            )
            out.append(row)
    return pd.DataFrame(out)


def metrics(z):
    out = []
    for (e, m), q in z.groupby(["experiment", "method"]):
        for band, g in bands(q):
            for unit, level in [
                ("pooled", g),
                *g.groupby("object_id"),
                *[("fold_" + str(k), v) for k, v in g.groupby("fold")],
                *[
                    ("scene_" + str(k[0]) + "_" + str(k[1]), v)
                    for k, v in g.groupby(["object_id", "scene"])
                ],
            ]:
                t = level[level.executed == 1]
                x = t.score
                y = t.Y2
                ok = y.nunique() == 2
                if ok:
                    pr, rc, _ = precision_recall_curve(y, x)
                out.append(
                    dict(
                        experiment=e,
                        method=m,
                        band=band,
                        unit=unit,
                        n=len(t),
                        rejected=len(level) - len(t),
                        auc=roc_auc_score(y, x) if ok else None,
                        pr_auc=auc(rc, pr) if ok else None,
                        ap=average_precision_score(y, x) if ok else None,
                        brier=brier_score_loss(y, x)
                        if len(t) and m in ["C-LR", "D-LR"]
                        else None,
                    )
                )
    return pd.DataFrame(out)


def variants():
    q = lookup(read("TABLES/alternatives.csv"))
    out = []
    for (e, v, rep, m), a in q.groupby(["experiment", "variant", "rep", "method"]):
        b = p[(p.experiment == e) & (p.method == "C-LR")]
        if v in ["angle_block", "screen"]:
            b = q[(q.variant == v) & (q.experiment == e) & (q.method == "C-LR")]
        for k in ["all", *sorted(a.object_id.unique())]:
            c = a if k == "all" else a[a.object_id == k]
            ref = b if k == "all" else b[b.object_id == k]
            for band in ["nonzero", "0", "all"]:
                u = c if band == "all" else c[(c.mm > 0) == (band == "nonzero")]
                w = ref if band == "all" else ref[(ref.mm > 0) == (band == "nonzero")]
                out.append(
                    dict(
                        experiment=e,
                        variant=v,
                        rep=rep,
                        method=m,
                        object_id=k,
                        band=band,
                        n=len(u),
                        Y2=u.first_Y2.mean(),
                        ref_C=w.first_Y2.mean(),
                        delta=u.first_Y2.mean() - w.first_Y2.mean(),
                        rejected=len(u) - u.executed.sum(),
                    )
                )
    return pd.DataFrame(out)


if __name__ == "__main__":
    for name, by in [
        ("ROBUSTNESS_BY_ERROR", []),
        ("ROBUSTNESS_BY_OBJECT", ["object_id"]),
        ("TABLES/by_scene", ["object_id", "scene"]),
        ("TABLES/by_pool", ["pool_key"]),
    ]:
        output(summary(p, by), name + ".csv")
    r = pair_table(p)
    output(r, "SELECTION_DIFFERENCE.csv")
    m = mechanism(r)
    output(m, "TABLES/mechanism.csv")
    print(m[m.object_id == "all"].round(4).to_string(index=False), flush=True)
    ci = intervals(r)
    output(ci, "TABLES/paired_ci.csv")
    t = rank_table(z)
    output(t, "TABLES/ranking.csv")
    output(
        t.groupby(["experiment", "method", "band"])[
            [
                "rho",
                "pair_acc",
                "chosen_y",
                "expected_random",
                "upper_fixed",
                "upper_condition",
                "regret",
                "has_signal",
            ]
        ]
        .mean()
        .reset_index(),
        "TABLES/rank_summary.csv",
    )
    output(
        sel.groupby(["experiment", "method"])
        .inference_us.agg(["count", "median", "mean", "max"])
        .reset_index(),
        "TABLES/inference.csv",
    )
    output(variants(), "TABLES/variants.csv")
    u = metrics(z)
    output(u, "TABLES/prediction_metrics.csv")
    output(
        u[u.unit.str.startswith("fold_")]
        .groupby(["experiment", "method", "band"])[["auc", "pr_auc", "ap", "brier"]]
        .mean()
        .reset_index(),
        "TABLES/macro.csv",
    )
