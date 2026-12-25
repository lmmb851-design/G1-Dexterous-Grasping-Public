"""Within-scene rank evaluation with candidate-locked folds."""

from dataset import *
from sklearn.metrics import (
    precision_recall_curve,
    auc,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    balanced_accuracy_score,
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from scipy.stats import spearmanr

models = ["M0", "M1", "M2"]


def folds(refs):
    refs = refs[["candidate", "object_id", "scene"]].copy()
    rng = np.random.default_rng(308)
    for _, v in refs.groupby(["object_id", "scene"]):
        refs.loc[v.index, "A"] = rng.permutation(np.arange(len(v)) % 5)
    refs["A"] = refs.A.astype(int)
    refs["B"] = refs.object_id
    refs.to_csv("TABLES/folds.csv", index=False)
    return refs.set_index("candidate")


def predict(train, X, test):
    xt = X.loc[train.candidate]
    y = train.Y2.astype(int)
    xv = X.loc[test.candidate.unique()]
    out = test[
        ["candidate", "trial_id", "object_id", "scene", "Y2", "Y3", "Y4", "explore"]
    ].copy()
    out["M0"] = y.mean()
    assert y.nunique() == 2
    # Equal total sample weight per candidate to avoid over-representing easy plans.
    wt = 1 / train.groupby("candidate").Y2.transform("size")
    wt = wt / wt.mean()
    lr = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=2000))
    lr.fit(
        xt, y, standardscaler__sample_weight=wt, logisticregression__sample_weight=wt
    )
    out["M1"] = out.candidate.map(pd.Series(lr.predict_proba(xv)[:, 1], index=xv.index))
    rf = RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=8,
        max_features="sqrt",
        random_state=308,
        n_jobs=1,
    )
    rf.fit(xt, y, sample_weight=wt)
    out["M2"] = out.candidate.map(pd.Series(rf.predict_proba(xv)[:, 1], index=xv.index))
    return out


def infer(s, X, ref):
    out = []
    for exp in ["A", "B"]:
        for fold in sorted(ref[exp].unique()):
            test = s.candidate.map(ref[exp]).eq(fold)
            a = s[~test]
            b = s[test]
            assert not set(a.candidate) & set(b.candidate)
            if exp == "B":
                assert not set(a.object_id) & set(b.object_id)
            for role in ["screen", "all"]:
                train = a[a.explore] if role == "screen" else a
                pred = predict(train, X, b)
                pred["experiment"] = exp
                pred["fold"] = str(fold)
                pred["train_n"] = len(train)
                pred["train_ids"] = train.candidate.nunique()
                if role == "screen":
                    out.append(pred.assign(scope="transfer"))
                    pred = pred[pred.explore]
                out.append(pred.assign(scope=role))
    return pd.concat(out, ignore_index=True)


def rho(x, y):
    return (
        spearmanr(x, y).statistic
        if len(np.unique(x)) > 1 and len(np.unique(y)) > 1
        else np.nan
    )


def ranks(d):
    rows = []
    for keys, v in d.groupby(["scope", "experiment", "fold", "object_id", "scene"]):
        q = v.groupby("candidate").agg(
            dict(Y2="mean", Y3="mean", Y4="mean", **{m: "first" for m in models})
        )
        if len(q) < 2:
            continue
        for m in models:
            top = q[q[m] == q[m].max()]
            i, j = np.where(q.Y2.values[:, None] > q.Y2.values[None, :])
            diff = q[m].values[i] - q[m].values[j]
            rows.append(
                dict(
                    zip(["scope", "experiment", "fold", "object_id", "scene"], keys),
                    model=m,
                    n=len(q),
                    choices=len(top),
                    top_ids="|".join(top.index),
                    top1=top.Y2.mean(),
                    top_y3=top.Y3.mean(),
                    top_y4=top.Y4.mean(),
                    random=q.Y2.mean(),
                    best=q.Y2.max(),
                    regret=q.Y2.max() - top.Y2.mean(),
                    rho=rho(q.Y2, q[m]),
                    pairs=len(i),
                    pair_acc=np.mean((diff > 0) + 0.5 * (diff == 0))
                    if len(i)
                    else np.nan,
                )
            )
    return pd.DataFrame(rows)


def evaluate(d, r):
    rows = []
    for (scope, exp), v in d.groupby(["scope", "experiment"]):
        z = r[(r.scope == scope) & (r.experiment == exp)]
        for key, u in [
            ("pooled", v),
            *v.groupby("object_id"),
            *[(f"fold_{j}", x) for j, x in v.groupby("fold")],
        ]:
            if key == "pooled":
                w = z
            elif key.startswith("fold_"):
                w = z[z.fold == key[5:]]
            else:
                w = z[z.object_id == key]
            for m in models:
                t = w[w.model == m]
                y = u.Y2
                pred = u[m]
                ok = y.nunique() == 2
                q = u.groupby("candidate").agg({"Y2": "mean", m: "first"})
                if ok:
                    precision, recall, _ = precision_recall_curve(y, pred)
                row = dict(
                    scope=scope,
                    experiment=exp,
                    subset=key,
                    model=m,
                    n=len(u),
                    n_ids=len(q),
                    positive_rate=y.mean(),
                    roc_auc=roc_auc_score(y, pred) if ok else None,
                    pr_auc=auc(recall, precision) if ok else None,
                    pr_auc_ap=average_precision_score(y, pred) if ok else None,
                    brier=brier_score_loss(y, pred),
                    balanced_accuracy=balanced_accuracy_score(y, pred >= 0.5)
                    if ok
                    else None,
                    spearman=rho(q.Y2, q[m]),
                    rank_groups=len(t),
                    informative=sum(t.pairs > 0),
                    valid_rho=t.rho.count(),
                    within_rho=t.rho.mean(),
                    pair_acc=t.pair_acc.mean(),
                    top1=t.top1.mean(),
                    random=t.random.mean(),
                    oracle=t.best.mean(),
                    gain=(t.top1 - t.random).mean(),
                    top_y3=t.top_y3.mean(),
                    top_y4=t.top_y4.mean(),
                )
                rows.append(row)
    return pd.DataFrame(rows)


def main():
    assert json.loads(Path("TABLES/ml_gate.json").read_text())["passed"]
    X = read(D / "features.csv").set_index("candidate")
    ref = folds(read(D / "candidates.csv"))
    s = read(D / "trials.csv").query("executed==1")
    p = infer(s, X, ref)
    p.to_csv("TABLES/predictions.csv", index=False)
    r = ranks(p)
    r.to_csv("TABLES/ranking.csv", index=False)
    b = evaluate(p, r)
    b.to_csv("ML_BASELINE_RESULTS.csv", index=False)
    print(b[b.subset == "pooled"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
