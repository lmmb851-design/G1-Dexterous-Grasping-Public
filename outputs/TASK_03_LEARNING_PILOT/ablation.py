"""Post-hoc representation diagnostic, no feature selection or parameter search."""

from learning import *

assert json.load(open("TABLES/ml_gate.json"))["passed"]
s = read(D / "trials.csv").query("executed==1")
X = read(D / "features.csv").set_index("candidate")
fold = read("TABLES/folds.csv").set_index("candidate")
rows = []
for exp in ["A", "B"]:
    for j in sorted(fold[exp].unique()):
        mask = s.candidate.map(fold[exp]).eq(j)
        a = s[~mask & s.explore]
        b = s[mask]
        weight = 1 / a.groupby("candidate").Y2.transform("size")
        weight /= weight.mean()
        for label, features in [
            ("cloud", X.iloc[:, :18]),
            ("pose_hand", X.iloc[:, 18:]),
            ("both", X),
        ]:
            lr = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=2000))
            lr.fit(
                features.loc[a.candidate],
                a.Y2,
                standardscaler__sample_weight=weight,
                logisticregression__sample_weight=weight,
            )
            q = b.groupby(["scene", "object_id", "candidate"]).Y2.mean().reset_index()
            xx = features.loc[q.candidate]
            pred = lr.predict_proba(xx.drop_duplicates())[:, 1]
            vals = xx.drop_duplicates().copy()
            vals["pred"] = pred
            q["pred"] = (
                xx.reset_index(drop=True)
                .merge(
                    vals.reset_index(drop=True),
                    on=list(xx.columns),
                    validate="many_to_one",
                )
                .pred.to_numpy()
            )
            tops = []
            for _, u in q.groupby(["scene", "object_id"]):
                if len(u) >= 2:
                    tops.append(u.loc[u.pred.eq(u.pred.max()), "Y2"].mean())
            y = b.Y2
            r = b.candidate.map(q.set_index("candidate").pred)
            rows.append(
                dict(
                    experiment=exp,
                    fold=j,
                    features=label,
                    auc=roc_auc_score(y, r) if y.nunique() > 1 else None,
                    brier=brier_score_loss(y, r),
                    top1=np.mean(tops),
                    groups=len(tops),
                )
            )
v = pd.DataFrame(rows)
v.to_csv("TABLES/ablation.csv", index=False)
print(v.groupby(["experiment", "features"])[["auc", "brier", "top1"]].mean())
