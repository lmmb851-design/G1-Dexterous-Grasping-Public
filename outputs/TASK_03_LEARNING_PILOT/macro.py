from freeze import *

v = read("ML_BASELINE_RESULTS.csv")
t = v[v.subset.str.startswith("fold_")]
t.groupby(["scope", "experiment", "model"])[
    [
        "roc_auc",
        "pr_auc",
        "pr_auc_ap",
        "brier",
        "balanced_accuracy",
        "spearman",
        "top1",
        "top_y3",
        "top_y4",
    ]
].mean().to_csv("TABLES/fold_macro.csv")
p = read("TABLES/predictions.csv")
p.groupby(["scope", "experiment", "object_id"])[["M0", "M1", "M2", "Y2"]].mean().to_csv(
    "TABLES/calibration.csv"
)
