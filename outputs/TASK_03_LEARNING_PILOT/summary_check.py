from dataset import *

q = read("ML_BASELINE_RESULTS.csv")
print(
    q.query("subset=='pooled'")[
        [
            "scope",
            "experiment",
            "model",
            "roc_auc",
            "pr_auc",
            "pr_auc_ap",
            "brier",
            "balanced_accuracy",
            "spearman",
            "valid_rho",
            "within_rho",
            "pair_acc",
            "top1",
            "random",
            "oracle",
        ]
    ]
    .round(3)
    .to_string(index=False)
)
print(
    q[
        (q.scope == "all")
        & (q.model != "M0")
        & q.subset.isin(["005", "006", "009", "013", "017"])
    ][
        [
            "experiment",
            "model",
            "subset",
            "roc_auc",
            "brier",
            "within_rho",
            "pair_acc",
            "top1",
            "random",
            "oracle",
        ]
    ]
    .round(3)
    .to_string(index=False)
)
