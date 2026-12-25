from common import *

f = read(U / "TABLES/folds.csv").rename(columns={"A": "cv_fold", "B": "loo_fold"})
assert len(f) == 500 and f.candidate.is_unique
pool = read("TABLES/nominal_plan.csv")
f = f.merge(pool[["candidate", "pool", "reason"]], on="candidate", validate="1:1")
f["scene_key"] = f.object_id + "_" + f.scene.astype(str)
assert f.groupby(["scene_key", "cv_fold"]).size().eq(4).all()
assert f.groupby(["scene_key", "cv_fold"]).pool.sum().min() >= 2
assert f.loo_fold.eq(f.object_id).all()
f.to_csv("DATA_SPLIT.csv", index=False)
cfg = dict(
    experiments=["CV", "LOO"],
    methods=["A", "B", "C-LR", "D-LR"],
    feature_names=read(D / "features.csv").columns[1:].tolist(),
    model="logistic regression",
    solver="lbfgs",
    penalty="L2",
    C=1.0,
    tol=0.0001,
    max_iter=2000,
    scaling="one per candidate, training only, StandardScaler",
    F="F1",
    label="Y2",
    primary="all executed outcomes of nominally plannable training candidates",
    C_train="nominal",
    D_train="mean over available executed 0,3,5,8,10 mm rows. If no executable nonzero rows, nominal only.",
    weight="one per candidate; sum weights = training candidate count",
    pool="nominal plan only, set prior to looking up perturbation outcomes",
    infer="Precomputed features. Per-pool scoring and argmax, including scaling for LR. Median of 11 warmed timings; B prepares diameter once per scene.",
    random="PCG64 keyed SHA256 of 404|pool_key; one draw per pool fixed across errors",
    tie="smaller azimuth then candidate ID",
    geometry="archived policy, observed center and mean XY span as estimated diameter, continuous azimuth, original static boxes",
    paired="same vector for every method and every candidate within scene and error bin. Reuse existing rows. No retries.",
    mm=[0, 3, 5, 8, 10],
    primary_statistic="nonzero equal weight per amplitude / pool / object, planning rejection counts as no task success but physical labels missing",
    uncertainty="paired object block bootstrap 20000 resamples, seed 404, all folds and directions kept together; scene block within object as sensitivity; exact object sign flips",
    variants=[
        "primary",
        "screen",
        "angle_block",
        "trusted_only",
        "one_per_id x20",
        "fixed_budget x20",
    ],
    cost_seed=40400,
    repetitions=20,
    rule="one_per_id: one uniformly chosen executable nonzero per ID with pre-plan fallback to zero. fixed_budget: permute nominally feasible training IDs, acquire up to 5 executed rows per ID until primary C dynamics budget spent. C always unchanged.",
    angle_block="remove training candidates of same scene index from all objects; no shared nominal scene or injected nonzero directions",
    trusted_only="diagnostic only: 86 B-class rows, not a matched C/D experiment",
)
save(cfg, "MODEL_CONFIG.json")
