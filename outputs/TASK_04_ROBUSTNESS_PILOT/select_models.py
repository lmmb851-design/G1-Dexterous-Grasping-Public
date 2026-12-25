from common import *
from time import perf_counter_ns
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import importlib.util

os.chdir("source")
spec = importlib.util.spec_from_file_location("policy", Path("policy.py"))
policy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(policy)
os.chdir(root)
cfg = json.load(open("MODEL_CONFIG.json"))
X = read(D / "features.csv").set_index("candidate")
assert list(X) == cfg["feature_names"] and X.shape == (500, 39)
split = read("DATA_SPLIT.csv").set_index("candidate")
cand = read(D / "candidates.csv").set_index("candidate")
raw = read(D / "trials.csv")[
    ["candidate", "executed", "mm", "Y2", "review_class", "explore"]
]
plan = raw[raw.mm == 0].set_index("candidate").executed
assert plan.loc[split.index].eq(split.pool).all()
trainlog = []
params = []
scores = []
selected = []
changes = []
memos = {}


def keyint(x):
    return int(digest(x)[:16], 16)


def fit(ids, y, key, kind, method, counts, attempts, run):
    ids = list(ids)
    assert len(ids) == len(set(ids)) and len(ids) == len(y)
    scaler = StandardScaler()
    t = perf_counter_ns()
    x = scaler.fit_transform(X.loc[ids].to_numpy())
    lr = LogisticRegression(
        C=cfg["C"], solver=cfg["solver"], max_iter=cfg["max_iter"], tol=cfg["tol"]
    )
    # Equivalent Bernoulli likelihood with soft success targets. Total weight exactly len(ids).
    lr.fit(
        np.repeat(x, 2, axis=0),
        np.tile([0, 1], len(ids)),
        sample_weight=np.column_stack((1 - y, y)).ravel(),
    )
    elapsed = (perf_counter_ns() - t) / 1e6
    mid = f"{key}:{kind}:{method}:{run}"
    trainlog.append(
        dict(
            model_id=mid,
            split_key=key,
            variant=kind,
            rep=run,
            method=method,
            ids=len(ids),
            id_hash=digest("|".join(ids)),
            scaler_hash=digest(
                scaler.mean_.tobytes().hex() + scaler.scale_.tobytes().hex()
            ),
            requested_rows=attempts,
            simulations=int(counts.sum()),
            simulated_s=int(13 * counts.sum()),
            rejected=attempts - int(counts.sum()),
            fit_ms=elapsed,
            train_positive_mean=y.mean(),
        )
    )
    if kind in ["primary", "screen", "angle_block", "trusted_only"]:
        params.append(
            dict(
                model_id=mid,
                ids=ids,
                mean=scaler.mean_.tolist(),
                scale=scaler.scale_.tolist(),
                coef=lr.coef_[0].tolist(),
                intercept=lr.intercept_[0],
                targets=y.tolist(),
                counts=counts.tolist(),
            )
        )
    return scaler, lr, mid


def build(idx, key, kind, run=0):
    x = raw[raw.candidate.isin(idx)]
    x = x[x.executed == 1]
    if kind == "trusted_only":
        x = x[x.review_class == "B"].sort_values("candidate")
        return {
            "B-only": fit(
                x.candidate,
                x.Y2.values,
                key,
                kind,
                "B-only",
                np.ones(len(x), int),
                len(x),
                0,
            )
        }
    if kind == "screen":
        x = x[x.explore]
    p = (
        x.pivot(index="candidate", columns="mm", values="Y2")
        .reindex(columns=cfg["mm"])
        .dropna(subset=[0])
    )
    ids = p.index
    assert set(ids) <= set(idx)
    v = p.values
    n = len(p)
    out = {}
    if kind not in ["one_per_id", "fixed_budget"]:
        out["C-LR"] = fit(ids, v[:, 0], key, kind, "C-LR", np.ones(n, int), n, run)
    count = np.isfinite(v).sum(axis=1)
    y = np.nanmean(v, axis=1)
    attempts = 5 * n
    if kind in ["one_per_id", "fixed_budget"]:
        rng = np.random.default_rng(cfg["cost_seed"] + run + keyint(key + kind))
        if kind == "one_per_id":
            order = rng.random((n, 4)).argsort(axis=1) + 1
            order = np.c_[order, np.zeros(n, int)]
            good = np.isfinite(v[np.arange(n)[:, None], order])
            first = good.argmax(1)
            y = v[np.arange(n), order[np.arange(n), first]]
            count = np.ones(n, int)
            attempts = int(sum(first + 1))
        else:
            order = rng.permutation(n)
            q = v[order]
            last = np.flatnonzero(np.isfinite(q))[n - 1]
            attempts = last + 1
            q = np.ascontiguousarray(q)
            q.flat[last + 1 :] = np.nan
            q = q[: last // 5 + 1]
            ids = ids[order[: len(q)]]
            y = np.nanmean(q, axis=1)
            count = np.isfinite(q).sum(axis=1)
        assert sum(count) == n
    out["D-LR"] = fit(ids, y, key, kind, "D-LR", count, attempts, run)
    return out


def timed(fn, n):
    times = []
    for _ in range(n):
        a = perf_counter_ns()
        vals = fn()
        pick = int(np.argmax(vals))
        times.append((perf_counter_ns() - a) / 1000)
    return vals, pick, float(np.median(times[1:] if n > 1 else times))


def choose(exp, fold, obj, j, ix, models, variant, run=0):
    ix = sorted(ix, key=lambda u: (cand.loc[u, "angle"], u))
    key = f"{exp}_{fold}_{obj}_{j}"
    a = cand.loc[ix, "angle"].to_list()
    xt = X.loc[ix].to_numpy()
    head = dict(
        experiment=exp,
        fold=str(fold),
        object_id=obj,
        scene=j,
        pool_key=key,
        n_pool=len(ix),
        pool_hash=digest("|".join(ix)),
        variant=variant,
        rep=run,
    )

    def add(m, mid, y, best, us):
        selected.append(
            dict(
                **head,
                method=m,
                model_id=mid,
                choice=ix[best],
                score=float(y[best]),
                inference_us=us,
            )
        )
        if variant == "primary":
            scores.extend(
                [
                    dict(
                        **head,
                        method=m,
                        candidate=u,
                        score=float(val),
                        chosen=int(u == ix[best]),
                    )
                    for u, val in zip(ix, y)
                ]
            )

    if variant == "primary":
        rng = np.random.default_rng(keyint("404|" + key))
        t = perf_counter_ns()
        i = int(rng.permutation(len(ix))[0])
        dt = (perf_counter_ns() - t) / 1000
        add("A", "random", np.full(len(ix), 1 / len(ix)), i, dt)
        with np.load(D / cand.loc[ix[0], "observation"]) as z:
            x, y, h = z["center"]
            diam = np.ptp(z["cloud"][:, :2], axis=0).mean()
        obs = dict(x=x, y=y, center_z=h, diameter=diam)
        policy.P["angles"] = a

        def geom():
            values = {r["angle"]: r["score"] for r in policy.order(obs, None)[1]}
            return np.array([values[i] for i in a])

        add("B", "geometry", *timed(geom, 12))
    for method, (sc, lr, mid) in models.items():
        add(
            method,
            mid,
            *timed(
                lambda: lr.predict_proba(sc.transform(xt))[:, 1],
                12 if variant == "primary" else 1,
            ),
        )


def main():
    for exp, field in [("CV", "cv_fold"), ("LOO", "loo_fold")]:
        for fold in sorted(split[field].unique()):
            t = split[field] == fold
            te = split[t & split.pool.eq(1)]
            tr = split[~t & split.pool.eq(1)]
            assert set(tr.index).isdisjoint(te.index)
            if exp == "LOO":
                assert set(te.object_id).isdisjoint(tr.object_id)
            key = f"{exp}_{fold}"
            for variant in cfg["variants"]:
                variant = variant.split()[0]
                for run in range(
                    20 if variant in ["one_per_id", "fixed_budget"] else 1
                ):
                    groups = (
                        te.groupby("scene")
                        if variant == "angle_block"
                        else [("all", te)]
                    )
                    for j, b in groups:
                        idx = tr.index if j == "all" else tr.index[tr.scene != j]
                        mods = build(
                            idx, key if j == "all" else key + "_" + str(j), variant, run
                        )
                        for (obj, scene), pool in b.groupby(["object_id", "scene"]):
                            choose(
                                exp, fold, obj, scene, pool.index, mods, variant, run
                            )
            print(key, len(tr), len(te), flush=True)
    p = pd.DataFrame(selected)
    primary = p[p.variant == "primary"]
    assert (
        len(primary) == 600
        and primary.groupby("pool_key").pool_hash.nunique().eq(1).all()
    )
    primary.to_csv("TOP1_SELECTION.csv", index=False)
    p[p.variant != "primary"].to_csv("TABLES/alternatives.csv", index=False)
    output(scores, "TABLES/scores.csv")
    output(trainlog, "TABLES/training.csv")
    save(params, "TABLES/fits.json")
    for u in ["primary", "screen", "angle_block"]:
        d = pd.DataFrame(trainlog).query("variant==@u").groupby("split_key")
        assert d.id_hash.nunique().eq(1).all() and d.scaler_hash.nunique().eq(1).all()


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
