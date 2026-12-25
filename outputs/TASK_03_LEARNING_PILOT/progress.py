import json, collections

a = {r["trial_id"]: r for r in map(json.loads, open("runs/sample.jsonl"))}
v = list(map(json.loads, open("runs/numeric.jsonl")))
for k in sorted({r["object_id"] for r in a.values()}):
    b = [r for r in a.values() if r["object_id"] == k]
    print(
        k,
        len(b),
        {
            n: sum(r.get(n, 0) for r in b)
            for n in ("executed", "Y2", "self_pre", "long5", "deep_pre")
        },
        collections.Counter(
            r["failure_reason"] for r in b if not r["executed"]
        ).most_common(3),
    )
    for g in ["P1", "P2"]:
        sel = [
            r
            for r in v
            if r["object_id"] == k
            and r["group"] == g
            and r["executed"]
            and r["trial_id"] in a
        ]
        if sel:
            print(g, len(sel), sum(r["Y2"] != a[r["trial_id"]]["Y2"] for r in sel))
