"""Byte-size benchmark only, no sample generation."""

import numpy as np, csv, io, shutil, json
from pathlib import Path

S = Path("../TASK_01_FEASIBILITY")
data = []
for r in csv.DictReader(open("CASES.csv")):
    t = r["trial_id"]
    f = S / "DATASET" / "traces" / (t + ".npz")
    out = []
    with np.load(f) as raw:
        for dtype in ["float64", "float32"]:
            dst = io.BytesIO()
            np.savez_compressed(dst, **{n: raw[n].astype(dtype) for n in raw.files})
            out.append(dst.tell())
    data.append(
        [t, f.stat().st_size, *out, (Path("runs") / (t + ".npz")).stat().st_size]
    )
with open("TABLES/storage.csv", "w") as f:
    w = csv.writer(f)
    w.writerow(["id", "original", "zip64", "zip32", "signals"])
    w.writerows(data)
z = np.asarray([r[1:] for r in data])
result = dict(
    free_bytes=shutil.disk_usage(".").free,
    median=np.median(z, axis=0).tolist(),
    mean=z.mean(0).tolist(),
    total_scenario_bytes=(z[:, 1].mean() + z[:, 3].mean()) * 3000
    + 30000 * 8192
    + 3000 * 2048 * 3 * 4,
)
Path("evidence/storage.json").write_text(json.dumps(result, indent=2))
print(result)
