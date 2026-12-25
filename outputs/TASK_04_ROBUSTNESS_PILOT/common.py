import numpy as np, pandas as pd, hashlib, json, sys, os
from pathlib import Path

root = Path.cwd()
U = Path("../TASK_03_LEARNING_PILOT").resolve()
D = U / "CANDIDATE_DATASET"
sys.path.append(str(U))


def read(p):
    return pd.read_csv(
        p,
        dtype={
            k: str for k in ["object_id", "fold", "loo_fold", "B", "subset", "unit"]
        },
        float_precision="round_trip",
    )


def digest(x):
    return hashlib.sha256(x.encode()).hexdigest()


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(x, p):
    Path(p).write_text(json.dumps(x, indent=2, ensure_ascii=False))


def output(x, p):
    pd.DataFrame(x).to_csv(p, index=False)
