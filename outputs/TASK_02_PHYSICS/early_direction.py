"""Optional low-concurrency head start while replaying original traces."""

from experiment import *

if __name__ == "__main__":
    import time as wall

    dest = Path("runs/direction.jsonl")
    subset = jobs("direction")[:260]
    for k in meta:
        model(k)
    tm = perf_counter()
    with mp.Pool(4) as pool, dest.open("x") as out:
        for i, r in enumerate(pool.imap_unordered(task, subset), 1):
            print(json.dumps(r, allow_nan=False), file=out, flush=True)
            if i % 20 == 0:
                print(i, round(perf_counter() - tm, 2), flush=True)
        pool.close()
        pool.join()
