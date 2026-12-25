import pandas as pd
from pathlib import Path

b = Path("baseline")
t = pd.read_csv(b / "trials.csv")
a = pd.read_csv(b / "attempts.csv")
assert len(a) == 509 and len(t) == 99 and t.case.nunique() == 9
assert (
    t.set_index("uid")
    .first_plan.sort_index()
    .equals(a[a.planned].groupby("uid")["index"].min())
)
assert (
    t.set_index("uid")
    .first_success.sort_index()
    .equals(a[a.result == "PASS"].groupby("uid")["index"].min())
)
print(
    t.groupby(["group", "case"])[["first_plan", "first_success", "total_s"]]
    .mean()
    .groupby("group")
    .mean()
)
print(a.groupby(["group", "result"]).size())
print(
    a[a.result == "PASS"][
        [
            "travel_mm",
            "min_gap_mm",
            "max_end_error_mm",
            "max_end_hand_N",
            "min_end_table_N",
        ]
    ]
    .agg(["min", "max"])
    .to_string()
)
