"""Read-only verification of archived simulation tables; Python standard library."""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "outputs/G1_THESIS_FREEZE_20261221"
METHODS = dict(A="随机（期望）", B="几何规则", C="LR", D="PointNet",
               E="LR＋局部几何", F="PointNet＋局部几何", G="Utonia＋MLP", H="Utonia＋局部几何")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def verify_manifest(directory):
    lines = (directory / "SHA256SUMS").read_text().splitlines()
    require(lines, "校验清单为空")
    paths = set()
    for line in lines:
        expected, path = line.split(maxsplit=1)
        source = (directory / path.strip()).resolve()
        require(source.is_relative_to(directory.resolve()) and source not in paths,
                f"校验清单文件越界或重复：{path}")
        paths.add(source)
        digest = hashlib.sha256()
        with source.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                digest.update(chunk)
        require(digest.hexdigest() == expected, f"文件校验不一致：{path}")
    return len(paths)


def audit_r01():
    source = ARCHIVE / "G1_FORMAL_R01/R01_FINAL_TEST"
    labels = table(source / "MASTER_TEST_LABELS.csv")
    expected = {row["method"]: row for row in table(source / "FINAL_SUMMARY.csv")
                if row["object_id"] == "ALL"}
    grouped = defaultdict(list)
    for row in labels:
        grouped[row["scene"]].append(row)
    ids = set(grouped)
    require(len(ids) == 150 and len(labels) == 1050
            and all(len(a) == 7 and len({r["family"] for r in a}) == 7 for a in grouped.values()),
            "R01 摆位或候选数量异常")
    total_plan = sum(int(r["plan"]) for r in labels)
    scene_plan = sum(any(int(r["plan"]) for r in a) for a in grouped.values())
    eligible = {k: {r["family"]: r for r in a if r["plan"] == "1"}
                for k, a in grouped.items()}
    lift_oracle_by_scene = {k: max((int(r["qualified_lift"]) for r in a.values()), default=0)
                            for k, a in eligible.items()}
    place_oracle_by_scene = {k: max((int(r["place"]) for r in a.values()), default=0)
                             for k, a in eligible.items()}
    oracle_lift = sum(lift_oracle_by_scene.values())
    oracle_place = sum(place_oracle_by_scene.values())
    require((total_plan, scene_plan, oracle_lift, oracle_place) == (750, 149, 77, 60),
            "R01 候选级统计和理论上限不符")
    require(Counter(a[0]["object_id"] for a in grouped.values())
            == Counter({"001": 30, "012": 30, "016": 30, "025": 30, "036": 30}),
            "R01 逐物体摆位数异常")
    per_run = defaultdict(list)
    for r in table(source / "PER_SCENE.csv"):
        per_run[r["method"], r["seed"]].append(r)
    require({k[0] for k in per_run} == set(METHODS), "算法组不全")
    result = {}
    for method in METHODS:
        summaries = defaultdict(list)
        for (group, seed), rows in per_run.items():
            if group != method:
                continue
            require(len(rows) == 150 and {r["scene_id"] for r in rows} == ids,
                    f"{group}/{seed} 分母不一致")
            for r in rows:
                key = r["scene_id"]
                require(float(r["oracle_lift"]) == lift_oracle_by_scene[key]
                        and float(r["oracle_place"]) == place_oracle_by_scene[key],
                        f"{group}/{seed}/{key} 的摆位上限不一致")
                available = eligible[key]
                require(int(r["eligible"]) == len(available), f"{key} 的可执行候选数错误")
                selected = (list(available.values()) if method == "A" else
                            [available[r["picked"]]] if available else [])
                for metric, field in (("top1_lift", "qualified_lift"), ("top1_place", "place")):
                    value = mean(int(z[field]) for z in selected) if selected else 0.0
                    require(math.isclose(value, float(r[metric]), abs_tol=1e-12),
                            f"{group}/{seed}/{key} 的 {metric} 与原始执行标签不一致")
            for metric in ("rank", "top1_lift", "top1_place"):
                values = [float(r[metric]) for r in rows if r[metric] != ""]
                require(len(values) == (42 if metric == "rank" else 150),
                        f"{group}/{seed} 的 {metric} 分母错误")
                summaries[metric].append(mean(values))
        count = len(summaries["rank"])
        require(count == (5 if method in "DFGH" else 1) == int(expected[method]["seeds"]),
                f"{method} 的种子数不一致")
        result[method] = {}
        for metric, values in summaries.items():
            m = mean(values)
            require(math.isclose(m, float(expected[method][metric + "_mean"]), abs_tol=1e-12),
                    f"{method}/{metric} 均值与冻结表不一致")
            result[method][metric] = m
            if count > 1:
                sd = stdev(values)
                require(math.isclose(sd, float(expected[method][metric + "_sd"]), abs_tol=1e-12),
                        f"{method}/{metric} 标准差与冻结表不一致")
                result[method][metric + "_sd"] = sd
    return dict(scenes=len(ids), candidate_attempts=len(labels), planned_candidates=total_plan,
                scenes_with_plan=scene_plan, mixed_scenes=42, oracle_lift=oracle_lift,
                oracle_place=oracle_place, methods=result)


def audit_pair(path, item_key, mode_key, modes, metric, expected, filter_rows=None):
    rows = [r for r in table(path) if filter_rows is None or filter_rows(r)]
    by_mode = {mode: {} for mode in modes}
    for r in rows:
        mode, key = r[mode_key], r[item_key]
        require(mode in by_mode and key not in by_mode[mode], f"{path.name} 有重复或非法组")
        by_mode[mode][key] = int(r[metric])
    a, b = (by_mode[mode] for mode in modes)
    require(a.keys() == b.keys() and (len(a), sum(a.values()), sum(b.values())) == expected,
            f"{path.parent.name} 配对结果与冻结摘要不符")
    return dict(n=len(a), baseline=sum(a.values()), variant=sum(b.values()),
                gain=sum(b[k] > a[k] for k in a), loss=sum(b[k] < a[k] for k in a))


def report():
    supplement = ARCHIVE / "SUPPLEMENTAL"
    result = dict(manifest_files=verify_manifest(ARCHIVE) + verify_manifest(supplement),
                  r01=audit_r01())
    for k, n, a, b in [("34_GENERATOR_PAIRED", 24, 6, 17), ("35_YCB_UNSEEN", 50, 18, 21)]:
        result["hand_" + k[:2]] = audit_pair(
            ARCHIVE / f"TASK_HAND_{k}/PER_SCENE.csv", "scene", "pool",
            ("old", "expanded"), "lr_place", (n, a, b))
    source = supplement / "03_APPROACH_VALIDATION/PAIRED.csv"
    result["bottle_fallback"] = audit_pair(source, "scene", "group", ("A", "B"),
                                          "place", (24, 17, 21), lambda r: r["object_id"] == "021")
    result["can_regression"] = audit_pair(source, "scene", "group", ("A", "B"),
                                         "place", (10, 10, 10), lambda r: r["object_id"] == "002")
    waist = ARCHIVE / "G1_repro_20261219/outputs/TASK_33_FIXED_SHORT_ABLATION/SUMMARY.csv"
    rows = {r["method"]: r for r in table(waist) if r["object_id"] == "all" and r["band"] == "hard"}
    order = ("fixed", "waist", "fixed_short", "waist_short")
    counts = [int(rows[k]["place"]) for k in order]
    require(counts == [0, 2, 0, 17] and all(int(rows[k]["n"]) == 24 for k in order),
            "腰臂消融归档统计不符")
    result["waist_hard"] = dict(n=24, methods=order, successes=counts)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="输出可重用的 JSON 结果")
    args = parser.parse_args()
    try:
        r = report()
    except (OSError, ValueError, KeyError) as e:
        parser.exit(1, f"FAIL: {e}\n")
    if args.json:
        print(json.dumps(r, ensure_ascii=False, indent=2))
        return
    print(f"PASS：{r['manifest_files']} 个归档文件通过 SHA-256 检查")
    print("PASS：R01 150 摆位／1050 候选，8 组首选指标与冻结表一致")
    print("| 方法 | 稳抬排序 | 首选稳抬 | 完整取放 |")
    print("|---|---:|---:|---:|")
    for key, item in r["r01"]["methods"].items():
        print(f"| {METHODS[key]} | {item['rank']:.1%} | {item['top1_lift']:.1%} | {item['top1_place']:.1%} |")
    for key, name in (("hand_34", "多手型·已知物体新摆位"), ("hand_35", "多手型·未见物体"),
                      ("bottle_fallback", "瓶子备用进手"), ("can_regression", "罐子回归")):
        p = r[key]
        print(f"PASS：{name} {p['baseline']}/{p['n']} → {p['variant']}/{p['n']}")
    print("PASS：困难摆位四组腰臂消融 0/24、2/24、0/24、17/24")
    print("统计复核不等于重新训练或运行物理仿真。")


if __name__ == "__main__":
    main()
