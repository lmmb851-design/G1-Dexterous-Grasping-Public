"""Aggregate complete paired validation results by scene, object and difficulty."""
import argparse
import collections
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def pair_rows(rows):
    pairs = collections.defaultdict(dict)
    for row in rows:
        key = (row['object_id'], row['scene'], row['family'])
        assert row['method'] not in pairs[key]
        pairs[key][row['method']] = row
    result = []
    for key, methods in pairs.items():
        assert set(methods) == {'fixed', 'feedback'}
        a, b = methods['fixed'], methods['feedback']
        assert a['plan'] == b['plan'] and a['lift'] == b['lift'] and a['band'] == b['band'], key
        result.append((a, b))
    return result


def summarize(pairs, name):
    a = [x[0] for x in pairs]
    b = [x[1] for x in pairs]
    held = [x for x in pairs if x[0]['lift'] == '1']
    old_toppled = [x for x in held if x[0]['topple_after_lift'] == '1']
    new_toppled = [x for x in held if x[1]['topple_after_lift'] == '1']
    return dict(group=name, scenes=len({(r['object_id'], r['scene']) for r in a}), pairs=len(pairs),
                shared_plan=sum(int(r['plan']) for r in a), shared_lift=len(held),
                fixed_place=sum(int(r['place']) for r in a), feedback_place=sum(int(r['place']) for r in b),
                fixed_upright=sum(int(r['upright_place']) for r in a), feedback_upright=sum(int(r['upright_place']) for r in b),
                fixed_upright_among_lift=sum(int(x['upright_place']) for x, _ in held),
                feedback_upright_among_lift=sum(int(y['upright_place']) for _, y in held),
                feedback_only_upright=sum(x['upright_place'] == '0' and y['upright_place'] == '1' for x, y in pairs),
                fixed_only_upright=sum(x['upright_place'] == '1' and y['upright_place'] == '0' for x, y in pairs),
                fixed_topple_after_lift=len(old_toppled), feedback_topple_after_lift=len(new_toppled),
                baseline_topple_recovered_upright=sum(y['upright_place'] == '1' for _, y in old_toppled),
                baseline_topple_no_topple_but_failed=sum(y['topple_after_lift'] == '0' and y['upright_place'] == '0' for _, y in old_toppled),
                baseline_topple_still_toppled=sum(y['topple_after_lift'] == '1' for _, y in old_toppled),
                newly_toppled=sum(x['topple_after_lift'] == '0' for x, _ in new_toppled),
                feedback_gated_hold=sum(y['release_allowed'] == '0' for _, y in held),
                feedback_release_but_failed_upright=sum(y['release_allowed'] == '1' and y['upright_place'] == '0' for _, y in held))


def bootstrap_scene(pairs):
    groups = collections.defaultdict(list)
    scenes = collections.defaultdict(list)
    for a, b in pairs:
        scenes[a['object_id'], a['band'], a['scene']].append(int(b['upright_place']) - int(a['upright_place']))
    for (obj, band, _), diff in scenes.items():
        groups[obj, band].append(np.mean(diff))
    rng = np.random.default_rng(541222)
    n = 10000
    draws = np.zeros(n)
    count = 0
    for values in groups.values():
        values = np.asarray(values)
        count += len(values)
        draws += values[rng.integers(0, len(values), size=(n, len(values)))].sum(axis=1)
    return [100 * float(x) for x in np.quantile(draws / count, [.025, .975])]


def end_phase_diagnostic(pairs, directory):
    """Descriptive terminal checks, independent of earlier cumulative Y3/Y4."""
    details = []
    aggregate = {}
    traces = directory / 'traces'
    if not traces.is_dir():
        return None
    for method, i in (('fixed', 0), ('feedback', 1)):
        counts = collections.Counter()
        before_release = []
        for pair in pairs:
            row = pair[i]
            if row['lift'] != '1':
                continue
            path = traces / f"{row['object_id']}_{row['scene']}_{row['family']}_{method}.npz"
            with np.load(path, allow_pickle=False) as z:
                q = z['object_and_wrist'][5600:, :7]
                contact = z['contacts'][5600:]
            rotation = Rotation.from_quat(q[:, [4, 5, 6, 3]]).as_matrix()
            tilt = float(np.degrees(np.arccos(np.clip(rotation[:, 2, 2], -1, 1))).max())
            drift = float(np.linalg.norm(q[:, :3] - q[-1, :3], axis=1).max() * 1000)
            angle = float(np.degrees(2 * np.arccos(np.clip(np.abs(q[:, 3:7] @ q[-1, 3:7]), 0, 1))).max())
            table = float(contact[:, 0].min())
            hand = float(contact[:, 1:7].sum(1).max())
            upright = tilt <= 5
            supported = upright and drift <= 2 and angle <= 3 and table > .01 and hand < .01
            counts['lifted'] += 1
            counts['end_upright'] += int(upright)
            counts['end_upright_stable_supported'] += int(supported)
            before_release.append(float(row['tilt_release_deg']))
            details.append(dict(object_id=row['object_id'], scene=row['scene'], family=row['family'], method=method,
                                end_upright=int(upright), end_upright_stable_supported=int(supported),
                                final_window_max_tilt_deg=tilt, final_window_min_table_N=table,
                                final_window_max_hand_N=hand, end_position_drift_mm=drift, end_attitude_drift_deg=angle))
        aggregate[method] = dict(counts, scheduled_release_tilt_median_deg=float(np.median(before_release)) if before_release else None,
                                 scheduled_release_tilt_p95_deg=float(np.quantile(before_release, .95)) if before_release else None)
    if details:
        with (directory / 'END_PHASE_DIAGNOSTIC.csv').open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(details[0])); w.writeheader(); w.writerows(details)
    return aggregate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run_dir', type=Path)
    args = p.parse_args()
    d = args.run_dir
    protocol = json.loads((d / 'PROTOCOL.json').read_text())
    with (d / 'PAIRED.csv').open() as f:
        pairs = pair_rows(list(csv.DictReader(f)))
    expected = {(s['object_id'], s['scene'], f) for s in protocol['scenes'] for f in protocol['families']}
    assert {(a['object_id'], a['scene'], a['family']) for a, _ in pairs} == expected
    groups = [summarize(pairs, 'all')]
    for obj in protocol['objects']:
        groups.append(summarize([x for x in pairs if x[0]['object_id'] == obj], obj))
    for band in ('normal', 'hard'):
        groups.append(summarize([x for x in pairs if x[0]['band'] == band], band))
    for family in protocol['families']:
        groups.append(summarize([x for x in pairs if x[0]['family'] == family], family))
    with (d / 'SUMMARY.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(groups[0])); w.writeheader(); w.writerows(groups)
    phases = {m: dict(collections.Counter(r['topple_phase'] for a, b in pairs for r in [a if m == 'fixed' else b]
                                        if r['topple_after_lift'] == '1')) for m in ('fixed','feedback')}
    reason = dict(collections.Counter(b['feedback_status'] if b['feedback_status'] != 'ok' else b['reason']
                                      for _, b in pairs if b['lift']=='1' and b['upright_place']=='0'))
    result = dict(overall=groups[0], upright_difference_ci95_pp=bootstrap_scene(pairs), topple_phase=phases,
                  feedback_lifted_but_failed_reasons=reason,
                  normal_and_hard=[r for r in groups if r['group'] in ('normal','hard')],
                  min_previous_xy_mm=min(s['min_previous_xy_mm'] for s in protocol['scenes']),
                  descriptive_end_phase=end_phase_diagnostic(pairs, d))
    (d / 'SUMMARY.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__=='__main__':
    main()
