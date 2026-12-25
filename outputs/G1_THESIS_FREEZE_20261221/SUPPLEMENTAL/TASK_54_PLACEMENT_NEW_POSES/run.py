"""Run the pre-frozen placement validation in an independent local copy."""
import argparse
import csv
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree
import trimesh

STAGE = Path(__file__).resolve().parent
ROOT = STAGE.parents[1]
sys.path.insert(0, str(STAGE.parent / 'TASK_53_PLACEMENT_POSE_COMPENSATION'))
import run as placement

DT = 0.0025
LIFT_END = 8.4
CARRY_END = 10.5
RELEASE_TIME = 11.4
TOPPLE_DEG = 45.0
TOPPLE_DURATION = 0.10


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def key(case):
    return case['object_id'], case['scene'], case['family']


def prepare_cases(protocol, output):
    legacy = placement.load_legacy()
    sensing = output / 'sensing'
    sensing.mkdir(exist_ok=True)
    legacy.D = sensing
    legacy.ns['D'] = sensing
    current = None
    cases = []
    for scene in protocol['scenes']:
        obj, scene_id = scene['object_id'], scene['scene']
        truth = np.asarray(scene['truth'])
        if obj != current:
            current = obj
            legacy.k = legacy.ns['k'] = obj
            legacy.w.base = legacy.b.ex.model(obj)
            if obj in ('004', '021'):
                mesh = trimesh.load_mesh(ROOT / 'work/t5/assets' / f'{obj}.obj', process=False)
                sampled, _ = trimesh.sample.sample_surface(mesh, 24000, seed=3636 if obj == '004' else 321219)
                legacy.mesh_tree = cKDTree(sampled)
            members = {row['family']: row['c'] for row in legacy.diversify(protocol['reference_candidates'][obj])}
        try:
            cloud = legacy.depth_points(truth, scene_id)
            estimate = (legacy.register_box(cloud) if obj == '004' else legacy.estimate(cloud)).tolist()
            if not np.isfinite(estimate).all():
                raise ValueError('nonfinite_localization')
            loc_error = float(np.linalg.norm(np.asarray(estimate[:3]) - truth[:3]) * 1000)
            loc_error_reason = ''
        except ValueError as e:
            estimate = None
            loc_error = None
            loc_error_reason = str(e)
        for family in protocol['families']:
            cases.append(dict(scene, family=family, estimate=estimate, candidate=members[family],
                              localization_error_mm=loc_error, localization_failure=loc_error_reason))
        print('sensing', scene_id, 'error_mm', loc_error, flush=True)
    assert len(cases) == protocol['expected_pairs'] and len({key(c) for c in cases}) == len(cases)
    (output / 'CASES.json').write_text(json.dumps(cases, ensure_ascii=False, indent=2) + '\n')
    return cases


def metric(trace, result):
    if not result['plan']:
        return dict(upright_place=0, release_gate=0, release_allowed=0, retreat_completed=0,
                    topple_after_lift=None, topple_onset_s=None, topple_phase='', max_tilt_after_lift_deg=None,
                    feedback_status='no_execution')
    with np.load(trace, allow_pickle=False) as z:
        states = z['object_and_wrist']
        contacts = z['contacts']
        assert np.isfinite(states).all() and np.isfinite(contacts).all()
        tilt = placement.tilt_series(states)
    if not result['lift']:
        return dict(topple_after_lift=None, topple_onset_s=None, topple_phase='', max_tilt_after_lift_deg=None)
    i = round(LIFT_END / DT)
    high = tilt[i:] >= TOPPLE_DEG
    edges = np.flatnonzero(np.diff(np.r_[False, high, False].astype(np.int8)))
    starts = edges[::2][edges[1::2] - edges[::2] >= round(TOPPLE_DURATION / DT)]
    onset = (int(starts[0]) + i) * DT if len(starts) else None
    phase = '' if onset is None else 'hold_or_carry' if onset < CARRY_END else 'lowering' if onset < RELEASE_TIME else 'after_scheduled_release'
    return dict(topple_after_lift=int(onset is not None), topple_onset_s=onset, topple_phase=phase,
                max_tilt_after_lift_deg=float(np.max(tilt[i:])))


def init_worker(trace_dir):
    global RUNTIME, TRACES
    RUNTIME = placement.load_legacy()
    TRACES = Path(trace_dir)


def evaluate_pair(case):
    results = []
    traces = []
    for method in ('fixed', 'feedback'):
        result = placement.run_case(RUNTIME, case, method, TRACES)
        trace = TRACES / f"{case['object_id']}_{case['scene']}_{case['family']}_{method}.npz"
        result.update(metric(trace, result))
        result.update(band=case['band'], localization_error_mm=case['localization_error_mm'])
        results.append(result)
        traces.append(trace)
    fixed, feedback = results
    assert fixed['plan'] == feedback['plan'] and fixed['lift'] == feedback['lift'], (key(case), 'different prefix result')
    if fixed['plan']:
        with np.load(traces[0], allow_pickle=False) as a, np.load(traces[1], allow_pickle=False) as b:
            n = round(LIFT_END / DT)
            assert np.array_equal(a['preface'], b['preface']), (key(case), 'preface mismatch')
            for field in ('object_and_wrist', 'contacts'):
                assert np.array_equal(a[field][:n], b[field][:n]), (key(case), field, 'prefix mismatch')
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, default=STAGE / 'PROTOCOL.json')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    protocol_path = args.protocol.resolve()
    protocol = json.loads(protocol_path.read_text())
    for rel, expected in protocol['runtime_source_sha256'].items():
        assert digest(ROOT / 'outputs' / rel) == expected, f'Frozen source changed: {rel}'
    output = args.output.resolve()
    if args.resume:
        assert digest(output / 'PROTOCOL.json') == digest(protocol_path), 'Resume protocol differs'
    else:
        output.mkdir(parents=True, exist_ok=False)
        (output / 'PROTOCOL.json').write_bytes(protocol_path.read_bytes())
    traces = output / 'traces'
    traces.mkdir(exist_ok=True)
    stored = output / 'CASES.json'
    cases = json.loads(stored.read_text()) if args.resume and stored.exists() else prepare_cases(protocol, output)
    assert len(cases) == protocol['expected_pairs']
    journal = output / 'RESULTS.jsonl'
    done = {}
    if journal.exists():
        for line in journal.read_text().splitlines():
            pair = json.loads(line)
            assert len(pair) == 2 and key(pair[0]) == key(pair[1]) and key(pair[0]) not in done
            done[key(pair[0])] = pair
    pending = [case for case in cases if key(case) not in done]
    with journal.open('a', buffering=1) as f:
        if pending:
            with mp.get_context('spawn').Pool(args.workers, initializer=init_worker, initargs=(str(traces),)) as pool:
                for pair in pool.imap_unordered(evaluate_pair, pending):
                    done[key(pair[0])] = pair
                    f.write(json.dumps(pair, ensure_ascii=False) + '\n')
                    print(f"pair {len(done)}/{len(cases)} {key(pair[0])} "
                          f"plan={pair[0]['plan']} lift={pair[0]['lift']} "
                          f"place={pair[0]['upright_place']}→{pair[1]['upright_place']} "
                          f"topple={pair[0]['topple_after_lift']}→{pair[1]['topple_after_lift']}", flush=True)
    assert len(done) == len(cases)
    rows = [row for case in cases for row in done[key(case)]]
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with (output / 'PAIRED.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader(); writer.writerows(rows)
    print('Finished',len(done),'pairs; all executed prefixes matched.',flush=True)


if __name__ == '__main__':
    main()
