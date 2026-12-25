"""Freeze new known-object poses before rendering or running any physics."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


STAGE = Path(__file__).resolve().parent
ROOT = STAGE.parents[1]
OBJECTS = ('002', '004', '021')
FAMILIES = ('original', 'side_right', 'tripod')
SEED = 541221
PER_BAND = 6
MIN_XY_M = 0.003


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text())


def historical_positions(r01, references):
    xy = {k: [] for k in OBJECTS}
    files = {}
    for name in ('train_base_SCENES.csv', 'train_reserve_SCENES.csv'):
        p = r01 / name
        files['R01_FROZEN_BATCH/' + name] = digest(p)
        with p.open() as f:
            for r in csv.DictReader(f):
                if r['object_id'] in xy:
                    xy[r['object_id']].append([float(r['x_m']), float(r['y_m'])])
    for obj, (_, cases) in references.items():
        if obj in xy:
            xy[obj].extend([row['pose'][:2] for row in cases])
    for obj, name in (
        ('002', 'TASK_23_G1_NEW_POSE_PAIR/PRESET.json'),
        ('002', 'TASK_23B_G1_EDGE_POSE_PAIR/PRESET.json'),
        ('002', 'TASK_28_WAIST_HELDOUT/PROTOCOL.json'),
        ('002', 'TASK_30_WAIST_APPROACH_HELDOUT/PROTOCOL.json'),
        ('021', 'TASK_31_BOTTLE_TRANSFER/PROTOCOL.json'),
    ):
        p = ROOT / 'outputs' / name
        files['outputs/' + name] = digest(p)
        xy[obj].extend([row['pose'][:2] for row in load(p)['cases']])
    p = ROOT / 'outputs/TASK_11A_REVO_BENCH/REPEAT.csv'
    files[str(p.relative_to(ROOT))] = digest(p)
    with p.open() as f:
        for row in csv.DictReader(f):
            if row['object_id'] in xy:
                for field in ('true_pose', 'nominal_pose'):
                    xy[row['object_id']].append(json.loads(row[field])[:2])
    p = ROOT / 'outputs/TASK_53_PLACEMENT_POSE_COMPENSATION/CASES.json'
    files[str(p.relative_to(ROOT))] = digest(p)
    for row in load(p):
        xy[row['object_id']].append(row['truth'][:2])
    return {k: np.unique(np.array(v), axis=0) for k, v in xy.items()}, files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--r01', type=Path, required=True, help='Read-only R01_FROZEN_BATCH path')
    parser.add_argument('--output', type=Path, required=True, help='New protocol JSON')
    args = parser.parse_args()
    prior = ROOT / 'outputs/TASK_36_RANKING_LABEL_EXPANSION/PROTOCOL.json'
    references = load(prior)['object_cases']
    r01_protocol = args.r01 / 'PROTOCOL_FREEZE.json'
    bounds = load(r01_protocol)['bounds_xy_m_yaw_deg']
    hist, history_hashes = historical_positions(args.r01, references)
    rng = np.random.default_rng(SEED)
    scenes = []
    for obj in OBJECTS:
        z = float(references[obj][1][0]['pose'][2])
        accepted = []
        for band in ('normal', 'hard'):
            limits = np.array(bounds[band], dtype=float)
            for index in range(PER_BAND):
                for _ in range(100000):
                    x, y, yaw = np.round(rng.uniform(limits[:, 0], limits[:, 1]), 7)
                    point = np.array([x, y])
                    known_distance = float(np.linalg.norm(hist[obj] - point, axis=1).min())
                    new_distance = min((float(np.linalg.norm(point - q)) for q in accepted), default=float('inf'))
                    if min(known_distance, new_distance) >= MIN_XY_M:
                        break
                else:
                    raise RuntimeError(f'Could not draw separated pose: {obj} {band} {index}')
                accepted.append(point)
                half = np.deg2rad(yaw) / 2
                scenes.append(dict(object_id=obj, scene=f'P54_{obj}_{band}_{index:02d}', band=band,
                                   truth=[float(x), float(y), z, float(np.cos(half)), 0., 0., float(np.sin(half))],
                                   yaw_deg=float(yaw), min_previous_xy_mm=known_distance * 1000))
    code = {name: digest(ROOT / 'outputs' / name) for name in (
        'TASK_53_PLACEMENT_POSE_COMPENSATION/controller.py',
        'TASK_53_PLACEMENT_POSE_COMPENSATION/run.py',
        'TASK_36_RANKING_LABEL_EXPANSION/run.py',
        'TASK_35_CANDIDATE_DIVERSITY/run.py',
        'TASK_32_RGBD_POSE_PAIR/run.py',
        'TASK_26_WAIST_DYNAMIC/run.py',
        'TASK_11A_REVO_BENCH/run.py',
        'TASK_11A_REVO_BENCH/monitor.cpp',
    )}
    protocol = dict(
        study='P54 independent known-object placement-pose validation',
        seed=SEED, objects=list(OBJECTS), families=list(FAMILIES),
        scenes_per_object_per_band=PER_BAND, minimum_xy_separation_mm=MIN_XY_M * 1000,
        bounds_xy_m_yaw_deg=bounds, history_pose_counts={k: len(v) for k, v in hist.items()},
        historical_sources_sha256=dict(history_hashes, **{'R01_FROZEN_BATCH/PROTOCOL_FREEZE.json': digest(r01_protocol),
                                                         str(prior.relative_to(ROOT)): digest(prior)}),
        runtime_source_sha256=code,
        reference_candidates={k: references[k][0] for k in OBJECTS},
        scenes=scenes, expected_scene_count=len(scenes), expected_pairs=len(scenes) * len(FAMILIES),
        localization='TASK32 known can/bottle estimator; TASK36 upright box registration; shared observation; no resampling after any localization or planning outcome',
        comparison='fixed and frozen TASK53 feedback; identical candidates, simulated perception, planning, grasp control and physics; one attempt per method',
        metrics=dict(primary='upright_place (existing qualified place plus final tilt <=5 deg; feedback must complete its support gate and retreat)',
                     all_attempts='all frozen candidate pairs; localization and planning rejection count as unsuccessful',
                     conditional='shared original Y2 stable lift measured before feedback at 8.4 s; report both methods on this same set',
                     topple='object +Z tilt >=45 deg continuously for >=0.10 s after 8.4 s; report first onset (carry/hold before 10.5, lowering before 11.4, after scheduled release) and final tilt; no-plan cases not evaluated for toppling',
                     gated_hold='feedback release was not permitted after stable lift; report separately from placement success',
                     bootstrap='paired scene-level bootstrap, stratified by object and band; 10000 repeats, fixed seed 541222, 95% percentile interval for upright success-rate difference over all frozen candidates'),
        scope='new poses of three known objects; no independent-test object, no parameter tuning after freeze; this is simulated ideal object-pose feedback',
    )
    with args.output.open('x') as f:
        json.dump(protocol, f, indent=2, ensure_ascii=False)
        f.write('\n')
    print('Frozen',len(scenes),'scenes and',protocol['expected_pairs'],'paired candidate attempts')
    print('Minimum historical XY separation (mm):', min(s['min_previous_xy_mm'] for s in scenes))
    print('Protocol SHA-256:', digest(args.output))


if __name__ == '__main__':
    main()
