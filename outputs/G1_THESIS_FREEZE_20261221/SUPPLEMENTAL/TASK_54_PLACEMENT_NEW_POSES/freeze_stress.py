"""Freeze a separate sugar-box tripod stress set without accessing test objects."""
import argparse
import json
from pathlib import Path

import numpy as np

from freeze import STAGE, ROOT, MIN_XY_M, digest, historical_positions, load

SEED = 541223
PER_BAND = 18
OBJECT = '004'
FAMILY = 'tripod'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--r01', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    main_protocol = load(STAGE / 'PROTOCOL.json')
    reference = load(ROOT / 'outputs/TASK_36_RANKING_LABEL_EXPANSION/PROTOCOL.json')['object_cases']
    old, _ = historical_positions(args.r01, reference)
    earlier = np.array([row['truth'][:2] for row in main_protocol['scenes'] if row['object_id'] == OBJECT])
    previous = np.vstack((old[OBJECT], earlier))
    reference_candidate = main_protocol['reference_candidates'][OBJECT]
    height = next(r['truth'][2] for r in main_protocol['scenes'] if r['object_id'] == OBJECT)
    rng = np.random.default_rng(SEED)
    scenes, selected = [], []
    for band in ('normal', 'hard'):
        limits = np.asarray(main_protocol['bounds_xy_m_yaw_deg'][band])
        for number in range(PER_BAND):
            for _ in range(100000):
                x, y, yaw = np.round(rng.uniform(limits[:, 0], limits[:, 1]), 7)
                point = np.array([x, y])
                old_distance = np.linalg.norm(previous - point, axis=1).min()
                new_distance = min((np.linalg.norm(point - q) for q in selected), default=np.inf)
                if min(old_distance, new_distance) >= MIN_XY_M:
                    break
            else:
                raise RuntimeError(f'No independent position for {band} {number}')
            selected.append(point)
            half = np.deg2rad(yaw) / 2
            scenes.append(dict(object_id=OBJECT, scene=f'P54S_{OBJECT}_{band}_{number:02d}', band=band,
                               truth=[float(x), float(y), height, float(np.cos(half)), 0., 0., float(np.sin(half))],
                               yaw_deg=float(yaw), min_previous_xy_mm=float(old_distance * 1000)))
    protocol = dict(main_protocol)
    protocol.update(study='P54S supplementary known-object tripod tipping stress set', seed=SEED,
                    objects=[OBJECT], families=[FAMILY], scenes_per_object_per_band=PER_BAND,
                    history_pose_counts={OBJECT: len(previous)},
                    reference_candidates={OBJECT: reference_candidate}, scenes=scenes,
                    expected_scene_count=len(scenes), expected_pairs=len(scenes),
                    previous_independent_protocol_sha256=digest(STAGE / 'PROTOCOL.json'),
                    scope='separate supplementary stress test motivated by rare baseline topples in P54; known sugar box, frozen tripod candidate; no controller or outcome-driven tuning; disjoint XY from both earlier cohorts')
    with args.output.open('x') as f:
        json.dump(protocol, f, indent=2, ensure_ascii=False); f.write('\n')
    print('Frozen stress cases',len(scenes),'min earlier XY mm',min(r['min_previous_xy_mm'] for r in scenes))
    print('Protocol SHA-256:', digest(args.output))


if __name__=='__main__':
    main()
