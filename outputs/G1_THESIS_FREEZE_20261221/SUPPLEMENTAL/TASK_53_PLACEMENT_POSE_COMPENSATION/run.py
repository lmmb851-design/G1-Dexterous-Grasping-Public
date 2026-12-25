"""Paired diagnostic: fixed wrist orientation vs feedback-assisted upright placement.

Run from any directory with the restored project assets and compiled monitors.
Only known historical TASK_36 cases are selected by default. Each mode runs once.
"""
import argparse
import csv
import importlib.util
import inspect
import json
import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from controller import PlacementConfig, PlacementPlanner, object_tilt_deg, support_ready, upright_rotation


STAGE = Path(__file__).resolve().parent
ROOT = STAGE.parents[1]
DEFAULT_CASES = (
    ('002', '2', 'original'),
    ('021', '2', 'original'),
    ('021', '6', 'original'),
    ('021', '6', 'side_right'),
    ('021', '6', 'lighter_close'),
    ('004', '0', 'original'),
    ('004', '0', 'tripod'),
)
CONFIG = PlacementConfig()


def load_legacy():
    os.chdir(ROOT)
    source = STAGE.parent / 'TASK_36_RANKING_LABEL_EXPANSION' / 'run.py'
    spec = importlib.util.spec_from_file_location('placement_legacy', source)
    legacy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)
    cache = legacy.w.p.init()
    legacy.b = legacy.w.p.b
    legacy.ns['b'] = legacy.b
    legacy.w.b = legacy.b
    legacy.original = legacy.b.build_xml
    arm = inspect.getsource(legacy.b.arm_plan)
    legacy.alt = dict(cache, capture={})
    arm = arm.replace('dest,dest-v', 'dest,dest-v_retreat').replace(
        '(m,est,c,target,R,v):', '(m,est,c,target,R,v,v_retreat):').replace(
        '    V=np.gradient(Q,DT,axis=0)', '    capture["Q"]=Q.copy()\n    V=np.gradient(Q,DT,axis=0)')
    exec(arm, legacy.alt)
    return legacy


def historical_cases():
    source = STAGE.parent / 'TASK_36_RANKING_LABEL_EXPANSION'
    protocol = json.loads((source / 'PROTOCOL.json').read_text())['object_cases']
    with (source / 'NEW_LABELS.csv').open() as f:
        rows = {(r['object_id'], r['scene'], r['family']): r for r in csv.DictReader(f)}
    cases = []
    for obj, scene, family in DEFAULT_CASES:
        row = rows[obj, scene, family]
        truth = next(s['pose'] for s in protocol[obj][1] if str(s['id']) == scene)
        cases.append(dict(object_id=obj, scene=scene, family=family, truth=truth,
                          estimate=json.loads(row['estimate']), candidate=json.loads(row['pose']),
                          expected_lift=int(row['lift']), expected_place=int(row['place'])))
    return cases


def arm_hold(planner, data, count):
    return np.tile(data.qpos[planner.arm], (count, 1))


def tilt_series(states):
    return object_tilt_deg(Rotation.from_quat(states[:, [4, 5, 6, 3]]).as_matrix())


def simulate(legacy, estimate, cmd, pitch, truth, method, trace_file):
    b, ns = legacy.b, legacy.ns
    c, k = ns['c'], ns['k']
    m = ns['make']()
    data = b.mj.MjData(m)
    cls = b.classes(m)
    oq = int(m.joint('object_free').qposadr[0])
    ov = int(m.joint('object_free').dofadr[0])
    waist = int(m.joint('tested_waist_pitch').qposadr[0])
    ns['waist'] = waist
    planner = PlacementPlanner(b, m, k, CONFIG)
    goal = np.deg2rad(pitch)
    start = cmd[0]
    data.qpos[planner.arm] = start
    data.qpos[oq:oq + 7] = truth
    data.qpos[waist] = 0
    data.ctrl[6:13] = start
    data.ctrl[-1] = 0
    b.mj.mj_forward(m, data)
    t = np.arange(0, 2.5, b.DT)
    ramp = b.sm(t / 1.8) * goal
    pre = np.ascontiguousarray(np.c_[np.zeros((len(t), 6)), np.tile(start, (len(t), 1)),
                                      ramp + np.gradient(ramp, b.DT) * 50 / 700])
    preface, pre_contacts, _, _ = ns['collect'](m, data, pre, cls, oq, ov)
    prehit = bool((pre_contacts[:, 1:8] > .01).any())
    moved = float(np.linalg.norm(preface[:, :3] - truth[:3], axis=1).max() * 1000)
    settle_angle = float(np.rad2deg(data.qpos[waist]))
    hand_commands = b.hand_commands(c)
    target, R, v = b.pose_world(estimate, c)
    states, contacts, pads = [], [], []
    stages = {}
    stage_rejection = ''
    release_allowed = False
    retreat_completed = False
    i = 0

    def step(end, arm, hand=None):
        nonlocal i
        j = round(end / b.DT)
        n = j - i
        if hand is None:
            hand = hand_commands[i:j]
        assert arm.shape == (n, 7) and hand.shape == (n, 6)
        control = np.ascontiguousarray(np.c_[hand, arm, np.full(n, goal)])
        s, f, p, _ = ns['collect'](m, data, control, cls, oq, ov)
        states.append(s)
        contacts.append(f)
        pads.append(p)
        i = j

    def recent():
        n = round(CONFIG.support_window_s / b.DT)
        return states[-1][-n:], contacts[-1][-n:]

    def held_in_air():
        _, f = recent()
        op, orn, _, _ = planner.observation(data)
        return (f[:, 1:7].sum(1).min() > .1 and f[:, 0].max() < .01
                and planner.clearance_mm(op, orn) >= CONFIG.minimum_air_clearance_mm
                and f[:, 7].max() <= .01)

    def attached(end, stage, destination, orientation, allow_table=False):
        nonlocal stage_rejection
        n = round(end / b.DT) - i
        arm, why = planner.attached_segment(data, n, destination, orientation, allow_table=allow_table)
        stages[stage] = why or 'ok'
        if why:
            stage_rejection = stage + ':' + why
            return False
        step(end, arm)
        return True

    def hold_to_end(reason):
        nonlocal stage_rejection
        stage_rejection = stage_rejection or reason
        n = b.N - i
        if n:
            keep = hand_commands[min(i, round(11.4 / b.DT) - 1)]
            step(15., arm_hold(planner, data, n), np.tile(keep, (n, 1)))

    def observation():
        return planner.observation(data)[:2]

    def finish_feedback():
        nonlocal release_allowed, retreat_completed, stage_rejection
        step(8.4, cmd[:round(8.4 / b.DT)])
        if not held_in_air():
            return hold_to_end('not_held_after_lift')

        op, orn = observation()
        rotation = upright_rotation(orn, CONFIG.correction_limit_deg)
        op[2] = max(op[2], planner.target_height(op, rotation, CONFIG.target_air_clearance_mm))
        if not attached(9.3, 'air_alignment', op, rotation):
            return hold_to_end('air_alignment_failed')
        if not held_in_air():
            return hold_to_end('lost_after_alignment')

        op, orn = observation()
        dest = np.r_[estimate[:2] + b.MOVE[:2], op[2]]
        rotation = upright_rotation(orn, CONFIG.correction_limit_deg)
        dest[2] = max(dest[2], planner.target_height(dest, rotation, CONFIG.target_air_clearance_mm))
        if not attached(10.5, 'carry', dest, rotation):
            return hold_to_end('carry_plan_failed')
        if not held_in_air():
            return hold_to_end('lost_during_carry')

        op, orn = observation()
        rotation = upright_rotation(orn, CONFIG.correction_limit_deg)
        if not attached(10.8, 'pre_descent_alignment', op, rotation):
            return hold_to_end('pre_descent_alignment_failed')
        if not held_in_air():
            return hold_to_end('lost_before_descending')
        op, orn = observation()
        if object_tilt_deg(orn) > CONFIG.upright_tolerance_deg:
            return hold_to_end('not_upright_before_descending')

        dest = np.r_[estimate[:2] + b.MOVE[:2], op[2]]
        # Plan the deepest permitted contact target first. A small lean within
        # the upright tolerance may improve wrist/table clearance. Only the
        # first feasible descent is executed, with the same physical gate.
        n = round(11.4 / b.DT) - i
        arm = None
        for clearance in CONFIG.touchdown_clearances_mm:
            for angle, rotation in planner.landing_orientations(data):
                dest[2] = planner.target_height(dest, rotation, clearance)
                arm, why = planner.attached_segment(data, n, dest, rotation, allow_table=True)
                stages[f'descend_{clearance:+.1f}mm_{angle:.0f}deg'] = why or 'ok'
                if arm is not None:
                    break
            if arm is not None:
                break
        if arm is None:
            return hold_to_end('descend:' + why)
        step(11.4, arm)
        s, f = recent()
        weight = float(m.body_mass[planner.obj] * np.linalg.norm(m.opt.gravity))
        release_allowed = support_ready(f, tilt_series(s), weight, CONFIG)
        if not release_allowed:
            return hold_to_end('release_gate_failed')

        n = round(12.65 / b.DT) - i
        step(12.65, arm_hold(planner, data, n))
        n = round(13.4 / b.DT) - i
        _, _, _, palm_rot = planner.observation(data)
        away = -(palm_rot @ (R.T @ v))
        raised = away.copy()
        raised[2] = max(0.0, away[2]) + .025
        # Choose a collision-free retreat before execution. Keep the original
        # direction first, followed by a raised clearance path.
        for name, displacement, lift_first in (('retreat', away, False), ('raised_retreat', raised, False),
                                                ('lift_then_retreat', away, True)):
            arm, why = planner.retreat_segment(data, n, displacement, lift_first=lift_first)
            stages[name] = why or 'ok'
            if arm is not None:
                step(13.4, arm)
                retreat_completed = True
                break
        if not retreat_completed:
            stage_rejection = 'retreat:' + why
        n = b.N - i
        step(15., arm_hold(planner, data, n))

    if method == 'fixed':
        step(15., cmd)
        release_allowed = True  # original unconditional release command
        retreat_completed = True
    else:
        finish_feedback()

    s, signal, pad = map(np.concatenate, (states, contacts, pads))
    assert s.shape == (b.N, 25) and np.isfinite(s).all() and np.isfinite(signal).all()
    assert not data.xfrc_applied.any() and not data.qfrc_applied.any()
    result = b.evaluate(k, s, signal, pad, truth, estimate, target, R, b.wrist_path(target, v))
    qualified = bool(result['Y4'] and not (result['deep_any'] or result['self_any'] or prehit)
                     and moved <= 2 and abs(settle_angle - pitch) <= 1.)
    tilt = tilt_series(s)
    end = b.win(14, 15)
    support = b.win(11.35, 11.4)
    weight = float(m.body_mass[planner.obj] * np.linalg.norm(m.opt.gravity))
    gate = support_ready(signal[support], tilt[support], weight, CONFIG)
    upright_place = bool(qualified and np.max(tilt[end]) <= CONFIG.upright_tolerance_deg)
    if method == 'feedback':
        upright_place = upright_place and release_allowed and retreat_completed
    np.savez_compressed(trace_file, object_and_wrist=s, contacts=signal, preface=preface,
                        preface_contacts=pre_contacts)
    before_release = round(11.4 / b.DT) - 1
    return dict(lift=int(result['Y2']), qualified=int(qualified), why=result['reason'],
                transport=int(result['Y3']), upright_place=int(upright_place),
                tilt_lift_deg=float(tilt[round(8.4 / b.DT) - 1]),
                tilt_carry_deg=float(tilt[round(10.5 / b.DT) - 1]),
                tilt_release_deg=float(tilt[before_release]),
                tilt_final_deg=float(tilt[-1]),
                placement_error_mm=float(result['placement_error_mm']),
                travel_mm=float(result['travel_mm']),
                carry_clearance_min_mm=float(b.ex.clearance(k, s[b.win(9.3, 10.5), :7]).min()),
                release_gate=int(gate), release_allowed=int(release_allowed),
                retreat_completed=int(retreat_completed), feedback_status=stage_rejection or 'ok',
                stages=json.dumps(stages, ensure_ascii=False))


def run_case(legacy, case, method, output):
    k = case['object_id']
    legacy.k = legacy.ns['k'] = k
    legacy.c = legacy.ns['c'] = case['candidate']
    legacy.w.base = legacy.b.ex.model(k)
    trace = output / f"{k}_{case['scene']}_{case['family']}_{method}.npz"
    detail = {}
    original_trial = legacy.ns['trial']

    def callback(scene, estimate, cmd, mode, pitch, truth):
        detail.update(simulate(legacy, estimate, cmd, pitch, truth, method, trace))
        return detail

    legacy.ns['trial'] = callback
    try:
        estimate = None if case['estimate'] is None else np.asarray(case['estimate'])
        planned = legacy.policy(np.asarray(case['truth']), estimate, case['scene'], method)
    finally:
        legacy.ns['trial'] = original_trial
    return dict(object_id=k, scene=case['scene'], family=case['family'], method=method,
                **planned, **{k: v for k, v in detail.items() if k not in ('lift', 'qualified')})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='New local output folder')
    parser.add_argument('--cases', type=Path, help='Optional JSON list of known, non-test cases')
    args = parser.parse_args()
    output = args.output.resolve()
    cases = json.loads(args.cases.read_text()) if args.cases else historical_cases()
    output.mkdir(parents=True, exist_ok=False)
    legacy = load_legacy()
    rows = []
    for case in cases:
        for method in ('fixed', 'feedback'):
            result = run_case(legacy, case, method, output)
            rows.append(result)
            print({k: result.get(k) for k in ('object_id','scene','family','method','plan','lift',
                                               'place','upright_place','tilt_release_deg','feedback_status')}, flush=True)
            if method == 'fixed' and 'expected_lift' in case:
                assert result['lift'] == case['expected_lift'] and result['place'] == case['expected_place'], result
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (output / 'PAIRED.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)
    (output / 'PROTOCOL.json').write_text(json.dumps(dict(cases=cases, config=vars(CONFIG),
        feedback='ideal simulated object/palm pose; no robot, no training',
        evaluation='same frozen planning, grip, physical parameters and old outcome; report new upright and release checks separately'), indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
