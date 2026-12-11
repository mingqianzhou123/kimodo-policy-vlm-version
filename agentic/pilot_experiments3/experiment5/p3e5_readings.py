"""Pilot batch 3, experiment 5: the readings of one placed-start grasp episode, and the paired comparison of two cells.

    python agentic/pilot_experiments3/experiment5/p3e5_readings.py \\
        --cell heft 'p3e5eval-pp_box-placed_hold-f1heft-g*' --cell sonic 'p3e5eval-pp_box-placed_hold-f1sonic-g*' \\
        --out <file outside the repository>

Every definition is the one written in README.md before the formal runs; the numbers that come from experiment 3's
frozen thresholds (exp3_thresholds.json) are read from that file, not repeated here. Reads only each run's loop/ logs,
episode.json, launch log and start-at-stance.json. Episodes are paired by their suffix (g<group>r<repeat> or s<seed>).
"""
import argparse
import json
from math import comb
from pathlib import Path
import re
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
AGENTIC = HERE.parents[1]
for p in (AGENTIC.parent, AGENTIC/'scripts'):
    sys.path.insert(0, str(p))

from kimodo_vla.agent.episode_log import load_episode  # noqa: E402
from kimodo_vla.agent.judge import held_offset, object_track, refused, scene_object, steps_between, fall_time  # noqa: E402

THRESHOLDS = AGENTIC/'pilot_experiments2'/'experiment3'/'exp3_thresholds.json'
SEGMENT = ['hand_pose', 'hand_pose', 'hand_pose', 'hand', 'hand_pose', 'hand_pose', 'hand_pose', 'hand_pose']
NAMES = ['via', 'over', 'pre', 'close', 'squeeze', 'lift', 'tuck', 'hold']
BOX_MOVED_M = .01        # "the box was disturbed": moved more than this on the floor plane before the hands closed
GATE_PP, GATE_P = 25., .01   # the batch's threshold for a paired difference


def thresholds():
    t = json.loads(THRESHOLDS.read_text())
    return {k: v['value'] for k, v in t.items() if isinstance(v, dict) and 'value' in v}


def heading_vector(yaw_deg):
    y = np.radians(yaw_deg)
    return np.array([np.cos(y), np.sin(y)])


def box_at(steps, t):
    track = [o for _, o in object_track(steps_between(steps, t), 'box')[:1] if o]
    return np.asarray(track[0]['position']) if track else None


def readings(run, t=None):
    """One episode's readings (dict). ``run`` is the run folder."""
    t = t or thresholds()
    run = Path(run)
    out = {'run': run.name}
    placed = run/'start-at-stance.json'
    episode_json = run/'episode.json'
    if not (run/'loop').is_dir() or not episode_json.is_file():
        out['played'] = False
        return out
    e = load_episode(run)
    out['played'] = True
    out['arena_failure_reason'] = (e['episode'] or {}).get('failure_reason')
    steps, commands = e['steps'], e['commands']
    # where it started: the settled pelvis against the stance it was placed at
    first_cmd = commands[0] if commands else None
    if placed.is_file() and first_cmd:
        stance = np.asarray(json.loads(placed.read_text())['stance_xy'])
        root = np.asarray(first_cmd['measured']['root'][:2])
        out['start_off_stance_m'] = float(np.linalg.norm(root-stance))
        out['start_heading_deg'] = float(first_cmd['measured']['yaw_deg'])
    out['walk_or_turn_commands'] = sum(c['type'] in ('walk', 'turn') for c in commands)
    # 1. the planner took every command of the segment, and the segment got to the hold
    types = [c['type'] for c in commands]
    out['commands'] = len(commands)
    out['planner_refused'] = sum(refused(c) for c in commands)
    out['segment_complete'] = types[:len(SEGMENT)] == SEGMENT and out['planner_refused'] == 0 and all(
        (c.get('end') or {}).get('status') == 'completed' for c in commands[:len(SEGMENT)])
    out['planner_took_all'] = out['planner_refused'] == 0 and len(commands) > 0
    seg = dict(zip(NAMES, commands[:len(SEGMENT)])) if types[:len(SEGMENT)] == SEGMENT else {}
    # without the full segment, take what there is in order
    if not seg:
        hp = [c for c in commands if c['type'] == 'hand_pose']
        close = next((c for c in commands if c['type'] == 'hand' and 'close' in (c['command'].get('left'), c['command'].get('right'))), None)
        seg = {**{n: c for n, c in zip(('via', 'over', 'pre'), hp)}, **({'close': close} if close else {})}
    via, pre, close, hold = seg.get('via'), seg.get('pre'), seg.get('close'), seg.get('hold')
    # 2. wrists at the end of the reach (the pre pose, the last one before the hands close)
    if pre is not None and not refused(pre) and (pre.get('end') or {}).get('measured_error'):
        err = pre['end']['measured_error']
        out['wrist_left_m'], out['wrist_right_m'] = err.get('left_wrist_m'), err.get('right_wrist_m')
        out['wrist_max_m'] = max(out['wrist_left_m'], out['wrist_right_m'])
        out['wrists_arrived'] = out['wrist_max_m'] <= t['wrist_arrival_m']
    else:
        out['wrists_arrived'] = False
    # 3. root backing off during the reach (start of via -> end of pre), along the heading at the start of via
    if via is not None and not refused(via):
        end_t = (pre.get('end') or {}).get('time') if pre is not None and not refused(pre) else None
        window = steps_between(steps, via['time'], end_t)
        if window:
            p0, f = np.asarray(window[0]['root_pos'][:2]), heading_vector(via['measured']['yaw_deg'])
            along = [float(np.dot(np.asarray(s['root_pos'][:2])-p0, f)) for s in window]
            out['root_back_m'] = max(0., -min(along))
            out['root_moved_m'] = max(float(np.linalg.norm(np.asarray(s['root_pos'][:2])-p0)) for s in window)
    # 4. box disturbed before the hands closed (start of via -> start of close)
    if via is not None and not refused(via):
        b0 = box_at(steps, via['time'])
        until = close['time'] if close is not None else None
        track = [np.asarray(o['position']) for _, o in object_track(steps_between(steps, via['time'], until), 'box') if o]
        if b0 is not None and track:
            out['box_moved_before_close_m'] = max(float(np.linalg.norm(p[:2]-b0[:2])) for p in track)
            out['box_disturbed'] = out['box_moved_before_close_m'] > BOX_MOVED_M
    # 5. lifted: experiment 3's link-4 rule (lifted_height_m above where it rested at the start, for lifted_hold_s)
    box0 = scene_object(e, 'box')
    rest_z = box0['position'][2] if box0 else None
    lifted_at = None
    if close is not None and not refused(close) and rest_z is not None:
        lift = [(tm, o['position'][2]-rest_z) for tm, o in object_track(steps_between(steps, close['time']), 'box') if o]
        run_s = 0.
        for (tm, h), (tm2, _) in zip(lift, lift[1:]+[(None, None)]):
            run_s = run_s+((tm2 or tm)-tm) if h >= t['lifted_height_m'] else 0.
            if run_s >= t['lifted_hold_s'] and lifted_at is None:
                lifted_at = tm
        out['max_lift_m'] = max((h for _, h in lift), default=None)
    out['lifted'] = lifted_at is not None
    # 6. still held at the end of the 2 s hold: lifted, the hold command completed, at its end the box still
    # lifted_height_m up, and from lifting to then its offset from the wrists' midpoint (experiment 3's link-5
    # measure) never changed by more than dropped_drift_m, no fall
    out['held_after_hold'] = False
    if lifted_at is not None and hold is not None and (hold.get('end') or {}).get('status') == 'completed':
        end_t = hold['end']['time']
        later = [s for s in steps_between(steps, lifted_at, end_t) if s.get('wrist_pos')]
        drift = max((float(np.linalg.norm(held_offset(s)-held_offset(later[0]))) for s in later), default=np.inf)
        at_end = steps_between(steps, end_t)[:1] or later[-1:]
        height = next((o['position'][2]-rest_z for o in at_end[0]['objects'] if o['name'] == 'box'), -np.inf) if at_end else -np.inf
        contact = (at_end[0].get('box_contact') or {}) if at_end else {}
        out.update(hold_drift_m=drift, height_at_hold_end_m=float(height),
                   hands_n_at_hold_end=[contact.get('left_n'), contact.get('right_n')])
        out['held_after_hold'] = bool(drift <= t['dropped_drift_m'] and height >= t['lifted_height_m']
                                      and fall_time(steps, lifted_at, end_t) is None)
    out['fell'] = fall_time(steps) is not None
    verdict = run/'loop'/'verdict.json'
    if verdict.is_file():
        v = json.loads(verdict.read_text())
        out['judge'] = 'success' if v.get('success') else f"link {v.get('link')} ({v.get('reason')})"
    return out


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p from the discordant counts b and c."""
    n = b+c
    if n == 0:
        return 1.
    k = min(b, c)
    return min(1., 2*sum(comb(n, i) for i in range(k+1))/2**n)


def paired(a, b, key):
    """a, b: {episode: readings}; key: a yes/no reading. Counts, difference (a - b) in points, exact McNemar p."""
    common = sorted(set(a) & set(b))
    ya = [bool(a[k].get(key)) for k in common]
    yb = [bool(b[k].get(key)) for k in common]
    only_a = sum(x and not y for x, y in zip(ya, yb))
    only_b = sum(y and not x for x, y in zip(ya, yb))
    n = len(common)
    diff = 100.*(sum(ya)-sum(yb))/n if n else float('nan')
    p = mcnemar_exact(only_a, only_b)
    return {'reading': key, 'n': n, 'a_yes': sum(ya), 'b_yes': sum(yb), 'only_a': only_a, 'only_b': only_b,
            'diff_pp': diff, 'p': p, 'past_threshold': bool(abs(diff) >= GATE_PP and p < GATE_P)}


def episode_key(name):
    m = re.search(r'-(g\d+r\d+|s\d+)$', name)
    return m.group(1) if m else name


def summary(values):
    v = [x for x in values if x is not None and np.isfinite(x)]
    return {'n': len(v), 'median': float(np.median(v)) if v else None, 'min': min(v) if v else None, 'max': max(v) if v else None}


def main():
    from paths import RUNS
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--cell', nargs=2, action='append', metavar=('NAME', 'GLOB'), required=True)
    p.add_argument('--out', type=Path)
    a = p.parse_args()
    t = thresholds()
    cells = {}
    for name, pattern in a.cell:
        cells[name] = {episode_key(r.name): readings(r, t) for r in sorted(RUNS.glob(pattern)) if r.is_dir()}
    for name, rows in cells.items():
        print(f'== {name}: {len(rows)} episodes')
        for k, r in rows.items():
            print(k, json.dumps({x: (round(y, 4) if isinstance(y, float) else y) for x, y in r.items() if x != 'run'}))
    report = {'cells': cells}
    if len(cells) == 2:
        (na, ra), (nb, rb) = cells.items()
        report['paired'] = [paired(ra, rb, key) for key in
                            ('held_after_hold', 'lifted', 'wrists_arrived', 'box_disturbed', 'planner_took_all')]
        report['continuous'] = {key: {na: summary([r.get(key) for r in ra.values()]), nb: summary([r.get(key) for r in rb.values()]),
                                      'paired_diff': summary([ra[k].get(key)-rb[k].get(key) for k in sorted(set(ra) & set(rb))
                                                              if ra[k].get(key) is not None and rb[k].get(key) is not None])}
                                for key in ('wrist_max_m', 'root_back_m', 'box_moved_before_close_m', 'start_off_stance_m')}
        print(json.dumps({k: report[k] for k in ('paired', 'continuous')}, indent=1))
    if a.out:
        a.out.write_text(json.dumps(report, indent=1, default=str))


if __name__ == '__main__':
    main()
