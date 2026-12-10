"""Experiment 6 readings for DoubleDesk runs: Arena's verdict, the "kept" rule, and how far each run got.

    python agentic/pilot_experiments3/experiment6/exp6_check.py '<run-folder glob under $KVLA_AGENTIC_RUNS>' ... [--summary]

Per run (one JSON line):
  arena        Arena's own verdict (episode.json: success, failure_reason) and the first logged moment its check passed
               (the hammer's centre of mass in the basket's goal box, not on the floor), with whether the right hand
               was still closed then
  kept         success beside Arena's: after the first right-hand opening that follows a closing, ``kept_hold_s`` later
               Arena's check holds on every logged sample within ``kept_window_steps`` and both hands press the hammer
               with less than ``hands_off_n`` (exp6_thresholds.json; None when the log ends first)
  stage        the furthest stage reached: none / closed (the right hand closed after a reach) / lifted (hammer centre
               ``lifted_m`` above where it lay, hand closed) / over_basket (held with its centre over the goal box's
               footprint) / released / kept
  fallen, refused commands, end reason
With --summary: counts and 95% Wilson intervals over all runs given.
"""
import glob
import json
import os
import sys
from math import sqrt
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
THRESHOLDS = HERE/'exp6_thresholds.json'
STAGES = ('none', 'closed', 'lifted', 'over_basket', 'released', 'kept')


def value(t, key):
    v = t[key]
    return v['value'] if isinstance(v, dict) else v


def lines(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()] if Path(path).exists() else []


def hammer(row):
    return next(o for o in row['objects'] if o['name'] == 'hammer')['position']


def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k/n
    centre, half = (p+z*z/(2*n))/(1+z*z/n), z*sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return [round(centre-half, 3), round(centre+half, 3)]


def readings(run, t=None):
    t = t or json.loads(THRESHOLDS.read_text())
    run = Path(run)
    loop = run/'loop'
    commands, steps = lines(loop/'commands.jsonl'), lines(loop/'steps.jsonl')
    scene = json.loads((loop/'scene.json').read_text()) if (loop/'scene.json').exists() else {}
    episode = json.loads((run/'episode.json').read_text()) if (run/'episode.json').exists() else {}
    summary = json.loads((loop/'summary.json').read_text()) if (loop/'summary.json').exists() else {}
    out = {'run': run.name, 'arena': {'success': episode.get('success'), 'failure_reason': episode.get('failure_reason')},
           'end_reason': summary.get('end_reason'), 'stage': 'none', 'kept': None}
    if not steps:
        return out
    times = np.array([r['time'] for r in steps])
    first = next((r for r in steps if r.get('arena_success')), None)
    out['arena'].update(first_s=None if first is None else round(first['time'], 2),
                        held_then=None if first is None else bool(first['hands_closed'][1]))
    ends = [c for c in commands if c['kind'] == 'end']
    refused = {c['index'] for c in ends if c.get('status') == 'planner_refused'}
    starts = [c for c in commands if c['kind'] == 'start' and c['index'] not in refused]
    out['refused'] = len(refused)
    out['fallen_s'] = next((round(r['time'], 2) for r in steps if r.get('fallen')), None)
    closed = next((c['time'] for c in starts if c['type'] == 'hand' and c['command'].get('right') == 'close'), None)
    opened = next((c['time'] for c in starts if c['type'] == 'hand' and c['command'].get('right') == 'open'
                   and closed is not None and c['time'] > closed), None)
    rest = np.asarray(hammer(steps[0]), float)
    goal = next((o for o in scene.get('objects', []) if o['name'] == 'basket_goal'), None)
    held = [r for r in steps if r['hands_closed'][1] and closed is not None and r['time'] >= closed
            and (opened is None or r['time'] < opened)]
    lift = max((hammer(r)[2]-rest[2] for r in held), default=None)
    over = goal is not None and any(goal['min'][0] <= hammer(r)[0] <= goal['max'][0] and goal['min'][1] <= hammer(r)[1] <= goal['max'][1]
                                    for r in held)
    out.update(closed_s=None if closed is None else round(closed, 2), opened_s=None if opened is None else round(opened, 2),
               lift_m=None if lift is None else round(float(lift), 3), end_hammer=[round(v, 3) for v in hammer(steps[-1])])
    stage = 'none'
    if closed is not None:
        stage = 'closed'
    if lift is not None and lift >= value(t, 'lifted_m'):
        stage = 'lifted'
        if over:
            stage = 'over_basket'
    if opened is not None and stage in ('lifted', 'over_basket'):
        stage = 'released'

    def after(seconds):
        if opened is None:
            return None
        i = int(np.searchsorted(times, opened+seconds))
        if i >= len(steps):
            return None
        n = int(value(t, 'kept_window_steps'))
        window = [r for r in steps[max(0, i-n):i+n] if r.get('arena_success') is not None]
        contact = steps[i].get('hammer_contact') or {}
        off = value(t, 'hands_off_n')
        return {'in_basket': bool(window and all(r['arena_success'] for r in window)),
                'hands_off': bool(contact.get('left_n', np.inf) < off and contact.get('right_n', np.inf) < off),
                'z': round(hammer(steps[i])[2], 3)}
    out['after_2s'], out['after_5s'] = after(2.), after(value(t, 'kept_hold_s'))
    a = out['after_5s']
    out['kept'] = None if a is None else bool(a['in_basket'] and a['hands_off'])
    if out['kept']:
        stage = 'kept'
    out['stage'] = stage
    return out


def summarize(rows):
    n = len(rows)
    count = lambda f: sum(1 for r in rows if f(r))
    arena, kept = count(lambda r: r['arena'].get('success')), count(lambda r: r['kept'])
    return {'runs': n, 'arena_success': [arena, wilson(arena, n)], 'kept': [kept, wilson(kept, n)],
            'furthest_stage': {s: count(lambda r, s=s: r['stage'] == s) for s in STAGES}}


def main():
    sys.path.insert(0, str(HERE.parents[1]/'scripts'))
    from paths import RUNS
    args = [a for a in sys.argv[1:] if a != '--summary']
    rows = []
    for pattern in args:
        for run in sorted(glob.glob(str(RUNS/pattern))):
            if os.path.isdir(run):
                rows.append(readings(run))
                print(json.dumps(rows[-1]))
    if '--summary' in sys.argv:
        print(json.dumps(summarize(rows)))


if __name__ == '__main__':
    main()
