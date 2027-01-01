"""Experiment 6 readings for DoubleDesk runs: Arena's verdict, the "kept" rule, and how far each run got.

    python agentic/pilot_experiments3/experiment6/exp6_check.py '<run-folder glob under $KVLA_AGENTIC_RUNS>' ... [--cut] [--summary]

Two readings, as experiment 5's Codex cells: the whole log (default; the reference's only reading, and "with the 6 s
tail" for a model cell run with --done-tail-s 6), and --cut, the log up to the moment the commander said done
(``loop/done.json``), as an episode without the tail would have it; Arena's verdict is then read from the logged
samples up to that moment, not from episode.json. A run that did not end with done reads the same both ways.

Per run (one JSON line):
  arena        Arena's own verdict (episode.json: success, failure_reason) and the first logged moment its check passed
               (the hammer's centre of mass in the basket's goal box, not on the floor), with whether the grasping
               hand was still closed then
  hand         the grasping hand: the hand(s) of the first command that closes a hand (the reference: right; a model
               may use either or both). "Opening" below is the first later command that opens any of them
  kept         success beside Arena's: after the first opening of the grasping hand that follows its closing, ``kept_hold_s`` later
               Arena's check holds on every logged sample within ``kept_window_steps`` and both hands press the hammer
               with less than ``hands_off_n`` (exp6_thresholds.json; None when the log ends first)
  stage        the furthest stage reached: none / closed (the grasping hand closed) / lifted (hammer centre
               ``lifted_m`` above where it lay, hand closed) / over_basket (held with its centre over the goal box's
               footprint) / released / kept
  fallen, refused commands, end reason
  bar          the floor bar between the tables (scene extras corridor_parts, path .../Lab/Cube; else the box read on
               2026-12-11): over the steps with the pelvis within ``bar_zone_m`` of the bar's footprint in y, the
               largest body tilt (``cross_max_tilt_deg``), the largest contact force any robot body has with the bar
               (``contact_max_n``, the bar contact sensor; None in runs without it) and which bodies, ``tripped`` =
               that force above ``bar_contact_n``, and ``fell_at_bar`` = the episode's first fall happened in that zone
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


def done_time(loop, summary):
    path = loop/'done.json'
    if path.exists():
        return json.loads(path.read_text()).get('done_time')
    return summary.get('done_time')


SIDES = ('left', 'right')
BAR_BOX = ([-5.634, -1.57, -.018], [.566, -1.47, .082])


def bar_box(scene):
    part = next((p for p in scene.get('corridor_parts', []) if p['path'].endswith('/Lab/Cube')), None)
    return (part['min'], part['max']) if part else BAR_BOX


def bar_readings(steps, scene, t):
    low, high = bar_box(scene)
    zone = value(t, 'bar_zone_m')
    inside = lambda r: 'root_pos' in r and bool(low[1]-zone <= r['root_pos'][1] <= high[1]+zone)
    near = [r for r in steps if inside(r)]
    logged = any('bar_contact' in r for r in steps)
    force = {}
    for r in near:
        for body, f in (r.get('bar_contact') or {}).items():
            force[body] = max(force.get(body, 0.), f)
    fall = next((r for r in steps if r.get('fallen')), None)
    top = max(force.values(), default=0.)
    return {'cross_max_tilt_deg': None if not near else round(max(r['tilt_deg'] for r in near), 1),
            'contact_max_n': round(top, 1) if logged else None,
            'contact_bodies': sorted(force, key=lambda b: -force[b]) if logged else None,
            'tripped': (top > value(t, 'bar_contact_n')) if logged else None,
            'fell_at_bar': None if fall is None else bool(inside(fall))}


def readings(run, t=None, cut=False):
    t = t or json.loads(THRESHOLDS.read_text())
    run = Path(run)
    loop = run/'loop'
    commands, steps = lines(loop/'commands.jsonl'), lines(loop/'steps.jsonl')
    scene = json.loads((loop/'scene.json').read_text()) if (loop/'scene.json').exists() else {}
    episode = json.loads((run/'episode.json').read_text()) if (run/'episode.json').exists() else {}
    summary = json.loads((loop/'summary.json').read_text()) if (loop/'summary.json').exists() else {}
    done = done_time(loop, summary)
    out = {'run': run.name, 'reading': 'cut' if cut else 'whole', 'done_s': None if done is None else round(done, 2),
           'arena': {'success': episode.get('success'), 'failure_reason': episode.get('failure_reason')},
           'end_reason': summary.get('end_reason'), 'stage': 'none', 'kept': None}
    if cut and done is not None:
        steps = [r for r in steps if r['time'] <= done+1e-9]
        commands = [c for c in commands if c['time'] <= done+1e-9]
        out['arena'] = {'success': any(r.get('arena_success') for r in steps), 'failure_reason': None}
    if not steps:
        return out
    times = np.array([r['time'] for r in steps])
    first = next((r for r in steps if r.get('arena_success')), None)
    ends = [c for c in commands if c['kind'] == 'end']
    refused = {c['index'] for c in ends if c.get('status') == 'planner_refused'}
    starts = [c for c in commands if c['kind'] == 'start' and c['index'] not in refused]
    out['refused'] = len(refused)
    out['fallen_s'] = next((round(r['time'], 2) for r in steps if r.get('fallen')), None)
    grip = next((c for c in starts if c['type'] == 'hand' and 'close' in [c['command'].get(s) for s in SIDES]), None)
    hand = [i for i, s in enumerate(SIDES) if grip is not None and grip['command'].get(s) == 'close']
    closed = None if grip is None else grip['time']
    opened = next((c['time'] for c in starts if c['type'] == 'hand' and closed is not None and c['time'] > closed
                   and any(c['command'].get(SIDES[i]) == 'open' for i in hand)), None)
    holding = lambda r: any(r['hands_closed'][i] for i in hand)
    out['hand'] = '+'.join(SIDES[i] for i in hand) or None
    out['arena'].update(first_s=None if first is None else round(first['time'], 2),
                        held_then=None if first is None else holding(first))
    rest = np.asarray(hammer(steps[0]), float)
    goal = next((o for o in scene.get('objects', []) if o['name'] == 'basket_goal'), None)
    held = [r for r in steps if holding(r) and closed is not None and r['time'] >= closed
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
    out['bar'] = bar_readings(steps, scene, t)
    return out


def summarize(rows):
    n = len(rows)
    count = lambda f: sum(1 for r in rows if f(r))
    arena, kept = count(lambda r: r['arena'].get('success')), count(lambda r: r['kept'])
    tilt = lambda r: (r.get('bar') or {}).get('cross_max_tilt_deg')
    return {'runs': n, 'arena_success': [arena, wilson(arena, n)], 'kept': [kept, wilson(kept, n)],
            'furthest_stage': {s: count(lambda r, s=s: r['stage'] == s) for s in STAGES},
            'bar': {'crossing_tilt_at_most_20': count(lambda r: tilt(r) is not None and tilt(r) <= 20.),
                    'tripped': count(lambda r: (r.get('bar') or {}).get('tripped')),
                    'fell_at_bar': count(lambda r: (r.get('bar') or {}).get('fell_at_bar'))}}


def main():
    sys.path.insert(0, str(HERE.parents[1]/'scripts'))
    from paths import RUNS
    args = [a for a in sys.argv[1:] if a not in ('--summary', '--cut')]
    rows = []
    for pattern in args:
        for run in sorted(glob.glob(str(RUNS/pattern))):
            if os.path.isdir(run):
                rows.append(readings(run, cut='--cut' in sys.argv))
                print(json.dumps(rows[-1]))
    if '--summary' in sys.argv:
        print(json.dumps(summarize(rows)))


if __name__ == '__main__':
    main()
