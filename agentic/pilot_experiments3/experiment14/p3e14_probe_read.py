"""Batch 3, experiment 14, cell 1c: the numbers of the probe episodes (p3e14_probe.py), read from their logs on the
machine that ran them. Prints one JSON object; nothing is written into a run folder.

    python agentic/pilot_experiments3/experiment14/p3e14_probe_read.py '<prefix>dev-pp_box-probe_*'

press episodes  per commanded half-width: the wrists' measured half-distance at the end of the squeeze (actual press =
                0.155 - that), each hand's force on the box at the end of the squeeze, at the middle of the lift and
                1 s after the lift ended (means over 0.2 s), whether the box was lifted; release: seconds from the
                open command to each hand's force staying under 1 N, and how far each wrist had moved outward (from
                where it was when the open command started) once neither hand touched the box again.
carry episodes  per cell: how many of the walk / turn commands tried there were carried out, and the planner's words
                for the refused ones.
all episodes    the wrist's distance from its target at the end of a hand_pose that was carried out: empty-handed
                (the reference's three approach poses) and holding the lifted box (its lift, tuck and hold, this
                file's moves).
"""
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]/'pilot_experiments2'))
from paths import RUNS  # noqa: E402

TOUCH_HW = .155


def lines(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def force(steps, t0, t1):
    rows = [s['box_contact'] for s in steps if t0 <= s['time'] <= t1 and s.get('box_contact')]
    if not rows:
        return None
    return [float(np.mean([r['left_n'] for r in rows])), float(np.mean([r['right_n'] for r in rows]))]


def half_distance(step):
    left, right = (np.asarray(p, float) for p in step['wrist_pos'])
    return float(np.linalg.norm((left-right)[:2])/2)


def at(steps, t):
    return min(steps, key=lambda s: abs(s['time']-t))


def box_z(step):
    return next(o for o in step['objects'] if o['name'] == 'box')['position'][2]


def read(run):
    loop = Path(run)/'loop'
    spec = json.loads((loop/'p3e14_probe.json').read_text())
    calls = {c['call']: c for c in lines(loop/'vlm.jsonl')}
    commands = lines(loop/'commands.jsonl')
    ends = {c['index']: c for c in commands if c['kind'] == 'end'}
    steps = lines(loop/'steps.jsonl')
    rows = []
    for c in commands:
        if c['kind'] != 'start':
            continue
        end = ends.get(c['index'], {})
        rows.append({'type': c['type'], 't0': c['time'], 't1': end.get('time'), 'status': end.get('status'),
                     'error': end.get('error'), 'closed_before': c.get('hands_closed_before'),
                     'miss': end.get('measured_error'), 'probe': (calls.get(c.get('source_call')) or {}).get('probe') or {}})
    out = {'run': Path(run).name, 'mode': spec['mode'], 'half_width_m': spec['half_width_m'],
           'end_note': next((c['probe'].get('note') for c in calls.values() if (c.get('probe') or {}).get('stage') == 'end'), None)}
    ref = [r for r in rows if r['probe'].get('stage') == 'reference' and r['type'] == 'hand_pose']
    done = lambda r: r['status'] == 'completed' and r['miss']
    miss = lambda r: [r['miss']['left_wrist_m'], r['miss']['right_wrist_m']]
    out['miss_empty_m'] = [m for r in ref[:3] if done(r) for m in miss(r)]
    holding = ref[4:7]+[r for r in rows if r['probe'].get('label') in ('move', 'lower')]
    out['miss_holding_m'] = [m for r in holding if done(r) for m in miss(r)]
    if len(ref) < 5 or any(r['status'] != 'completed' for r in ref[:5]):
        out['reached_lift'] = False
        return out
    out['reached_lift'] = True
    rest = box_z(steps[0])
    squeeze, lift = ref[3], ref[4]
    hw = half_distance(at(steps, squeeze['t1']))
    out['press'] = {
        'commanded_press_m': TOUCH_HW-spec['half_width_m'], 'actual_half_distance_m': hw, 'actual_press_m': TOUCH_HW-hw,
        'force_after_squeeze_n': force(steps, squeeze['t1']-.2, squeeze['t1']),
        'force_mid_lift_n': force(steps, (lift['t0']+lift['t1'])/2-.1, (lift['t0']+lift['t1'])/2+.1),
        'force_1s_after_lift_n': force(steps, lift['t1']+.9, lift['t1']+1.1),
        'box_rise_at_lift_end_m': box_z(at(steps, lift['t1']))-rest,
        'box_rise_1s_after_lift_m': box_z(at(steps, lift['t1']+1.))-rest}
    if spec['mode'] == 'press':
        opened = next((r for r in rows if r['probe'].get('label') == 'open'), None)
        outs = [r for r in rows if r['probe'].get('label') == 'out' and r['t1'] is not None]
        if opened and opened['t1'] is not None:
            after = [s for s in steps if s['time'] >= opened['t0'] and s.get('box_contact')]
            release = []
            for side in ('left_n', 'right_n'):
                t = next((s['time'] for i, s in enumerate(after)
                          if all(x['box_contact'][side] < 1. for x in after[i:i+10])), None)
                release.append(None if t is None else t-opened['t0'])
            start = at(steps, opened['t0'])
            free = next((s for i, s in enumerate(after) if all(
                x['box_contact']['left_n'] < .01 and x['box_contact']['right_n'] < .01 for x in after[i:])), None)
            before = force(steps, opened['t0']-.2, opened['t0'])
            out['release'] = {
                'force_before_open_n': before, 'seconds_to_under_1n': release,
                'box_rise_before_open_m': box_z(start)-rest,
                'half_distance_at_open_m': half_distance(start),
                'outward_until_no_contact_m': None if free is None else half_distance(free)-half_distance(start),
                'seconds_until_no_contact': None if free is None else free['time']-opened['t0'],
                'out_steps_done': sum(r['status'] == 'completed' for r in outs),
                'box_moved_m': float(np.linalg.norm(np.asarray(next(o for o in steps[-1]['objects'] if o['name'] == 'box')['position'])
                                                    - np.asarray(next(o for o in start['objects'] if o['name'] == 'box')['position'])))}
    else:
        tries = [r for r in rows if r['probe'].get('label') in ('walk_back', 'walk_forward', 'turn_left', 'turn_right')]
        out['carry'] = [{'label': r['probe']['label'], 'cell': r['probe']['cell'], 'forward_m': r['probe']['forward_m'],
                         'above_m': r['probe']['above_m'], 'status': r['status'], 'error': (r['error'] or '')[:160]} for r in tries]
        out['moves'] = [{'cell': r['probe']['cell'], 'status': r['status'], 'error': (r['error'] or '')[:160]}
                        for r in rows if r['probe'].get('label') == 'move']
        out['held_at_end'] = next((c['probe'].get('held') for c in calls.values() if (c.get('probe') or {}).get('stage') == 'end'), None)
    return out


def summary(runs):
    out = {'episodes': len(runs), 'reached_lift': sum(r['reached_lift'] for r in runs)}
    stat = lambda v: None if not v else {'n': len(v), 'mean_m': float(np.mean(v)), 'median_m': float(np.median(v)), 'max_m': float(np.max(v))}
    out['miss_empty'] = stat([m for r in runs for m in r['miss_empty_m']])
    out['miss_holding'] = stat([m for r in runs for m in r['miss_holding_m']])
    cells = {}
    for r in runs:
        for t in r.get('carry', []):
            c = cells.setdefault(str(t['cell']), {'walk': [0, 0], 'turn': [0, 0], 'actual': [], 'errors': []})
            k = 'walk' if t['label'].startswith('walk') else 'turn'
            c[k][1] += 1
            c[k][0] += t['status'] == 'completed'
            c['actual'].append([t['forward_m'], t['above_m']])
            if t['status'] != 'completed' and t['error'] not in c['errors']:
                c['errors'].append(t['error'])
    for c in cells.values():
        c['actual_mean'] = np.mean(c.pop('actual'), axis=0).round(3).tolist()
    out['carry_cells'] = cells
    return out


if __name__ == '__main__':
    found = sorted(p for pattern in sys.argv[1:] for p in RUNS.glob(pattern) if (p/'loop'/'p3e14_probe.json').exists())
    runs = [read(p) for p in found]
    print(json.dumps({'summary': summary(runs), 'runs': runs}, indent=1))
