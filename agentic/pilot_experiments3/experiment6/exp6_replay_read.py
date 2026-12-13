"""Experiment 6, replay of the codex_dd cell with and without 3-11's stop on contact (README, "重放：碰到就停").
Read-only: reads run folders, never the frozen judge's or experiment 9's code changed.

    python agentic/pilot_experiments3/experiment6/exp6_replay_read.py \
        --orig '<runs>/p3e6eval-dd_basket-codex_dd-cx1-g*' --d0 '<runs>/...-replay-rd0-g*' [--d1 '<runs>/...-replay-rd1-g*'] \
        [--out readings.json]

Per episode (matched by g<group>r<repeat>):
  pre        experiment 9's pre-grasp disturbance, unchanged (p3e9_xtask.pregrasp at b4a5493): from the first logged
             step to the start of the first executed hand-closing command (no such command: to the end of the log);
             rotation (deg) and movement (cm) of the hammer. disturbed = rotation > 45 deg or movement > 1.00 cm (3-9's
             line for DoubleDesk: the reference never moved the hammer before closing, 0.00 cm, plus 1 cm)
  window     up to 2 s after that first close (the replay is open loop; later commands no longer fit the state);
             episodes that never close: to the end of the log
  stops      contact-guard stops in the window ('stop' events of loop/contact-guard.jsonl), and of those the ones
             with from_start_m < 0.01 m ("stopped and went nowhere", 3-11's reading)
  lifted     hammer centre >= 10 cm above its first logged height while a hand is closed and the two hands press it
             with more than 1 N together (cx1's any-grasp count, experiment 6 README): in the window (the reading) and
             up to done over the whole log (described only)
Fidelity: D0 against the original, the disturbed verdict per episode (pass at >= 27/30 the same).
Pairing: D1 against D0 on disturbed, 2x2 and exact McNemar (two-sided binomial on the discordant pairs).
"""
import argparse
import glob
import json
import math
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'experiment9'))
from p3e9_xtask import pregrasp, TURN_LINE_DEG  # noqa: E402
from p3e9_analysis import executed  # noqa: E402
from kimodo_vla.agent.episode_log import load_episode  # noqa: E402

DD_T_CM = 1.00         # 3-9: reference max 0.00 cm + 1 cm
WINDOW_S = 2.0
WENT_NOWHERE_M = .01
LIFT_M = .10
HOLD_N = 1.0
TAG = re.compile(r'-(g\d+r\d\d)$')


def hammer(step):
    return next(o for o in step['objects'] if o['name'] == 'hammer')


def lines(path):
    path = Path(path)
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.is_file() else []


def read_run(run):
    run = Path(run)
    ep = load_episode(run)
    steps = ep['steps']
    cmds = [c for c in ep['commands'] if executed(c)]
    first = next((c for c in cmds if c['type'] == 'hand' and 'close' in (c['command'].get('left'), c['command'].get('right'))), None)
    pre = pregrasp('dd', run)
    disturbed = pre['rot_deg'] > TURN_LINE_DEG or pre['move_cm'] > DD_T_CM
    end = first['time']+WINDOW_S if first else steps[-1]['time']
    done = (ep['summary'] or {}).get('done_time')
    stops = [e for e in lines(run/'loop'/'contact-guard.jsonl') if e.get('event') == 'stop']
    z0 = hammer(steps[0])['position'][2]

    def lift(t_end):
        best = None
        for s in steps:
            if s['time'] > t_end+1e-9:
                break
            c = s.get('hammer_contact') or {}
            if any((s.get('hands_closed') or [])[:2]) and float(c.get('left_n', 0) or 0)+float(c.get('right_n', 0) or 0) > HOLD_N:
                dz = hammer(s)['position'][2]-z0
                best = dz if best is None else max(best, dz)
        return best
    lw, la = lift(end), lift(done if done is not None else steps[-1]['time'])
    return {'run': run.name, 'closed': pre['closed'], 'first_close_s': None if first is None else round(first['time'], 2),
            'rot_deg': round(pre['rot_deg'], 2), 'move_cm': round(pre['move_cm'], 2), 'disturbed': bool(disturbed),
            'during': {k: round(v, 3) for k, v in pre['during'].items()},
            'stops': sum(1 for e in stops if e['time'] <= end+1e-9),
            'stops_nowhere': sum(1 for e in stops if e['time'] <= end+1e-9 and (e.get('from_start_m') or 0) < WENT_NOWHERE_M),
            'stops_all': len(stops),
            'lifted_window': lw is not None and lw >= LIFT_M, 'lifted_whole': la is not None and la >= LIFT_M,
            'lift_window_m': None if lw is None else round(lw, 3),
            'commands': len(ep['commands']), 'refused': sum(1 for c in ep['commands'] if (c.get('end') or {}).get('status') == 'planner_refused'),
            'guard_on': any('guard_stopped' in s for s in steps[:50]),   # rows carry it only with a switch on
            'first_stop_s': min((e['time'] for e in stops), default=None),
            'answers': [[c['index'], round(c['time'], 2), c['type'], (c.get('end') or {}).get('status')] for c in ep['commands']],
            'end_reason': (ep['summary'] or {}).get('end_reason')}


def read_cell(pattern):
    out = {}
    for d in sorted(glob.glob(pattern)):
        m = TAG.search(d)
        if m and Path(d, 'loop', 'commands.jsonl').is_file():
            out[m.group(1)] = read_run(d)
    return out


def mcnemar(a, b):
    """a, b: {tag: bool}; returns (only a, only b, two-sided exact p)."""
    x = sum(1 for k in a if a[k] and not b[k])
    y = sum(1 for k in a if b[k] and not a[k])
    n = x+y
    p = 1. if n == 0 else min(1., 2*sum(math.comb(n, i) for i in range(min(x, y)+1))/2**n)
    return x, y, p


def summary(cell):
    v = list(cell.values())
    med = lambda xs: sorted(xs)[len(xs)//2] if xs else None
    return {'n': len(v), 'disturbed': sum(r['disturbed'] for r in v), 'closed': sum(r['closed'] for r in v),
            'disturbed_closed': sum(r['disturbed'] for r in v if r['closed']),
            'move_cm_median_closed': med([r['move_cm'] for r in v if r['closed']]),
            'rot_deg_median_closed': med([r['rot_deg'] for r in v if r['closed']]),
            'stops': sum(r['stops'] for r in v), 'stops_nowhere': sum(r['stops_nowhere'] for r in v),
            'episodes_with_stop': sum(1 for r in v if r['stops']), 'stops_all': sum(r['stops_all'] for r in v),
            'lifted_window': sum(r['lifted_window'] for r in v), 'lifted_whole': sum(r['lifted_whole'] for r in v),
            'refused': sum(r['refused'] for r in v), 'commands': sum(r['commands'] for r in v),
            'guard_on': sum(r['guard_on'] for r in v)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--orig', required=True)
    ap.add_argument('--d0', required=True)
    ap.add_argument('--d1')
    ap.add_argument('--out')
    a = ap.parse_args()
    cells = {'orig': read_cell(a.orig), 'd0': read_cell(a.d0)}
    if a.d1:
        cells['d1'] = read_cell(a.d1)
    res = {'line': f'rotation > {TURN_LINE_DEG:.0f} deg or movement > {DD_T_CM:.2f} cm', 'cells': cells,
           'summary': {k: summary(v) for k, v in cells.items()}}
    both = sorted(set(cells['orig']) & set(cells['d0']))
    same = [k for k in both if cells['orig'][k]['disturbed'] == cells['d0'][k]['disturbed']]
    res['fidelity'] = {'episodes': len(both), 'same_disturbed': len(same),
                       'differ': [k for k in both if k not in same],
                       'same_lifted_whole': sum(cells['orig'][k]['lifted_whole'] == cells['d0'][k]['lifted_whole'] for k in both),
                       'same_first_close_0p1s': sum(1 for k in both if cells['orig'][k]['first_close_s'] == cells['d0'][k]['first_close_s']
                                                    or (cells['orig'][k]['first_close_s'] is not None and cells['d0'][k]['first_close_s'] is not None
                                                        and abs(cells['orig'][k]['first_close_s']-cells['d0'][k]['first_close_s']) <= .1)),
                       'passes': len(both) == 30 and len(same) >= 27}
    if 'd1' in cells:
        keys = sorted(set(cells['d0']) & set(cells['d1']))
        d0 = {k: cells['d0'][k]['disturbed'] for k in keys}
        d1 = {k: cells['d1'][k]['disturbed'] for k in keys}
        only0, only1, p = mcnemar(d0, d1)
        table = {'both': sum(d0[k] and d1[k] for k in keys), 'd0_only': only0, 'd1_only': only1,
                 'neither': sum(not d0[k] and not d1[k] for k in keys)}
        diff_pp = 100*(sum(d1.values())-sum(d0.values()))/len(keys) if keys else None
        verdict = '说明不了'
        if keys and len(keys) == 30 and abs(diff_pp) >= 25 and p < .01:
            verdict = '碰到就停使锤子不被拨动' if diff_pp < 0 else '碰到就停使锤子更常被拨动'
        lw0 = {k: cells['d0'][k]['lifted_window'] for k in keys}
        lw1 = {k: cells['d1'][k]['lifted_window'] for k in keys}
        la0 = {k: cells['d0'][k]['lifted_whole'] for k in keys}
        la1 = {k: cells['d1'][k]['lifted_whole'] for k in keys}
        # described only: the first command whose planner answer (or start time, to 0.05 s) differs between D0 and D1,
        # and whether that happens before D1's first stop (the switch changing the run other than by stopping a hand)
        def first_diff(x, y):
            for u, v in zip(x, y):
                if u[2] != v[2] or u[3] != v[3] or abs(u[1]-v[1]) > .05:
                    return v[1]
            return None
        early = {}
        for k in keys:
            t = first_diff(cells['d0'][k]['answers'], cells['d1'][k]['answers'])
            fs = cells['d1'][k]['first_stop_s']
            early[k] = {'first_diff_s': t, 'first_stop_s': fs, 'before_stop': t is not None and (fs is None or t < fs-1e-6)}
        res['pairing'] = {'episodes': len(keys), 'table': table, 'diff_pp': diff_pp, 'p': p, 'verdict': verdict,
                          'lifted_window': {'d0': sum(lw0.values()), 'd1': sum(lw1.values()), 'mcnemar': mcnemar(lw0, lw1)},
                          'lifted_whole': {'d0': sum(la0.values()), 'd1': sum(la1.values()), 'mcnemar': mcnemar(la0, la1)},
                          'differ_before_first_stop': sorted(k for k in keys if early[k]['before_stop']), 'first_diff': early}
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in res.items() if k != 'cells'}, ensure_ascii=False))
    for name, cell in cells.items():
        for k, r in sorted(cell.items()):
            print(name, k, {x: r[x] for x in ('closed', 'first_close_s', 'rot_deg', 'move_cm', 'disturbed', 'stops',
                                              'stops_nowhere', 'stops_all', 'lifted_window', 'lifted_whole', 'refused',
                                              'commands', 'guard_on', 'end_reason')})


if __name__ == '__main__':
    main()
