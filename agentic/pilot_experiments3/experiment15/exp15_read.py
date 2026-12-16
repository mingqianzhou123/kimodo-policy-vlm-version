"""Experiment 3-15: read a cell's runs (one folder per episode, as s15_batch.sh writes them) into the README's numbers.

    python exp15_read.py <outroot> [<outroot> ...] [--limit 800]

Per cell: the official success (box lifted 9 cm) by ``--limit`` steps and by the run's own limit, per level; the four
stages named in the README (ground truth is used here, after the fact, and nowhere else): the model's box estimate
within 10 cm of the box at that moment, the pelvis within 0.6 m of the box, a hand closed with its wrist within 15 cm
of the box centre, the box lifted 5 cm, each by ``--limit``; how the loop ended; the model calls; and, for the
streaming cell, the looks and the stops. Prints one JSON object per cell and a short table.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

LEVELS = ('dr-level-0', 'dr-level-1', 'dr-level-2', 'dr-level-hard')


def rows(path):
    if not path.is_file():
        return []
    out = []
    for line in path.read_text().splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                break
    return out


def episode(run, limit):
    summary = json.loads((run/'bridge-summary.json').read_text())
    steps = [s for s in rows(run/'bridge-steps.jsonl') if s['step'] <= limit]
    box = np.array([s['box'] for s in steps])
    root = np.array([s['root'][:3] for s in steps])
    wrists = np.array([s['wrists'] for s in steps])
    hands = np.array([s['hands'] for s in steps])
    by_time = lambda t: min(len(steps)-1, max(0, int(round(t*50))-1))
    vision = [v for v in rows(run/'loop'/'vision.jsonl') if v['time_s']*50 <= limit]
    looks = [k for k in rows(run/'loop'/'watch.jsonl') if k['running']['running_s'] is not None]
    ends = [c for c in rows(run/'loop'/'commands.jsonl') if c['kind'] == 'end']
    estimates = [float(np.linalg.norm(np.subtract(v['note_box'], box[by_time(v['time_s'])]))) for v in vision if v.get('note_box')]
    closed_near = False
    for side in (0, 1):
        on = np.flatnonzero((hands[1:, side] >= .5) & (hands[:-1, side] < .5))+1
        closed_near |= any(np.linalg.norm(wrists[i, side]-box[i]) <= .15 for i in on)
    success, lift5 = summary['success_step'], summary['lift_5cm_step']
    loop = summary.get('loop_summary') or {}
    return {
        'name': run.name, 'level': next((lv for lv in LEVELS if run.name.startswith(lv)), 'dev'),
        'success': success is not None and success <= limit, 'success_any': success is not None, 'success_step': success,
        'fell': summary['fell'] and summary['fall_step'] <= limit, 'max_lift_m': summary['max_box_lift_m'],
        'estimate_ok': bool(estimates) and min(estimates) <= .10, 'estimate_best_m': min(estimates) if estimates else None,
        'near': float(np.linalg.norm(root[:, :2]-box[:, :2], axis=1).min()) <= .6,
        'closed_near': bool(closed_near), 'lift5': lift5 is not None and lift5 <= limit,
        'end': loop.get('end_reason') or 'step_limit', 'steps': summary['steps'],
        'calls': len(rows(run/'loop'/'vision.jsonl')), 'kinds': Counter(v['kind'] for v in rows(run/'loop'/'vision.jsonl')),
        'latency': [v['latency_s'] for v in rows(run/'loop'/'vision.jsonl') if v.get('latency_s')],
        'commands': Counter(c['type'] for c in ends), 'statuses': Counter(c['status'] for c in ends),
        'looks': len(looks), 'look_invalid': sum(1 for k in looks if not k.get('valid', True)),
        'look_latency': [k['latency_s'] for k in looks if k.get('latency_s')],
        'stops': [{'type': k['running']['command']['type'], 'reason': k.get('reason'), 'how': (k.get('halt') or {}).get('how'),
                   'at_s': round(k['running']['running_s'], 2)} for k in looks if k.get('stop')]}


def cell(root, limit):
    runs = sorted(p for p in Path(root).iterdir() if (p/'bridge-summary.json').is_file())
    eps = [episode(run, limit) for run in runs]
    count = lambda key, group=None: sum(1 for e in eps if e[key] and (group is None or e['level'] == group))
    levels = [lv for lv in LEVELS+('dev',) if any(e['level'] == lv for e in eps)]
    add = lambda key: sum((e[key] for e in eps), Counter())
    latency = sum((e['latency'] for e in eps), [])
    look_latency = sum((e['look_latency'] for e in eps), [])
    stops = sum((e['stops'] for e in eps), [])
    return {
        'cell': str(root), 'episodes': len(eps), 'limit': limit,
        'success': count('success'), 'success_at_run_limit': count('success_any'),
        'success_by_level': {lv: f"{count('success', lv)}/{sum(1 for e in eps if e['level'] == lv)}" for lv in levels},
        'stages': {k: count(k) for k in ('estimate_ok', 'near', 'closed_near', 'lift5')}, 'fell': count('fell'),
        'end_reasons': dict(Counter(e['end'] for e in eps)), 'calls': sum(e['calls'] for e in eps),
        'calls_per_episode_median': float(np.median([e['calls'] for e in eps])) if eps else None,
        'call_kinds': dict(add('kinds')), 'commands': dict(add('commands')), 'command_statuses': dict(add('statuses')),
        'latency_s_median': float(np.median(latency)) if latency else None,
        'latency_s_p90': float(np.percentile(latency, 90)) if latency else None,
        'looks': sum(e['looks'] for e in eps), 'looks_invalid': sum(e['look_invalid'] for e in eps),
        'look_latency_s_median': float(np.median(look_latency)) if look_latency else None,
        'stops': len(stops), 'stops_by_type': dict(Counter(s['type'] for s in stops)),
        'stops_how': dict(Counter(s['how'] for s in stops)), 'episodes_with_a_stop': sum(1 for e in eps if e['stops']),
        'stop_reasons': [s['reason'] for s in stops][:40],
        'successes': [f"{e['name']}@{e['success_step']}" for e in eps if e['success_any']],
        'per_episode': [{k: e[k] for k in ('name', 'success', 'estimate_ok', 'estimate_best_m', 'near', 'closed_near', 'lift5',
                                           'max_lift_m', 'end', 'calls', 'looks')} | {'stops': len(e['stops'])} for e in eps]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('roots', nargs='+')
    p.add_argument('--limit', type=int, default=800)
    p.add_argument('--episodes', action='store_true', help='Also print one line per episode')
    a = p.parse_args()
    for root in a.roots:
        out = cell(root, a.limit)
        per = out.pop('per_episode')
        print(json.dumps(out))
        if a.episodes:
            for e in per:
                print('  ', json.dumps(e))
        s = out['stages']
        print(f"{Path(root).name}: {out['success']}/{out['episodes']} by {a.limit} steps ({out['success_at_run_limit']} by the run's "
              f"limit) | estimate {s['estimate_ok']} near {s['near']} closed-near {s['closed_near']} lift5 {s['lift5']} | "
              f"calls {out['calls']} looks {out['looks']} stops {out['stops']}")


if __name__ == '__main__':
    main()
