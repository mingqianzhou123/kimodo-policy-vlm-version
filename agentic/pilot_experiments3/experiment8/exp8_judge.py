"""Experiment 8: the readings of one OpenDoor run folder (``exp8_thresholds.json``), and a batch summary.

Main reading = Arena's own strict verdict (``episode.json`` success). Side readings from ``loop/steps.jsonl``
(``door.success_parts`` every recorded step): legacy, through, fell, unlocked, the largest leaf angle.
Usage: python exp8_judge.py <run folder> [...]   (prints one JSON line per run, then the summary)
"""
import json
import math
import sys
from pathlib import Path

THRESHOLDS = json.loads((Path(__file__).parent/'exp8_thresholds.json').read_text())


def wilson(k, n, z=1.96):
    if n == 0:
        return [0., 1.]
    p, d = k/n, 1+z*z/n
    c, h = (p+z*z/(2*n))/d, z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return [max(0., c-h), min(1., c+h)]


def judge_rows(success, rows):
    t = THRESHOLDS
    half, strict_c = t['half_width_m']['value'], t['strict_clearance_m']['value']
    parts = [r['door']['success_parts'] for r in rows]
    leaf = [abs(r['door']['leaf_deg']) for r in rows if isinstance(r['door'].get('leaf_deg'), (int, float))]
    inside = [abs(p['x_local']) <= half and p['y_local'] > strict_c for p in parts]
    fell = any(not p['standing'] for p in parts) or any(r.get('fallen') for r in rows)
    unlocked = any(r['door'].get('latch_unlocked') for r in rows)
    if success:
        where = 'success'
    elif fell:
        where = 'fell'
    elif not unlocked:
        where = 'not_unlocked'
    else:
        where = 'leaf_below_60'
    return {'arena_strict': bool(success), 'legacy': any(p['legacy'] for p in parts),
            'through': bool(success) and any(inside), 'fell': fell, 'unlocked': unlocked,
            'max_leaf_deg': max(leaf) if leaf else None, 'where': where, 'steps': len(rows)}


def judge(run):
    run = Path(run)
    episode = json.loads((run/'episode.json').read_text())
    rows = [json.loads(l) for l in (run/'loop'/'steps.jsonl').read_text().splitlines() if l.strip()]
    return {'run': run.name, 'seed': episode.get('episode_seed'), **judge_rows(episode.get('success'), rows)}


def summary(results):
    n = len(results)
    out = {'n': n}
    for key in ('arena_strict', 'legacy', 'through', 'fell', 'unlocked'):
        k = sum(r[key] for r in results)
        out[key] = {'k': k, 'wilson95': wilson(k, n)}
    out['where'] = {w: sum(r['where'] == w for r in results) for w in ('success', 'not_unlocked', 'leaf_below_60', 'fell')}
    return out


if __name__ == '__main__':
    results = [judge(r) for r in sys.argv[1:]]
    for r in results:
        print(json.dumps(r))
    print(json.dumps(summary(results)))
