"""Experiment 3-11 step 1 on Arena: compare a replayed episode with the episode it replays (read-only).

Prints: the commands sent (type and full text) equal or not, in order; per command the start-time difference and
whether the end status (completed / planner_refused) is the same; the box's position at the same simulated times
(every 1 s) and its largest difference; the box's highest point; success (episode.json) of both; the first step at
which the step logs' robot root or box position differ by more than 1 mm.

Usage: p3e11_replaycmp.py ORIGINAL_RUN REPLAY_RUN
"""
import json
import sys
from pathlib import Path

import numpy as np


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def commands(run):
    cmds = rows(Path(run)/'loop'/'commands.jsonl')
    starts = {r['index']: r for r in cmds if r.get('kind') == 'start'}
    ends = {r['index']: r for r in cmds if r.get('kind') == 'end'}
    return [(starts[i], ends.get(i)) for i in sorted(starts)]


def box_track(run):
    out = []
    for st in rows(Path(run)/'loop'/'steps.jsonl'):
        box = next((o for o in st.get('objects', []) if o.get('name') == 'box'), None) if isinstance(st.get('objects'), list) \
            else (st.get('objects') or {}).get('box') or st.get('box')
        pos = (box or {}).get('position')
        out.append((st['time'], np.asarray(pos, float) if pos is not None else None, np.asarray(st.get('root_pos') or [np.nan]*3, float)))
    return out


def main(orig, rep):
    a, b = commands(orig), commands(rep)
    print(f'commands: original {len(a)}, replay {len(b)}')
    same_text = all(x[0]['command'] == y[0]['command'] for x, y in zip(a, b))
    print('command text equal in order (common prefix):', same_text)
    dt, status_diff = [], []
    for k, ((sa, ea), (sb, eb)) in enumerate(zip(a, b)):
        dt.append(sb['time']-sa['time'])
        st_a, st_b = (ea or {}).get('status'), (eb or {}).get('status')
        if st_a != st_b:
            status_diff.append((k, sa['type'], st_a, st_b))
    if dt:
        print(f'start-time difference (replay - original): max |dt| {max(abs(x) for x in dt):.3f} s, '
              f'first nonzero at command {next((i for i, x in enumerate(dt) if abs(x) > 1e-6), None)}')
    print('end status differs at:', status_diff[:10], f'({len(status_diff)} in all)')
    ta, tb = box_track(orig), box_track(rep)
    ia = {round(t, 2): (p, r) for t, p, r in ta}
    diffs, first = [], None
    for t, p, r in tb:
        q = ia.get(round(t, 2))
        if q is None or p is None or q[0] is None:
            continue
        d = float(np.linalg.norm(p-q[0]))
        dr = float(np.linalg.norm(r-q[1]))
        diffs.append((t, d))
        if first is None and (d > 1e-3 or dr > 1e-3):
            first = (t, d, dr)
    if diffs:
        print(f'box position at common times: {len(diffs)} steps, max diff {max(d for _, d in diffs)*100:.2f} cm; '
              f'first step with box or root > 1 mm apart: {first}')
    for name, run, tr in (('original', orig, ta), ('replay', rep, tb)):
        zs = [p[2] for _, p, _ in tr if p is not None]
        ep = json.loads((Path(run)/'episode.json').read_text()) if (Path(run)/'episode.json').exists() else {}
        print(f'{name}: success {ep.get("success")}, steps {ep.get("episode_steps")}, box highest z {max(zs) if zs else None}')


if __name__ == '__main__':
    main(*sys.argv[1:3])
