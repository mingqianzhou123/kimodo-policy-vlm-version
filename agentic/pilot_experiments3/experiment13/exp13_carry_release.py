"""Experiment 3-13, SIMPLE carry only (added 12-13 23:45 at the coordinator's request): how each first release under
A happened. Under A (a closed hand + box >= 5 cm above its start) a box lowered onto a surface stops counting as held
while the hands are still closed, so the reader's "hands closed, object gone" mixes set-downs with real losses. This
reads, per episode: 3-10's two basket readings (pelvis within 0.8 m of the basket centre while held; box x, y within
12 cm of the centre), the basket-footprint reading, and for the first release: the box height 2 s later, the distance
to the basket, and whether a hand-open command started between 0.5 s before and 3 s after.

    python exp13_carry_release.py read RUNS_ROOT BASKET_BOUNDS_JSON SIMPLE_JSON > out.jsonl   # per episode
    python exp13_carry_release.py count out.jsonl                                             # the counts
"""
import collections
import json
import sys
from pathlib import Path

import numpy as np


def read(root, bounds_path, simple_json):
    from kimodo_vla.agent.episode_log import load_episode
    root = Path(root)
    bounds = json.load(open(bounds_path))
    for r in json.load(open(simple_json))['carry']:
        run = root/'eval-codex360'/r['run']
        steps = [json.loads(l) for l in (run/'bridge-steps.jsonl').read_text().splitlines() if l.strip()]
        cmds = load_episode(run)['commands']
        t = np.array([s['time'] for s in steps])
        box = np.array([s['box'] for s in steps])
        pelvis = np.array([s['root'][:3] for s in steps])
        closed = np.array([[v >= .5 for v in s['hands'][:2]] for s in steps])
        touch = np.array([bool(s.get('hand_box_contacts')) for s in steps])
        rest = box[0, 2]
        b = bounds[r['run']]
        lo, hi = np.array(b['basket_min']), np.array(b['basket_max'])
        c = (lo+hi)/2
        held_a = closed.any(1) & (box[:, 2] >= rest+.05)
        near12 = (np.abs(box[:, 0]-c[0]) <= .12) & (np.abs(box[:, 1]-c[1]) <= .12)
        foot = (box[:, 0] >= lo[0]) & (box[:, 0] <= hi[0]) & (box[:, 1] >= lo[1]) & (box[:, 1] <= hi[1])
        pel08 = np.hypot(pelvis[:, 0]-c[0], pelvis[:, 1]-c[1]) <= .8
        out = dict(ep=r['run'], near12_heldA=bool((near12 & held_a).any()), foot_heldA=bool((foot & held_a).any()),
                   pel08_heldA=bool((pel08 & held_a).any()))
        rel = r['A']['releases']
        if rel:
            t0 = rel[0]['time']
            i = int(np.searchsorted(t, t0))
            j = min(int(np.searchsorted(t, t0+2.)), len(t)-1)
            hand = [(round(float(x['time']), 2), x['command'].get('left'), x['command'].get('right'))
                    for x in cmds if x['type'] == 'hand' and t0-3 <= float(x['time']) <= t0+3]
            out.update(rel_t=t0, rel_cat=rel[0]['running']['cat'], z_2s_cm=round(float(box[j, 2]-rest)*100, 1),
                       closed_2s=closed[j].tolist(), touch_2s=bool(touch[j]),
                       dist_basket_m=round(float(np.hypot(*(box[i, :2]-c[:2]))), 2), hand_cmds=hand)
        print(json.dumps(out, ensure_ascii=False))


def count(path):
    rows = [json.loads(l) for l in open(path) if l.startswith('{')]
    print('n', len(rows), '| pelvis <= 0.8 m from basket while held A', sum(r['pel08_heldA'] for r in rows),
          '| box x,y within 12 cm while held A', sum(r['near12_heldA'] for r in rows),
          [r['ep'] for r in rows if r['near12_heldA']],
          '| box over the basket footprint while held A', sum(r['foot_heldA'] for r in rows),
          [r['ep'] for r in rows if r['foot_heldA']])
    c, ex = collections.Counter(), collections.defaultdict(list)
    for r in rows:
        if 'rel_t' not in r:
            continue
        opened = any('open' in (h[1], h[2]) for h in r['hand_cmds'] if r['rel_t']-.5 <= h[0] <= r['rel_t']+3)
        where = 'floor' if r['z_2s_cm'] < -20 else ('surface (-10..+3 cm)' if r['z_2s_cm'] <= 3 else 'still up')
        near = 'near basket (< 0.8 m)' if r['dist_basket_m'] < .8 else 'far from basket'
        key = (r['rel_cat'], 'open command within 3 s' if opened else 'no open command', where, near)
        c[key] += 1
        ex[key].append(r['ep'])
    for k, v in c.most_common():
        print(v, k, ex[k])


if __name__ == '__main__':
    if sys.argv[1] == 'read':
        read(*sys.argv[2:5])
    else:
        count(sys.argv[2])
