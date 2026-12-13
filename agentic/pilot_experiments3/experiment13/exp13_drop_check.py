"""Experiment 3-13, box cells (added 12-13 23:55 at the coordinator's request): are the "dropped" episodes (direct
cause 4 under A: the last held segment ended with the hands still closed and the box gone, never held again) really
drops, or set-downs read as drops because A's height test (box >= 5 cm above its start) broke first? Same check as
exp13_carry_release.py: for the release that ends the last held segment, whether a hand-open command started between
0.5 s before and 3 s after, and where the box is 2 s later (floor / on a surface / still up; over the target layer;
forces on it).

    python exp13_drop_check.py READER_JSON CELL=RUN_ROOT_PREFIX [CELL=...]
      e.g. p3e13-s2cx-plus.json vscx=$R/exp5eval-pp_box-vision_codex-vscx- s2cx=$R/p3e11eval-pp_box-vision_codex-s2cx-
"""
import collections
import json
import sys

import numpy as np


def obj_pos(s):
    o = s['objects']
    o = o[0] if isinstance(o, list) else next(iter(o.values()))
    return o['position']


def main(path, specs):
    from kimodo_vla.agent.episode_log import load_episode
    data = json.load(open(path))
    for spec in specs:
        cell, prefix = spec.split('=', 1)
        c, ex, kinds = collections.Counter(), collections.defaultdict(list), collections.Counter()
        rows = data[cell]
        dropped = [r for r in rows if str(r['A'].get('cause_v2', '')).startswith('4')]
        for r in dropped:
            run = prefix+r['ep']
            steps = [json.loads(l) for l in open(run+'/loop/steps.jsonl')]
            scene = json.load(open(run+'/loop/scene.json'))
            objs = scene.get('objects') or []
            objs = objs if isinstance(objs, list) else [dict(v, name=k) for k, v in objs.items()]
            layer = next((o for o in objs if o.get('name') == 'shelf_target_layer'), None)
            half = float((objs[0].get('size') or [.21]*3)[2])/2 if objs else .105
            cmds = load_episode(run)['commands']
            t = np.array([s['time'] for s in steps])
            z0 = obj_pos(steps[0])[2]
            rel = r['A']['releases'][-1]
            t0 = rel['time']
            j = min(int(np.searchsorted(t, t0+2.)), len(t)-1)
            w = [s for s in steps if t[j]-.1 <= s['time'] <= t[j]+.1] or [steps[j]]
            med = lambda k: float(np.median([s['box_contact'][k] for s in w]))
            pos = obj_pos(steps[j])
            dz = 100*(pos[2]-z0)
            over = bool(layer and layer['min'][0] <= pos[0] <= layer['max'][0] and layer['min'][1] <= pos[1] <= layer['max'][1])
            op = [float(x['time'])-t0 for x in cmds if x['type'] == 'hand'
                  and 'open' in (x['command'].get('left'), x['command'].get('right')) and t0-.5 <= float(x['time']) <= t0+3]
            opened = bool(op)
            gap = 100*(pos[2]-half-layer['min'][2]) if layer else float('nan')
            where = 'floor' if dz < -30 else ('still up' if dz >= 5 else 'surface')
            hands = med('left_n') + med('right_n')
            key = (rel['running']['cat'], 'open cmd' if opened else 'no open cmd', where,
                   'over layer' if over else '-', 'hands touch' if hands >= 1 else 'hands off')
            ext = med('external_n')
            if dz < -30:
                kind = 'a floor'
            elif hands >= 1 and ext < 1:
                kind = 'b still in the hands, below 5 cm'
            elif hands >= 1:
                kind = 'c on a surface, hands still squeezing'
            elif rel['running']['cat'] in ('放低', '骨盆高度', '张手'):
                kind = 'd on a surface, hands off, while lowering'
            else:
                kind = 'e on a surface, hands off, during ' + rel['running']['cat']
            kinds[kind] += 1
            key = (kind,) + key
            c[key] += 1
            ex[key].append(f"{r['ep']}@{t0:.1f}(dz {dz:+.0f}, board {gap:+.0f} cm, ext {med('external_n'):.1f}, hands {hands:.1f}, other {med('robot_other_n'):.1f} N"
                           + (f", open +{op[0]:.1f}s" if op else '') + ')')
        print(f'== {cell}: dropped (A, cause v2 = 4) {len(dropped)} of {len(rows)} | ' + ', '.join(f'{k} {v}' for k, v in sorted(kinds.items())))
        for k, v in c.most_common():
            print(v, k, ex[k])


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
