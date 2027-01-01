"""Experiment 3-11, stand still (A) vs fixed body motion (B) (README of experiment 9, design 2b67e97, coordinator
12-13 after 22:00): the replay data for both branches. No model is called and 3-10's replay source is unchanged: it
reads only the ``start`` records of ``loop/commands.jsonl``, so each branch gets its own copy of that file.

- The moment: 3-2's funnel stage 3 on the original (``held_2s_from`` + 2.0 s, exp2_funnel.funnel, run on the
  original episodes: ``p3e11-s2-funnel.json`` cell vscx). Episodes that never reach it are left out (listed).
- Kept: every original command started at or before the moment (refused ones too), i.e. up to the command that
  contains it.
- A: the kept commands only; the replay then says done (the launcher's --done-tail-s gives the idle run).
- B: the kept commands, then the reference script p3e9_orig's first two carrying commands after the lift,
  {"type": "walk", "forward_m": -0.35, "left_m": 0.0} and {"type": "turn", "left_deg": 45.0}; then done.

Writes <out>/<tag>/<original name>/loop/commands.jsonl for tags A and B, the maps p3e11-replaymap-<tag>.json
{replay run name: source folder}, an episodes file with the episodes that reach the moment, and a table
p3e11-stand-cut.json. Read-only on the originals.

Usage: p3e11_stand.py --funnel p3e11-s2-funnel.json --cell vscx --orig-prefix exp5eval-pp_box-vision_codex-vscx-
       --episodes exp3eval-pp_box-episodes-sub30.json --out DIR [--tags sa sb] [--runs RUNS]
"""
import argparse
import json
from pathlib import Path

B_EXTRA = [{'type': 'walk', 'forward_m': -0.35, 'left_m': 0.0}, {'type': 'turn', 'left_deg': 45.0}]
HOLD_S = 2.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--funnel', required=True)
    p.add_argument('--cell', required=True)
    p.add_argument('--orig-prefix', required=True)
    p.add_argument('--episodes', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--tags', nargs=2, default=['sa', 'sb'])
    p.add_argument('--runs', default='.')
    a = p.parse_args()
    runs, out = Path(a.runs), Path(a.out)
    fun = json.load(open(runs/a.funnel))[a.cell]
    eps = json.load(open(runs/a.episodes))
    table, maps, keep_eps = [], {t: {} for t in a.tags}, []
    for k in sorted(fun):
        f = fun[k]
        if not f['stages']['held_2s']:
            table.append({'episode': k, 'reaches': False})
            print(k, 'never held 2 s: left out')
            continue
        moment = f['held_2s_from']+HOLD_S
        orig = runs/f'{a.orig_prefix}{k}'
        rows = [json.loads(l) for l in (orig/'loop'/'commands.jsonl').read_text().splitlines() if l.strip()]
        starts = sorted((r for r in rows if r['kind'] == 'start'), key=lambda r: r['index'])
        kept = [r for r in starts if r['time'] <= moment+1e-9]
        idx = [r['index'] for r in kept]
        assert idx == list(range(idx[0], idx[0]+len(idx))), f'{k}: kept indices not consecutive'
        last = kept[-1]
        last_end = next((r['time'] for r in rows if r['kind'] == 'end' and r['index'] == last['index']), None)
        for tag, extra in zip(a.tags, ([], B_EXTRA)):
            recs = list(kept)
            for i, c in enumerate(extra):
                recs.append({'kind': 'start', 'index': last['index']+1+i, 'type': c['type'], 'time': None, 'command': c,
                             'source_call': None, 'added': 'p3e11_stand branch B (p3e9_orig carrying commands)'})
            dest = out/tag/orig.name/'loop'
            dest.mkdir(parents=True, exist_ok=True)
            (dest/'commands.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in recs))
            maps[tag][f'p3e11eval-pp_box-replay-{tag}-{k}'] = str(out/tag/orig.name)
        g, r = int(k[1]), int(k[3:])
        keep_eps.append(next(e for e in eps if e['group_seed'] == g and e['repeat_idx'] == r))
        table.append({'episode': k, 'reaches': True, 'moment': round(moment, 2), 'last_kept': last['index'],
                      'last_kept_type': last['type'], 'last_kept_end_orig': None if last_end is None else round(last_end, 2),
                      'kept': len(kept), 'total': len(starts)})
        print(k, f'moment {moment:.2f} kept {len(kept)} of {len(starts)} (last #{last["index"]} {last["type"]}, '
                 f'ends {last_end:.2f} in the original)')
    for tag in a.tags:
        (runs/f'p3e11-replaymap-{tag}.json').write_text(json.dumps(maps[tag], indent=1))
    (runs/'p3e11-episodes-stand.json').write_text(json.dumps(keep_eps, indent=1))
    (runs/'p3e11-stand-cut.json').write_text(json.dumps(table, indent=1))
    print('REACH', len(keep_eps), 'LEFT OUT', [t['episode'] for t in table if not t['reaches']])


if __name__ == '__main__':
    main()
