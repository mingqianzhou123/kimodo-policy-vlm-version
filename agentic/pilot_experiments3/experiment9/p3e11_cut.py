"""Experiment 3-11, truncated replays (coordinator 12-13 ~18:00, to have R1-R3 tonight; README of experiment 9, "八"):
the readings stop at "the first lift command's end + 2 s" (R1, R2; R3: the first closing command's end + 2 s), so the
replay need not play the carrying and placing. For each original episode this writes a truncated copy of its
``loop/commands.jsonl`` (the only file 3-10's replay source reads, exp11_replay.py, unchanged): every command started
at or before the cut time t_cut, plus the first command started after it (one command past the window), then the
replay says done. Refused commands stay in, as in the full replay.

- lift: t_cut = the lift command's end + 2 s, the lift as in (b) (p3e11_b.reading: 134825c's f on the original);
- close: t_cut = the first executed closing command's end + 2 s (the command p3e9_xtask.pregrasp stops at);
- an episode without that command in the original (no lift / no close) is not truncated: its map points to the
  original folder (full replay), listed as such.

Writes <out>/<original name>/loop/commands.jsonl, a replay map {replay run name: source folder} and a table
(episode, cut index, t_cut, commands kept / total). Read-only on the originals.

Usage: p3e11_cut.py --mode lift|close --orig-prefix exp5eval-pp_box-vision_codex-vscx- --tag r2 --out DIR
       [--only g0r08 ...]   (restrict the map to these episodes)
"""
import argparse
import glob
import json
from pathlib import Path

import p3e9_xtask as xt
from p3e9_analysis import end_time, executed
from p3e11_b import reading, AFTER_S


def first_close(episode):
    return next((c for c in episode['commands'] if executed(c) and xt.closes(c)), None)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['lift', 'close'], required=True)
    p.add_argument('--orig-prefix', required=True)
    p.add_argument('--tag', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--runs', default=str(xt.RUNS))
    p.add_argument('--only', nargs='*')
    a = p.parse_args()
    from kimodo_vla.agent.episode_log import load_episode
    out, tools, mapping, table = Path(a.out), {}, {}, []
    for orig in sorted(glob.glob(f'{a.runs}/{a.orig_prefix}g?r??')):
        key = orig[-5:]
        if a.only and key not in a.only:
            continue
        name = f'p3e11eval-pp_box-replay-{a.tag}-{key}'
        episode = load_episode(orig)
        if a.mode == 'lift':
            lift = reading(orig, tools)['lift']
            t_cut = None if lift is None else lift['end'] + AFTER_S
        else:
            c = first_close(episode)
            t_cut = None if c is None else end_time(c) + AFTER_S
        rows = [json.loads(l) for l in (Path(orig)/'loop'/'commands.jsonl').read_text().splitlines() if l.strip()]
        starts = sorted((r for r in rows if r['kind'] == 'start'), key=lambda r: r['index'])
        if t_cut is None:
            mapping[name] = orig
            table.append({'episode': key, 'cut': None, 'kept': len(starts), 'total': len(starts), 'full': True})
            print(key, 'no', a.mode, 'command in the original: full replay', len(starts), 'commands')
            continue
        within = [r['index'] for r in starts if r['time'] <= t_cut + 1e-9]
        after = [r['index'] for r in starts if r['time'] > t_cut + 1e-9]
        keep = set(within + after[:1])
        assert sorted(keep) == list(range(min(keep), max(keep)+1)), f'{key}: kept indices not consecutive'
        dest = out/Path(orig).name/'loop'
        dest.mkdir(parents=True, exist_ok=True)
        (dest/'commands.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows if r['index'] in keep))
        mapping[name] = str(out/Path(orig).name)
        table.append({'episode': key, 'cut': max(keep), 't_cut': round(t_cut, 2), 'kept': len(keep), 'total': len(starts),
                      'full': not after})
        print(key, 'cut after command', max(keep), f't_cut {t_cut:.2f}', 'kept', len(keep), 'of', len(starts))
    Path(a.runs, f'p3e11-replaymap-{a.tag}.json').write_text(json.dumps(mapping, indent=1))
    Path(a.runs, f'p3e11-cut-{a.tag}.json').write_text(json.dumps(table, indent=1))
    print('MAP', len(mapping), 'truncated', sum(not t['full'] for t in table), 'full', sum(t['full'] for t in table))


if __name__ == '__main__':
    main()
