"""Experiment 3-11 step 1 (b) / (c) on Arena (README of experiment 9, section on experiment 11, "四"): per episode,
the same two readings on the original self-perception episode and on its replay, with the failure re-read's own
functions (p3e9_xtask.py, unchanged):

- knocked before closing: from the first logged step to the first executed closing command, the box turned > 45 deg or
  moved > 9.95 cm (README 0a7df35; ``p3e9_xtask.pregrasp``);
- picked up: t_c = first record with a closed hand pushing the box >= 1 N; the lift command = the first executed hand
  pose / pelvis height / torso pitch command after t_c that raises the closed hands >= 1 cm (134825c's f,
  ``p3e9_xtask.lift_reading``); picked = between the lift command's start and 2 s after its end some record "holds"
  (both hands closed, box >= 5 cm above its rest; pilot 3 experiment 2's ``holding``), and the record nearest 2 s
  after the lift's end still holds. No t_c or no lift command: not picked. A log that ends before that moment is read
  at its last record and flagged.

Also per replay: refused commands (original vs replay) and, when the switches were on, stops, "did not get going"
(stopped < 1 cm from the command's start), re-arms and grip-hold rewrites (p3e11_switches.read).
Read-only. Prints one row per episode and the summary; ``--out`` keeps the rows (on the dev box).

Usage: p3e11_b.py --orig-prefix exp5eval-pp_box-vision_codex-vscx- --replay-prefix p3e11eval-pp_box-replay-b0- [--out F]
"""
import argparse
import glob
import json
from pathlib import Path

import p3e9_xtask as xt
from p3e9_analysis import executed, window
from p3e11_switches import read as switches

DISTURB_DEG, DISTURB_CM = 45., 9.95
AFTER_S = 2.0


def reading(run, tools):
    from kimodo_vla.agent.episode_log import load_episode
    if not (Path(run)/'loop').is_dir():
        raise SystemExit(f'no run folder {run}')
    episode = load_episode(run)
    cut = xt.success('box', Path(run), episode, tools, None)
    pre = xt.pregrasp('box', run)
    cs = xt.contact_state('box', episode)
    lift = xt.lift_reading('box', episode, cs)
    out = {'run': Path(run).name, 'cut_success': cut, 'rot_deg': round(pre['rot_deg'], 1), 'move_cm': round(pre['move_cm'], 2),
           'closed_before': pre['closed'], 'disturbed': pre['rot_deg'] > DISTURB_DEG or pre['move_cm'] > DISTURB_CM,
           't_c': None if cs is None else round(cs['t_c'], 2), 'lift': None, 'picked': False, 'flag': None,
           'refused': sum(not executed(c) for c in episode['commands']), 'commands': len(episode['commands'])}
    if lift is None:
        return out
    steps = episode['steps']
    hold, _closed = xt.holding_fn('box', episode, cs['hands'], tools)
    t_end = lift['end']   # end_time() of the lift command (its start if it has no end record)
    t_read = t_end + AFTER_S
    if steps[-1]['time'] < t_read - 1e-9:
        out['flag'] = f'log ends {t_read-steps[-1]["time"]:.2f} s before lift end + 2 s'
    seen = any(hold(s) for s in window(steps, lift['time'], t_read))
    still = hold(xt.nearest(steps, t_read))
    out.update(lift={'index': lift['index'], 'type': lift['type'], 'time': round(lift['time'], 2), 'end': round(t_end, 2),
                     'height_cm': round(lift['height_cm'], 1)},
               picked=bool(seen and still), held_any=bool(seen), held_at_2s=bool(still))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--orig-prefix', required=True)
    p.add_argument('--replay-prefix', required=True)
    p.add_argument('--runs', default=str(xt.RUNS))
    p.add_argument('--out')
    a = p.parse_args()
    tools = {}
    rows = []
    for rep in sorted(glob.glob(f'{a.runs}/{a.replay_prefix}g?r??')):
        key = rep[-5:]   # g<group>r<repeat>, e.g. g0r00
        orig = f'{a.runs}/{a.orig_prefix}{key}'
        o, r = reading(orig, tools), reading(rep, tools)
        sw = switches(rep, ['via', 'over', 'pre', 'squeeze', 'lift'])
        r['switches'] = {'stops': len(sw['stops']), 'not_started': sum(s['from_start_cm'] is not None and s['from_start_cm'] < 1
                                                                       for s in sw['stops']),
                         'rearmed': sw['rearmed'], 'squeeze': len(sw['squeeze']), 'rewritten': sw['rewritten'],
                         'stop_outside_cmd': sum(not s['inside_cmd'] for s in sw['stops'])}
        rows.append({'episode': key, 'orig': o, 'replay': r})
        print(key, '| orig picked', o['picked'], 'disturbed', o['disturbed'], f"({o['rot_deg']} deg, {o['move_cm']} cm)",
              'lift', (o['lift'] or {}).get('index'), o['flag'] or '',
              '| replay picked', r['picked'], 'disturbed', r['disturbed'], f"({r['rot_deg']} deg, {r['move_cm']} cm)",
              'lift', (r['lift'] or {}).get('index'), r['flag'] or '',
              '| refused', o['refused'], '->', r['refused'], '| cut success', o['cut_success'], '->', r['cut_success'],
              '| switches', json.dumps(r['switches']))
    n = len(rows)
    agree = sum(x['orig']['picked'] == x['replay']['picked'] for x in rows)
    agree_d = sum(x['orig']['disturbed'] == x['replay']['disturbed'] for x in rows)
    tab = {(po, pr): sum(x['orig']['picked'] == po and x['replay']['picked'] == pr for x in rows)
           for po in (True, False) for pr in (True, False)}
    print(f'SUMMARY episodes {n} | picked agree {agree}/{n} | picked orig {sum(x["orig"]["picked"] for x in rows)} '
          f'replay {sum(x["replay"]["picked"] for x in rows)} | 2x2 (orig,replay) TT {tab[(True, True)]} TF {tab[(True, False)]} '
          f'FT {tab[(False, True)]} FF {tab[(False, False)]} | disturbed orig {sum(x["orig"]["disturbed"] for x in rows)} '
          f'replay {sum(x["replay"]["disturbed"] for x in rows)} agree {agree_d}/{n} | refused orig '
          f'{sum(x["orig"]["refused"] for x in rows)} replay {sum(x["replay"]["refused"] for x in rows)} | '
          f'cut success orig {sum(bool(x["orig"]["cut_success"]) for x in rows)} replay '
          f'{sum(bool(x["replay"]["cut_success"]) for x in rows)} | flags {sum(bool(x["orig"]["flag"]) + bool(x["replay"]["flag"]) for x in rows)}')
    tot = {k: sum(x['replay']['switches'][k] for x in rows) for k in rows[0]['replay']['switches']} if rows else {}
    print('SWITCHES', json.dumps(tot))
    if a.out:
        Path(a.out).write_text(json.dumps(rows, indent=1))


if __name__ == '__main__':
    main()
