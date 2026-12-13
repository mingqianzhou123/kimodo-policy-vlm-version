"""Experiment 3-11 step 2, the mechanism readings aligned with 3-10 (README of experiment 9, section "五", written in
03020cc before the run): for every stop on contact, the first thing the model did next.

- the model's next decision is the first model call (``loop/vision.jsonl``: measure requests and commands, in call
  order) made at or after the end of the stopped command. vision.jsonl keeps the observation's clock (``time_s``);
  the loop's clock is ``vlm.jsonl``'s ``time``; their offset is read per episode from vlm.jsonl (time - observation
  time_s), checked constant (printed);
- classes: a measure request -> 'measure'; a hand_pose whose stopped hand's target is within 2 cm of the stopped
  command's target for that hand -> 'same target'; another hand_pose (target moved > 2 cm, or the other hand only) ->
  'new target'; a hand command closing a hand -> 'close'; any other command -> 'other'; no call after it -> 'none'.
  Invalid replies (kind 'invalid') are skipped: the model is asked again. A command the planner then refused still
  counts as what the model sent;
- also: stops that did not get going (< 1 cm from the command's start), and closes that met / did not meet the grip
  hold's squeeze condition (grip-hold.jsonl squeeze applied true / false).
Read-only. Usage: p3e11_after_stop.py RUN...
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

SAME_M = .02


def jsonl(path):
    p = Path(path)
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def classify(call, stop, target):
    if call is None:
        return 'none'
    if call.get('kind') == 'measure':
        return 'measure'
    cmd = call.get('command') or {}
    kind = cmd.get('type')
    if kind == 'hand_pose':
        hands = cmd.get('hands') or {}
        h = hands.get(stop['side'])
        if isinstance(h, dict) and h.get('position') is not None and target is not None:
            return 'same target' if float(np.linalg.norm(np.subtract(h['position'], target))) <= SAME_M else 'new target'
        return 'new target'
    if kind == 'hand' and 'close' in (cmd.get('left'), cmd.get('right')):
        return 'close'
    return 'other'


def episode(run):
    loop = Path(run)/'loop'
    guard = [e for e in jsonl(loop/'contact-guard.jsonl') if e.get('event') == 'stop']
    grip = [e for e in jsonl(loop/'grip-hold.jsonl') if e.get('event') == 'squeeze']
    calls = [c for c in jsonl(loop/'vision.jsonl') if c.get('kind') != 'invalid']
    vlm = jsonl(loop/'vlm.jsonl')
    offsets = sorted({round(v['time']-v['observation']['time_s'], 3) for v in vlm if v.get('observation')})
    off = offsets[0] if offsets else 0.
    cmds = jsonl(loop/'commands.jsonl')
    starts = {r['index']: r for r in cmds if r['kind'] == 'start'}
    ends = {r['index']: r for r in cmds if r['kind'] == 'end'}
    out = []
    for s in guard:
        c = s.get('command')
        end_t = (ends.get(c) or {}).get('time', s['time'])
        target = (((starts.get(c) or {}).get('command') or {}).get('hands') or {}).get(s['side'], {})
        target = target.get('position') if isinstance(target, dict) else None
        nxt = next((k for k in calls if k['time_s'] >= end_t-off-1e-6), None)
        out.append({'time': round(s['time'], 2), 'command': c, 'side': s['side'],
                    'from_start_cm': None if s.get('from_start_m') is None else round(100*s['from_start_m'], 1),
                    'next': classify(nxt, s, target), 'next_cmd': (nxt or {}).get('command')})
    return {'run': Path(run).name, 'offsets': offsets, 'stops': out,
            'squeeze_applied': sum(bool(e.get('applied')) for e in grip), 'squeeze_not_applied': sum(not e.get('applied') for e in grip)}


def main():
    tot, rows = Counter(), []
    for run in sys.argv[1:]:
        r = episode(run)
        rows.append(r)
        tot.update(s['next'] for s in r['stops'])
        tot['stops'] += len(r['stops'])
        tot['not_started'] += sum(s['from_start_cm'] is not None and s['from_start_cm'] < 1 for s in r['stops'])
        tot['squeeze_applied'] += r['squeeze_applied']
        tot['squeeze_not_applied'] += r['squeeze_not_applied']
        print(r['run'], '| offsets', r['offsets'], '| stops', [(s['command'], s['side'], s['from_start_cm'], s['next']) for s in r['stops']],
              '| squeeze applied', r['squeeze_applied'], 'not', r['squeeze_not_applied'])
    print('TOTAL', json.dumps(dict(tot)), 'episodes', len(rows))


if __name__ == '__main__':
    main()
