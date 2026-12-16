"""Experiment 3-15, extra readings of one cell (ground truth after the fact): the highest lift, how close a wrist came
to the box centre, the hand commands and how far the wrist was when a hand closed, why the planner refused commands
and why replies were invalid. Usage: python exp15_detail.py <cell folder>"""
import json, sys, collections, pathlib, re
import numpy as np
root = pathlib.Path(sys.argv[1])
def rows(p):
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.is_file() else []
refused, hands, lifts, wrist_min, accepted_reach, invalid = collections.Counter(), collections.Counter(), [], [], 0, collections.Counter()
closes = []
for run in sorted(p for p in root.iterdir() if (p/'bridge-summary.json').is_file()):
    s = json.loads((run/'bridge-summary.json').read_text()); lifts.append(s['max_box_lift_m'])
    steps = rows(run/'bridge-steps.jsonl')
    box = np.array([x['box'] for x in steps]); wr = np.array([x['wrists'] for x in steps]); hd = np.array([x['hands'] for x in steps])
    d = np.linalg.norm(wr-box[:, None], axis=2)
    wrist_min.append(float(d.min()))
    for side in (0, 1):
        on = np.flatnonzero((hd[1:, side] >= .5) & (hd[:-1, side] < .5))+1
        closes += [round(float(d[i, side]), 3) for i in on]
    for c in rows(run/'loop'/'commands.jsonl'):
        if c['kind'] != 'end': continue
        if c['status'] == 'planner_refused':
            refused[re.sub(r'[-0-9.]+', '#', str(c.get('error')))[:110]] += 1
        elif c['type'] == 'hand_pose': accepted_reach += 1
    for c in rows(run/'loop'/'commands.jsonl'):
        if c['kind'] == 'start' and c['type'] == 'hand':
            cmd = c.get('command') or {}
            hands[json.dumps({k: cmd.get(k) for k in ('left', 'right')})] += 1
    for v in rows(run/'loop'/'vision.jsonl'):
        if v['kind'] == 'invalid': invalid[re.sub(r'[-0-9.]+', '#', str(v.get('error')))[:90]] += 1
pc = lambda xs: [round(float(q), 3) for q in np.percentile(xs, [10, 50, 90])] if len(xs) else None
print('max lift m p10/50/90, max:', pc(lifts), round(max(lifts), 3))
print('closest wrist-to-box-centre m over the run p10/50/90:', pc(wrist_min), 'episodes under 0.15:', sum(1 for x in wrist_min if x <= .15))
print('reaches carried out (not refused):', accepted_reach)
print('hand commands:', dict(hands)); print('wrist-to-box m when a hand closed:', sorted(closes))
print('refusals:'); [print('  ', n, k) for k, n in refused.most_common(8)]
print('invalid replies:'); [print('  ', n, k) for k, n in invalid.most_common(5)]
