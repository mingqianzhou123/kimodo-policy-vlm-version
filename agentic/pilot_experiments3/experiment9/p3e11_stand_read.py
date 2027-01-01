"""Experiment 3-11, stand still (A) vs fixed body motion (B): the readings written before the run (README of
experiment 9, design 2b67e97). Read-only on the run folders.

- Branch point: the end, in each replay, of the last kept command (p3e11-stand-cut.json's last_kept).
- Agreement at the branch point with the original: "holding" the same, box centre within 2 cm (original read at
  the same time).
- W = B's done + 2 s - B's branch point; A is read at A's branch point + W, B at B's done + 2 s.
- Holding = exp2_funnel's: both hands closed, box centre >= lifted_height_m (0.05 m) above its start.
- Main reading: holding at the window's end, A vs B paired, exact McNemar (two-sided).
- Extras: in A, the drop time (first moment holding fails for 0.5 s in a row); in B, the command running at the
  drop; the box centre's distance to the wrists' midpoint at the start and end of the window; forces and wrist
  distance at the branch point.
- First-pair check (coordinator): after done, no command in A; hands_closed unchanged and the wrists (in the
  robot's frame) still where they were.

Usage: p3e11_stand_read.py --cut p3e11-stand-cut.json --orig-prefix exp5eval-pp_box-vision_codex-vscx-
       --tags sa sb [--only g0r00] --out p3e11-stand-read.json
"""
import argparse
from math import comb
import json
from pathlib import Path

import numpy as np

LIFTED_M, HOLD_END_S = .05, .5


def lines(p):
    p = Path(p)
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


class Run:
    def __init__(self, folder):
        self.folder = Path(folder)
        loop = self.folder/'loop'
        self.steps = lines(loop/'steps.jsonl')
        self.T = np.array([s['time'] for s in self.steps])
        self.cmds = lines(loop/'commands.jsonl')
        scene = json.load(open(loop/'scene.json'))
        self.rest = next(o for o in scene['objects'] if o['name'] == 'box')['position'][2]
        done = loop/'done.json'
        self.done = json.load(open(done)).get('done_time') if done.exists() else None

    def at(self, t):
        return self.steps[min(int(np.searchsorted(self.T, t-1e-9)), len(self.steps)-1)]

    def box(self, s):
        return np.asarray(next(o for o in s['objects'] if o['name'] == 'box')['position'], float)

    def holding(self, s):
        return bool(all(s['hands_closed'][:2]) and self.box(s)[2]-self.rest >= LIFTED_M)

    def end_of(self, index):
        return next((c for c in self.cmds if c['kind'] == 'end' and c['index'] == index), None)

    def start_of(self, index):
        return next((c for c in self.cmds if c['kind'] == 'start' and c['index'] == index), None)

    def running(self, t):
        cur = None
        for c in self.cmds:
            if c['kind'] == 'start' and c['time'] <= t+1e-9:
                cur = c
        if cur is None:
            return 'none'
        e = self.end_of(cur['index'])
        return f"#{cur['index']} {cur['type']}" + ('' if e is None or e['time'] >= t-1e-9 else ' (ended)')

    def drop(self, t0, t1):
        """First moment in (t0, t1] from which holding fails for HOLD_END_S in a row."""
        start = None
        for s in self.steps:
            if s['time'] <= t0 or s['time'] > t1+1e-9:
                continue
            if not self.holding(s):
                start = s['time'] if start is None else start
                if s['time']-start >= HOLD_END_S-1e-9:
                    return start
            else:
                start = None
        return None

    def rel(self, s):
        w = np.asarray(s['wrist_pos'], float)[:2]
        return float(np.linalg.norm(self.box(s)-w.mean(axis=0)))

    def wrists_in_root(self, s):
        q = s['root_quat']
        w, x, y, z = q
        R = np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                      [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
        return (np.asarray(s['wrist_pos'], float)[:2]-np.asarray(s['root_pos'], float)) @ R


def mcnemar(b, c):
    n = b+c
    return 1.0 if n == 0 else min(1.0, 2*sum(comb(n, i) for i in range(min(b, c)+1))/2**n)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cut', required=True)
    p.add_argument('--orig-prefix', required=True)
    p.add_argument('--tags', nargs=2, default=['sa', 'sb'])
    p.add_argument('--only', nargs='*')
    p.add_argument('--out', required=True)
    a = p.parse_args()
    rows = []
    for c in json.load(open(a.cut)):
        k = c['episode']
        if not c['reaches'] or (a.only and k not in a.only):
            continue
        A = Run(f'p3e11eval-pp_box-replay-{a.tags[0]}-{k}')
        B = Run(f'p3e11eval-pp_box-replay-{a.tags[1]}-{k}')
        O = Run(f'{a.orig_prefix}{k}')
        row = {'episode': k, 'last_kept': c['last_kept']}
        tb = {}
        for name, r in (('A', A), ('B', B)):
            e = r.end_of(c['last_kept'])
            tb[name] = None if e is None else e['time']
            if tb[name] is None:
                row[f'{name}_problem'] = 'last kept command has no end record'
                continue
            s, so = r.at(tb[name]), O.at(tb[name])
            row[f'{name}_branch'] = {
                't': round(tb[name], 2), 'holding': r.holding(s), 'orig_holding': O.holding(so),
                'box_vs_orig_cm': round(100*float(np.linalg.norm(r.box(s)-O.box(so))), 2),
                'hand_force_n': [round(x, 1) for x in s.get('hand_force_n') or []],
                'box_contact_n': [round(s['box_contact'][x], 1) for x in ('left_n', 'right_n', 'robot_other_n')],
                'wrist_gap_m': round(float(np.linalg.norm(np.subtract(*s['wrist_pos'][:2]))), 3)}
            row[f'{name}_branch']['agrees'] = bool(row[f'{name}_branch']['holding'] == row[f'{name}_branch']['orig_holding']
                                                  and row[f'{name}_branch']['box_vs_orig_cm'] <= 2.0)
        if tb['A'] is None or tb['B'] is None or B.done is None:
            row['readable'] = False
            rows.append(row)
            print(json.dumps(row))
            continue
        W = B.done+2.0-tb['B']
        row['W_s'] = round(W, 2)
        # B's two added commands
        added = []
        for i in (1, 2):
            st, en = B.start_of(c['last_kept']+i), B.end_of(c['last_kept']+i)
            added.append({'type': None if st is None else st['type'], 'status': None if en is None else en.get('status'),
                          'start': None if st is None else round(st['time'], 2), 'end': None if en is None else round(en['time'], 2)})
        row['B_added'] = added
        tA_end = tb['A']+W
        row['A_log_long_enough'] = bool(A.T[-1] >= tA_end-1e-9)
        row['A_end'] = {'t': round(tA_end, 2), 'holding': A.holding(A.at(tA_end))}
        row['B_end'] = {'t': round(B.done+2.0, 2), 'holding': B.holding(B.at(B.done+2.0))}
        dA, dB = A.drop(tb['A'], tA_end), B.drop(tb['B'], B.done+2.0)
        row['A_drop_after_branch_s'] = None if dA is None else round(dA-tb['A'], 2)
        row['B_drop'] = None if dB is None else {'after_branch_s': round(dB-tb['B'], 2), 'during': B.running(dB)}
        row['rel_cm'] = {'A': [round(100*A.rel(A.at(tb['A'])), 1), round(100*A.rel(A.at(tA_end)), 1)],
                         'B': [round(100*B.rel(B.at(tb['B'])), 1), round(100*B.rel(B.at(B.done+2.0)), 1)]}
        # first-pair checks on A: no command after done, hands state and wrists (robot frame) unchanged
        if A.done is not None:
            after = [x for x in A.cmds if x['kind'] == 'start' and x['time'] > A.done+1e-9]
            s0, s1 = A.at(A.done), A.at(tA_end)
            row['A_after_done'] = {'done': round(A.done, 2), 'commands_after': len(after),
                                   'hands_at_done': s0['hands_closed'][:2], 'hands_at_end': s1['hands_closed'][:2],
                                   'hands_changed': any(x['hands_closed'][:2] != s0['hands_closed'][:2] for x in A.steps
                                                        if A.done < x['time'] <= tA_end),
                                   'wrist_move_in_robot_frame_cm': [round(100*float(d), 1) for d in np.linalg.norm(
                                       A.wrists_in_root(s1)-A.wrists_in_root(s0), axis=1)]}
        row['readable'] = True
        rows.append(row)
        print(json.dumps(row))
    ok = [r for r in rows if r.get('readable')]
    a_ = {r['episode']: r['A_end']['holding'] for r in ok}
    b_ = {r['episode']: r['B_end']['holding'] for r in ok}
    TT = sum(a_[k] and b_[k] for k in a_)
    TF = [k for k in a_ if a_[k] and not b_[k]]
    FT = [k for k in a_ if b_[k] and not a_[k]]
    summary = {'readable': len(ok), 'A_holding': sum(a_.values()), 'B_holding': sum(b_.values()), 'TT': TT,
               'A_only': TF, 'B_only': FT, 'FF': len(ok)-TT-len(TF)-len(FT), 'p': mcnemar(len(TF), len(FT)),
               'disagree_at_branch': [r['episode'] for r in ok if not (r['A_branch']['agrees'] and r['B_branch']['agrees'])],
               'unreadable': [r['episode'] for r in rows if not r.get('readable')]}
    print('SUMMARY', json.dumps(summary))
    json.dump({'rows': rows, 'summary': summary}, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
