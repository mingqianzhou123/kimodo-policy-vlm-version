"""Experiment 3-11 step 1 on Arena (README "三、接触力门槛怎么定"): read the stop-on-contact threshold off development
runs of the reference (p3e9_orig) made with ``KVLA_HAND_FORCE_LOG=1`` and both switches off. Read-only over the run
folders; prints a table and the threshold.

"In the air" frames, per hand, chosen by the reference's command order and not by the force: the hand is open and the
episode is executing (a) the reference's first two ``hand_pose`` commands (``via`` and ``over``, which pass above the
table by design), or (b) a ``walk`` / ``turn`` command started before the first ``hand_pose``.
Threshold = ceil(max force over all in-the-air frames, both hands, all runs) + 1 N.
Also reported: frames where an open hand pushes on the box (``box_contact`` of that hand >= 1 N) and how many of those
read above the threshold; how many in-the-air frames read >= 0.05 N (the re-arm rule of 905f951 needs
0.2 s below 0.05 N); and the force while the open hands go down to ``pre`` (third ``hand_pose``), listed only.

Usage: p3e11_thr.py RUN_DIR [RUN_DIR ...]
"""
import json
import math
import sys
from pathlib import Path


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def windows(run):
    """[(label, start_time, end_time)] for the reference commands that matter here."""
    cmds = rows(Path(run)/'loop'/'commands.jsonl')
    starts = {r['index']: r for r in cmds if r.get('kind') == 'start'}
    ends = {r['index']: r for r in cmds if r.get('kind') == 'end'}
    out, hand_poses = [], 0
    for i in sorted(starts):
        s, e = starts[i], ends.get(i)
        if e is None:
            continue
        t0, t1 = s['time'], e['time']
        if s['type'] == 'hand_pose':
            hand_poses += 1
            label = {1: 'via', 2: 'over', 3: 'pre'}.get(hand_poses)
            if label:
                out.append((label, t0, t1))
        elif s['type'] in ('walk', 'turn') and hand_poses == 0:
            out.append(('walk/turn', t0, t1))
    return out


def main(runs):
    air_max, per = 0., []
    box_frames = box_above = 0
    pre_forces = []
    all_box = []
    for run in runs:
        steps = rows(Path(run)/'loop'/'steps.jsonl')
        if not steps or 'hand_force_n' not in steps[0]:
            sys.exit(f'{run}: steps.jsonl has no hand_force_n (KVLA_HAND_FORCE_LOG=1 not set?)')
        wins = windows(run)
        stats = {}
        for st in steps:
            t, forces, closed = st['time'], st['hand_force_n'], st.get('hands_closed') or [False, False]
            label = next((w[0] for w in wins if w[1] <= t <= w[2]), None)
            for h, side in enumerate(('left', 'right')):
                if closed[h]:
                    continue
                f = float(forces[h])
                box_n = float((st.get('box_contact') or {}).get(f'{side}_n') or 0.)
                if box_n >= 1.:
                    all_box.append(f)
                if label in ('via', 'over', 'walk/turn'):
                    stats.setdefault(label, [0, 0., 0, 0])
                    stats[label][0] += 1
                    stats[label][1] = max(stats[label][1], f)
                    stats[label][2] += f > 0
                    stats[label][3] += f >= .05
                    air_max = max(air_max, f)
                elif label == 'pre':
                    pre_forces.append(f)
        per.append((Path(run).name, stats, len(steps)))
    threshold = math.ceil(air_max) + 1 if air_max > 0 else 1
    for name, stats, n in per:
        print(name, f'steps {n}', ' | '.join(f'{k}: {v[0]} frames, max {v[1]:.3f} N, >0 in {v[2]}, >=0.05 N in {v[3]}' for k, v in stats.items()))
    print(f'AIR max over all runs and both hands: {air_max:.4f} N -> threshold ceil + 1 = {threshold} N')
    above = sum(f > threshold for f in all_box)
    print(f'OPEN HAND ON BOX (box_contact >= 1 N): {len(all_box)} frames, {above} read above {threshold} N')
    if pre_forces:
        pf = sorted(pre_forces)
        print(f'PRE (open hands going down beside the box): {len(pf)} frames, max {pf[-1]:.3f} N, '
              f'>0 in {sum(f > 0 for f in pf)}, above threshold {sum(f > threshold for f in pf)}')
    print('THRESHOLD', threshold)


if __name__ == '__main__':
    main(sys.argv[1:])
