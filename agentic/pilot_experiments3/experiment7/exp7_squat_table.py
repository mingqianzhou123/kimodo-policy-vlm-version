"""Experiment 7, step 1: the squat table from the probe episodes' logs (one row per pelvis height x lean).

    python agentic/pilot_experiments3/experiment7/exp7_squat_table.py <runs>/p3e7dev-pp_box-squat_h*-<tag>-s90000 [--json out.json]

Reads only loop/commands.jsonl and loop/steps.jsonl. Definitions are in experiment7/README.md (step 1).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))   # the repository root (kimodo_vla)
GRASP = json.loads((HERE.parents[1]/'configs'/'grasp-loop.json').read_text())['policy']
WRIST_ABOVE_CENTRE = GRASP['fist_centre_m']*np.sin(np.radians(GRASP['wrist_pitch_down_deg']))   # pre: wrist above box centre
WRIST_BEHIND_CENTRE = GRASP['fist_centre_m']*np.cos(np.radians(GRASP['wrist_pitch_down_deg']))  # ... and behind it (square box)
PROBE_BOX_Z, PROBE_AHEAD = (.555, .405, .33, .255, .18, .105), (.30, .35, .40, .45)   # exp7_scripted.py + step 2's B cells
ARRIVAL_M, ARRIVAL_DEG, DRIFT_M, CONTACT_N, STEP_M = .05, 20., .05, 5., .03


def lines(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()] if Path(path).exists() else []


def angle(a, b):
    r = np.asarray(a, float).T@np.asarray(b, float)
    return float(np.degrees(np.arccos(np.clip((np.trace(r)-1.)/2., -1., 1.))))


def box_z_of(target):
    """Imaginary box centre height of a probe reach (mean of the two wrist targets' heights)."""
    z = np.mean([w['position'][2] for w in target['wrists'].values()])
    return round(float(z-WRIST_ABOVE_CENTRE), 3)


def box_ahead_of(target, start_x):
    """Imaginary box centre ahead (+x) of where the pelvis stood at the start (the probe faces +x; square box)."""
    x = np.mean([w['position'][0] for w in target['wrists'].values()])
    return round(float(x+WRIST_BEHIND_CENTRE-start_x), 3)


def goals_of(start):
    """Wrist targets of a hand_pose start record: the planner's target, or (refused: no target) the command itself."""
    if (start.get('target') or {}).get('wrists'):
        return start['target']['wrists']
    from kimodo_vla.agent.commands import wrist_rotation
    return {s: {'position': h['position'], 'rotation': wrist_rotation(s, h['palm'], h['fingers']).tolist()}
            for s, h in start['command']['hands'].items()}


def is_rung(z, ahead):
    return (any(abs(z-r) < 5e-3 for r in PROBE_BOX_Z) and any(abs(ahead-d) < 1e-2 for d in PROBE_AHEAD))


def cells(run):
    """Rows for one probe episode: one per lean x distance (a ladder), in the order played."""
    loop = Path(run)/'loop'
    commands, steps = lines(loop/'commands.jsonl'), lines(loop/'steps.jsonl')
    starts = {c['index']: c for c in commands if c['kind'] == 'start'}
    ends = {c['index']: c for c in commands if c['kind'] == 'end'}
    order = sorted(starts)
    if not order:
        return []
    first_height = next((starts[i] for i in order if starts[i]['type'] == 'pelvis_height'), starts[order[0]])
    start_x = first_height['measured']['root'][0]   # after the probe's stance-collecting walk
    feet0 = next((s['feet_pos'] for s in steps if s.get('feet_pos') and s['time'] >= first_height['time']), None)

    def window(t0, t1):
        return [s for s in steps if t0 <= s['time'] < (t1 if t1 is not None else float('inf'))]

    height, lean = {'commanded': None}, {'pitch': 0., 'end': None}
    rows, row, last_goals = [], None, None
    for k, i in enumerate(order):
        start, end = starts[i], ends.get(i)
        nxt = starts[order[k+1]]['time'] if k+1 < len(order) else None
        kind = start['type']
        if kind == 'pelvis_height':
            if height['commanded'] is not None:   # the final stand-up
                if row is not None:
                    rows.append(close(row, steps, start['time'], start_x, feet0))
                    row = None
                continue
            stay = window(end['time'], nxt) if end else []
            height = {'commanded': start['command']['height_m'], 'status': end and end['status'],
                      'reference_end': end and end['reference']['pelvis_height_m'],
                      'measured_end': end and end['measured']['pelvis_height_m'],
                      'measured_mean': float(np.mean([s['root_pos'][2] for s in stay])) if stay else None,
                      'error': end and end.get('error')}
            continue
        if kind == 'torso_pitch':
            if row is not None:
                rows.append(close(row, steps, start['time'], start_x, feet0))
                row = None
            lean = {'pitch': start['command']['pitch_deg'], 'end': end}
            continue
        if kind == 'hand_pose':
            goals = goals_of(start)
            z, ahead = box_z_of({'wrists': goals}), box_ahead_of({'wrists': goals}, start_x)
            if not is_rung(z, ahead):   # the rest pose after a ladder
                if row is not None:
                    row['rest'] = end['status'] if end else None
                    rows.append(close(row, steps, nxt, start_x, feet0))
                    row = None
                last_goals = None
                continue
            if row is None or abs(row['ahead_m']-ahead) > 1e-2:
                if row is not None:
                    rows.append(close(row, steps, start['time'], start_x, feet0))
                row = new_row(height, lean['pitch'], lean['end'], start['time'], ahead)
            row['reaches'].append({'box_z': z, 'status': end['status'] if end else None, 'error': end and end.get('error'),
                                   'lean_retry_deg': (start.get('plan') or {}).get('lean_deg'), 'time': start['time']})
            last_goals = goals if end and end['status'] == 'completed' else None
            continue
        if kind == 'hand' and row is not None and row['reaches'] and last_goals is not None and end:
            entry = row['reaches'][-1]
            off = {}
            for side, goal in last_goals.items():
                m = end['measured']['wrists'][side]
                off[side] = [float(np.linalg.norm(np.subtract(m['position'], goal['position']))), angle(m['rotation'], goal['rotation'])]
            entry['wrist_off'] = off
            entry['wrist_z'] = {s: end['measured']['wrists'][s]['position'][2] for s in off}
            entry['torso_pitch_deg'] = end['measured']['torso_pitch_deg']
            entry['arrived'] = all(d <= ARRIVAL_M and a <= ARRIVAL_DEG for d, a in off.values())
            last_goals = None
    if row is not None:
        rows.append(close(row, steps, None, start_x, feet0))
    return rows


def new_row(height, pitch, end, t0, ahead):
    return {'height': height, 'pitch_commanded': pitch, 'ahead_m': ahead, 'rest': None,
            'pitch_status': end['status'] if end else None, 'pitch_error': end.get('error') if end else None,
            'pitch_measured_end': end['measured']['torso_pitch_deg'] if end else None,
            'pelvis_measured_end_of_lean': end['measured']['pelvis_height_m'] if end else None,
            't0': t0, 'reaches': []}


def close(row, steps, t1, start_x, feet0):
    span = [s for s in steps if row['t0'] <= s['time'] < (t1 if t1 is not None else float('inf'))]
    arrived = [r['box_z'] for r in row['reaches'] if r.get('arrived')]
    failed = next((r for r in row['reaches'] if not r.get('arrived')), None)
    out = dict(row)
    out['t1'] = t1
    out['lowest_box_z_arrived'] = min(arrived) if arrived else None
    out['first_not_arrived'] = None if failed is None else {
        'box_z': failed['box_z'], 'why': 'planner_refused' if failed['status'] == 'planner_refused' else 'not arrived',
        'wrist_off': failed.get('wrist_off'), 'error': (failed.get('error') or '')[:200],
        'reason': refusal_reason(failed.get('error'))}
    out['lean_retries'] = sorted({r['lean_retry_deg'] for r in row['reaches'] if r.get('lean_retry_deg') is not None})
    zs = [min(r['wrist_z'].values()) for r in row['reaches'] if r.get('wrist_z')]
    out['lowest_wrist_z'] = min(zs) if zs else None
    if span:
        xy = np.array([s['root_pos'][:2] for s in span])
        out['drift_m'] = float(np.max(np.linalg.norm(xy-xy[0], axis=1)))
        out['max_tilt_deg'] = float(max(s.get('tilt_deg', 0.) for s in span))
        out['fallen'] = any(s.get('fallen') for s in span)
        touches = {}
        for s in span:
            for body, f in (s.get('other_contacts_n') or {}).items():
                if f >= CONTACT_N:
                    touches[body] = max(touches.get(body, 0.), float(f))
        out['other_contacts_n'] = touches
        out['pelvis_z_min'] = float(min(s['root_pos'][2] for s in span))
        out['pelvis_z_mean'] = float(np.mean([s['root_pos'][2] for s in span]))   # measured pelvis height over the cell
        out['pelvis_back_m'] = float(start_x-np.mean(xy[:, 0]))   # hips behind where the pelvis stood at the start
        feet = [s['feet_pos'] for s in span if s.get('feet_pos')]
        if feet and feet0:   # run_oracle.py --log-feet: how far either foot has moved on the ground since the start
            f = np.asarray(feet, float)[:, :, :2]
            out['foot_moved_m'] = float(np.max(np.linalg.norm(f-np.asarray(feet0, float)[None, :, :2], axis=2)))
            out['stepped'] = out['foot_moved_m'] > STEP_M
    out.pop('reaches_raw', None)
    return out


REASONS = {'HAND_REACH_LIMIT': '够不着（掌心离肩超过臂长）', 'HAND_POSE_UNREACHABLE': '姿态解不出'}


def refusal_reason(error):
    """HITCH's reason code in a refusal message (e.g. HAND_REACH_LIMIT), or None."""
    import re
    m = re.search(r'"reason": "(\w+)"', error or '')
    return m.group(1) if m else None


def table(rows):
    head = ('| 骨盆指令 m | 参考终态 / 格内实测均值 m | 实测 − 指令 cm | 前倾指令 ° | 实测躯干俯仰 ° | 箱子在脚前 m | 手够到的最低箱子中心 m '
            '| 第一次不行 | 手腕实测最低 m | 骨盆在格内漂移 cm | 骨盆后移 cm | 脚离开局位置最大 cm（迈步） | 最大倾角 ° | 摔倒（判定程序：骨盆 < 0.40 m 或倾角 > 60°） | 其他部位接触 |')
    out = [head, '|'+'---|'*15]
    for r in rows:
        h = r['height']
        fail = r['first_not_arrived']
        why = '—' if fail is None else (f"{fail['box_z']:.3f}：规划器拒收，{REASONS.get(fail.get('reason'), fail.get('reason') or '原因没记')}" if fail['why'] == 'planner_refused' else
                                         f"{fail['box_z']:.3f}：差 {max(d for d, _ in fail['wrist_off'].values())*100:.1f} cm / "
                                         f"{max(a for _, a in fail['wrist_off'].values()):.0f}°" if fail.get('wrist_off') else f"{fail['box_z']}：没量到")
        pitch = [x['torso_pitch_deg'] for x in r['reaches'] if x.get('torso_pitch_deg') is not None]
        f = lambda v, d=3: '—' if v is None else f'{v:.{d}f}'
        out.append('| '+' | '.join([
            f(h['commanded'], 2), f"{f(h.get('reference_end'))} / {f(r.get('pelvis_z_mean'))}",
            f((r['pelvis_z_mean']-h['commanded'])*100, 1) if r.get('pelvis_z_mean') is not None else '—',
            f(r['pitch_commanded'], 0)+('' if r.get('pitch_status') in (None, 'completed') else
                                       f"（拒收：{refusal_reason(r.get('pitch_error')) or r.get('pitch_status')}，前倾没变）"),
            f(np.mean(pitch), 1) if pitch else '—', f(r['ahead_m'], 2), f(r['lowest_box_z_arrived']), why, f(r['lowest_wrist_z']),
            f(r.get('drift_m', 0)*100, 1), f(r.get('pelvis_back_m', 0)*100, 1),
            '没记' if r.get('foot_moved_m') is None else f"{r['foot_moved_m']*100:.1f}（{'是' if r['stepped'] else '否'}）",
            f(r.get('max_tilt_deg'), 1), '是' if r.get('fallen') else '否',
            ', '.join(f'{b} {v:.0f} N' for b, v in r.get('other_contacts_n', {}).items()) or '无'])+' |')
    return '\n'.join(out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('runs', nargs='+', type=Path)
    p.add_argument('--json', type=Path)
    a = p.parse_args()
    rows = []
    for run in sorted(a.runs):
        for r in cells(run):
            rows.append({'run': run.name, **r})
    print(table(rows))
    if a.json:
        a.json.write_text(json.dumps(rows, indent=1, default=float))


if __name__ == '__main__':
    main()
