"""Experiment 7, step 1: the squat table from the probe episodes' logs (one row per pelvis height x lean).

    python agentic/pilot_experiments3/experiment7/exp7_squat_table.py <runs>/p3e7dev-pp_box-squat_h*-<tag>-s90000 [--json out.json]

Reads only loop/commands.jsonl and loop/steps.jsonl. Definitions are in experiment7/README.md (step 1).
"""
import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
GRASP = json.loads((HERE.parents[1]/'configs'/'grasp-loop.json').read_text())['policy']
WRIST_ABOVE_CENTRE = GRASP['fist_centre_m']*np.sin(np.radians(GRASP['wrist_pitch_down_deg']))   # pre: wrist above box centre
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


def cells(run):
    """Rows for one probe episode."""
    loop = Path(run)/'loop'
    commands, steps = lines(loop/'commands.jsonl'), lines(loop/'steps.jsonl')
    starts = {c['index']: c for c in commands if c['kind'] == 'start'}
    ends = {c['index']: c for c in commands if c['kind'] == 'end'}
    order = sorted(starts)
    times = [s['time'] for s in steps]

    def window(t0, t1):
        return [s for s in steps if t0 <= s['time'] < (t1 if t1 is not None else float('inf'))]

    height = {'commanded': None}
    rows, row, last_target, last_rung, highest_done = [], None, None, None, False
    for k, i in enumerate(order):
        start, end = starts[i], ends.get(i)
        nxt = starts[order[k+1]]['time'] if k+1 < len(order) else None
        kind = start['type']
        if kind == 'pelvis_height':
            if rows or row is not None:   # the final stand-up
                if row is not None and row['reaches']:
                    rows.append(close(row, steps, start['time']))
                row = None
                continue
            stay = window(end['time'], nxt) if end else []
            height = {'commanded': start['command']['height_m'], 'status': end and end['status'],
                      'reference_end': end and end['reference']['pelvis_height_m'],
                      'measured_end': end and end['measured']['pelvis_height_m'],
                      'measured_mean': float(np.mean([s['root_pos'][2] for s in stay])) if stay else None,
                      'error': end and end.get('error')}
            if row is None:   # the first lean (0) has no torso command of its own
                row = new_row(height, 0., None, start['time'])
            continue
        if kind == 'torso_pitch':
            unlean = start['command']['pitch_deg'] == 0. and row is not None and row['pitch_commanded'] > 0.
            if row is not None and row['reaches']:
                rows.append(close(row, steps, start['time']))
            if unlean:   # the final lean back to 0 (the leans go up, 0 first)
                row = None
                continue
            row = new_row(height, start['command']['pitch_deg'], end, start['time'])
            last_rung = None
            continue
        if kind == 'hand_pose' and row is not None:
            z = box_z_of(start['target']) if start.get('target', {}).get('wrists') else None
            if last_rung is not None and z is not None and z > last_rung+1e-6:   # back to the first rung: not a rung
                last_rung = None
                last_target = None
                row['raise_seen'] = True
                continue
            entry = {'box_z': z, 'status': end['status'] if end else None, 'error': end and end.get('error'),
                     'lean_retry_deg': (start.get('plan') or {}).get('lean_deg'), 'time': start['time']}
            row['reaches'].append(entry)
            last_target, last_rung = start['target'], z
            continue
        if kind == 'hand' and row is not None and row['reaches'] and last_target is not None and end:
            entry = row['reaches'][-1]
            off = {}
            for side, goal in last_target['wrists'].items():
                m = end['measured']['wrists'][side]
                off[side] = [float(np.linalg.norm(np.subtract(m['position'], goal['position']))), angle(m['rotation'], goal['rotation'])]
            entry['wrist_off'] = off
            entry['wrist_z'] = {s: end['measured']['wrists'][s]['position'][2] for s in off}
            entry['torso_pitch_deg'] = end['measured']['torso_pitch_deg']
            entry['arrived'] = all(d <= ARRIVAL_M and a <= ARRIVAL_DEG for d, a in off.values())
    if row is not None and row['reaches']:
        rows.append(close(row, steps, None))
    return rows


def new_row(height, pitch, end, t0):
    return {'height': height, 'pitch_commanded': pitch,
            'pitch_status': end['status'] if end else None, 'pitch_error': end.get('error') if end else None,
            'pitch_measured_end': end['measured']['torso_pitch_deg'] if end else None,
            'pelvis_measured_end_of_lean': end['measured']['pelvis_height_m'] if end else None,
            't0': t0, 'reaches': []}


def close(row, steps, t1):
    span = [s for s in steps if row['t0'] <= s['time'] < (t1 if t1 is not None else float('inf'))]
    arrived = [r['box_z'] for r in row['reaches'] if r.get('arrived')]
    failed = next((r for r in row['reaches'] if not r.get('arrived')), None)
    out = dict(row)
    out['t1'] = t1
    out['lowest_box_z_arrived'] = min(arrived) if arrived else None
    out['first_not_arrived'] = None if failed is None else {
        'box_z': failed['box_z'], 'why': 'planner_refused' if failed['status'] == 'planner_refused' else 'not arrived',
        'wrist_off': failed.get('wrist_off'), 'error': (failed.get('error') or '')[:200]}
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
        feet = [s['feet_pos'] for s in span if s.get('feet_pos')]
        if feet:   # run_oracle.py --log-feet: how far either foot moved on the ground within the cell
            f = np.asarray(feet, float)[:, :, :2]
            out['foot_moved_m'] = float(np.max(np.linalg.norm(f-f[0], axis=2)))
            out['stepped'] = out['foot_moved_m'] > STEP_M
    out.pop('reaches_raw', None)
    return out


def table(rows):
    head = ('| 骨盆指令 m | 参考终态 / 实测 m | 实测 − 指令 cm | 前倾指令 ° | 实测躯干俯仰 ° | 手够到的最低箱子中心 m | 第一次不行 | 手腕实测最低 m '
            '| 骨盆漂移 cm | 脚移动最大 cm（迈步） | 最大倾角 ° | 摔倒 | 其他部位接触 |')
    out = [head, '|'+'---|'*13]
    for r in rows:
        h = r['height']
        fail = r['first_not_arrived']
        why = '—' if fail is None else (f"{fail['box_z']:.3f}：规划器拒收" if fail['why'] == 'planner_refused' else
                                         f"{fail['box_z']:.3f}：差 {max(d for d, _ in fail['wrist_off'].values())*100:.1f} cm / "
                                         f"{max(a for _, a in fail['wrist_off'].values()):.0f}°" if fail.get('wrist_off') else f"{fail['box_z']}：没量到")
        pitch = [x['torso_pitch_deg'] for x in r['reaches'] if x.get('torso_pitch_deg') is not None]
        f = lambda v, d=3: '—' if v is None else f'{v:.{d}f}'
        out.append('| '+' | '.join([
            f(h['commanded'], 2), f"{f(h.get('reference_end'))} / {f(h.get('measured_mean'))}",
            f((h['measured_mean']-h['commanded'])*100, 1) if h.get('measured_mean') is not None else '—', f(r['pitch_commanded'], 0),
            f(np.mean(pitch), 1) if pitch else '—', f(r['lowest_box_z_arrived']), why, f(r['lowest_wrist_z']),
            f(r.get('drift_m', 0)*100, 1),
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
