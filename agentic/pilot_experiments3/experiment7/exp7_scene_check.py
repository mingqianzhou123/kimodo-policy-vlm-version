"""Experiment 7, step 2: the scene checks of the lowered box, from ``stand_still`` and ``squat_at_stance`` episodes run
with ``run_oracle.py --low-box`` (one row per episode). Lines are in experiment7/README.md (step 2).

    python agentic/pilot_experiments3/experiment7/exp7_scene_check.py <runs>/p3e7dev-pp_box-stand_still-*-s9000? ... [--json out.json]

Reads only <run>/low-box.json, loop/steps.jsonl and loop/commands.jsonl.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

BOX_STILL_M, BOX_UPRIGHT_DEG, CONTACT_N, START_CLEAR_M = .01, 5., 5., .25


def lines(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()] if Path(path).exists() else []


def tilt_deg(quat_wxyz):
    w, x, y, z = (float(v) for v in quat_wxyz)
    up_z = 1.-2.*(x*x+y*y)   # z component of the body's z axis
    return float(np.degrees(np.arccos(np.clip(up_z, -1., 1.))))


def rect_gap(point_xy, low, high):
    """Distance in the ground plane from a point to an axis-aligned rectangle (0 inside)."""
    d = np.maximum(np.maximum(np.asarray(low[:2])-point_xy, 0.), np.asarray(point_xy)-np.asarray(high[:2]))
    return float(np.linalg.norm(d))


def check(run):
    run = Path(run)
    record = json.loads((run/'low-box.json').read_text()) if (run/'low-box.json').exists() else None
    steps, commands = lines(run/'loop'/'steps.jsonl'), lines(run/'loop'/'commands.jsonl')
    out = {'run': run.name, 'low_box': record is not None, 'steps': len(steps)}
    if record is not None:
        stand = record.get('stand')
        out['stand_top_m'] = record['spec']['stand_top_m']
        out['table_gap_m'] = stand and stand.get('table_gap_m')
        out['shelf_gap_m'] = stand and stand.get('shelf_gap_m')
        out['start_gap_m'] = (rect_gap(np.asarray(steps[0]['root_pos'][:2]), stand['min'], stand['max'])
                              if stand and steps else None)
    boxes = [(s['time'], o) for s in steps for o in s.get('objects', []) if o['name'] == 'box']
    if boxes:
        p = np.array([o['position'] for _, o in boxes])
        out['box_moved_m'] = float(np.max(np.linalg.norm(p-p[0], axis=1)))
        out['box_tilt_deg'] = float(max(tilt_deg(o['quat_wxyz']) for _, o in boxes))
        out['box_start'] = p[0].round(4).tolist()
    out['success_at_start'] = bool(steps and steps[0].get('arena_success'))
    out['success_any'] = any(s.get('arena_success') for s in steps)
    out['fallen'] = any(s.get('fallen') for s in steps)
    out['pelvis_min_m'] = float(min(s['root_pos'][2] for s in steps)) if steps else None
    touches = {}
    for s in steps:
        for body, f in (s.get('other_contacts_n') or {}).items():
            if f >= CONTACT_N:
                touches[body] = max(touches.get(body, 0.), float(f))
    out['other_contacts_n'] = touches
    out['box_robot_other_n'] = float(max(((s.get('box_contact') or {}).get('robot_other_n') or 0.) for s in steps)) if steps else 0.
    feet = [s['feet_pos'] for s in steps if s.get('feet_pos')]
    # squat_at_stance: where the squat happened and whether the planner took it
    heights = [c for c in commands if c['type'] == 'pelvis_height']
    starts = [c for c in heights if c['kind'] == 'start']
    ends = [c for c in heights if c['kind'] == 'end']
    if starts and boxes:
        root = starts[0]['measured']['root']
        box_now = min(boxes, key=lambda b: abs(b[0]-starts[0]['time']))[1]['position']
        out['squat_box_ahead_m'] = float(box_now[0]-root[0])
        out['squat_box_side_m'] = float(box_now[1]-root[1])
        out['squat'] = [{'height_m': s['command']['height_m'], 'status': e['status'],
                         'reason': (re.search(r'"reason": "(\w+)"', e.get('error') or '') or [None, None])[1],
                         'measured_end_m': e['measured']['pelvis_height_m']} for s, e in zip(starts, ends)]
    if feet:
        f = np.asarray(feet, float)[:, :, :2]
        out['foot_moved_after_squat_start_m'] = None
        if starts:
            t0 = starts[0]['time']
            g = np.asarray([s['feet_pos'] for s in steps if s.get('feet_pos') and s['time'] >= t0], float)[:, :, :2]
            out['foot_moved_after_squat_start_m'] = float(np.max(np.linalg.norm(g-g[0], axis=2))) if len(g) else None
    return out


def verdict(row):
    """The step-2 lines (README): every reason this episode fails the scene check, empty when it passes."""
    bad = []
    if not row['low_box']:
        bad.append('没有 low-box.json（没加 --low-box？）')
    if row.get('box_moved_m') is None or row['box_moved_m'] > BOX_STILL_M:
        bad.append(f"箱子移动 {row.get('box_moved_m', float('nan'))*100:.1f} cm > 1 cm")
    if row.get('box_tilt_deg', 0.) > BOX_UPRIGHT_DEG:
        bad.append(f"箱子倾斜 {row['box_tilt_deg']:.1f}° > 5°")
    if row['success_at_start']:
        bad.append('开局 Arena 就判成功')
    for key, name in (('table_gap_m', '桌子'), ('shelf_gap_m', '货架')):
        if row.get(key) is not None and row[key] <= 0.:
            bad.append(f'方台碰到{name}')
    if row.get('start_gap_m') is not None and row['start_gap_m'] < START_CLEAR_M:
        bad.append(f"机器人起点离方台 {row['start_gap_m']:.2f} m < {START_CLEAR_M} m")
    if row['fallen']:
        bad.append('摔倒（判定程序的定义）')
    if row['other_contacts_n']:
        bad.append('其他部位接触：'+', '.join(f'{b} {v:.0f} N' for b, v in row['other_contacts_n'].items()))
    if row['box_robot_other_n'] >= CONTACT_N:
        bad.append(f"机器人手以外的部位碰箱子 {row['box_robot_other_n']:.0f} N")
    for s in row.get('squat', []):
        if s['status'] != 'completed':
            bad.append(f"骨盆 {s['height_m']} 被拒（{s['reason']}）")
    return bad


def table(rows):
    head = ('| 回合 | 台面 m | 箱子移动 cm | 箱子倾斜 ° | 开局成功 | 方台离桌 / 货架 m | 起点离方台 m | 下蹲时箱子在骨盆前 m | 骨盆最低 m '
            '| 下蹲开始后脚挪 m | 其他部位接触 | 手以外碰箱子 N | 结论 |')
    out = [head, '|'+'---|'*13]
    f = lambda v, d=3: '—' if v is None else f'{v:.{d}f}'
    for r in rows:
        bad = verdict(r)
        out.append('| '+' | '.join([
            r['run'], f(r.get('stand_top_m'), 2), f(r.get('box_moved_m', 0)*100 if r.get('box_moved_m') is not None else None, 2),
            f(r.get('box_tilt_deg'), 1), '是' if r['success_at_start'] else '否',
            f"{f(r.get('table_gap_m'))} / {f(r.get('shelf_gap_m'))}", f(r.get('start_gap_m'), 2),
            f(r.get('squat_box_ahead_m'), 3), f(r.get('pelvis_min_m')), f(r.get('foot_moved_after_squat_start_m'), 2),
            ', '.join(f'{b} {v:.0f} N' for b, v in r['other_contacts_n'].items()) or '无', f(r['box_robot_other_n'], 1),
            '过' if not bad else '不过：'+'；'.join(bad)])+' |')
    return '\n'.join(out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('runs', nargs='+', type=Path)
    p.add_argument('--json', type=Path)
    a = p.parse_args()
    rows = [check(run) for run in sorted(a.runs)]
    print(table(rows))
    if a.json:
        a.json.write_text(json.dumps(rows, indent=1, default=float))


if __name__ == '__main__':
    main()
