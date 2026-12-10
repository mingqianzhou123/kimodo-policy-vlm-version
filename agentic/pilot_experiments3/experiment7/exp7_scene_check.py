"""Experiment 7, step 2: the scene checks of the lowered box, from ``stand_still`` and ``squat_at_stance`` episodes run
with ``run_oracle.py --low-box`` (one row per episode). Lines are in experiment7/README.md (step 2).

    python agentic/pilot_experiments3/experiment7/exp7_scene_check.py <runs>/p3e7dev-pp_box-stand_still-*-s9000? ... [--json out.json]

Reads only <run>/low-box.json, loop/steps.jsonl, loop/commands.jsonl (and loop/scene.json for the box size).
Second round (coordinator 12-11): knee clearance from ``knees_pos`` (run_oracle.py --log-knees), how far off the
stance the walk ended, and the "not pushed back" line against step 1's squat without a stand.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

BOX_STILL_M, BOX_UPRIGHT_DEG, CONTACT_N, START_CLEAR_M = .01, 5., 5., .25
STANCE_M = .30          # scripted_lowpick / squat_at_stance low_stance_m: pelvis this far behind the box centre
BOX_SIZE_M = .21        # Arena's _BOX_SIZE_M (loop/scene.json box_size_m), used when scene.json is missing
# step 1 without a stand (probe v3, seed 90000): how far the pelvis moved in the ground plane during the squat
# command itself (max over pelvis_height start..end); the feet did not move (0.0) at any height
NO_STAND_PELVIS_M = {.70: .025, .60: .062, .50: .087, .45: .103, .40: .115}
PUSH_SLACK_M, FEET_STILL_M = .02, .03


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


def yaw_of(quat_wxyz):
    w, x, y, z = (float(v) for v in quat_wxyz)
    return float(np.arctan2(2.*(w*z+x*y), 1.-2.*(y*y+z*z)))


def box_gaps(point, centre, quat_wxyz, size):
    """Knee point against the (yawed) box: ground-plane distance to its footprint, height of its bottom above the
    point, and the 3-d distance to the box (0 inside)."""
    yaw, half = yaw_of(quat_wxyz), np.asarray(size, float)/2
    c, s_ = np.cos(-yaw), np.sin(-yaw)
    d = np.asarray(point, float)-np.asarray(centre, float)
    local = np.array([c*d[0]-s_*d[1], s_*d[0]+c*d[1], d[2]])
    out = np.maximum(np.abs(local)-half, 0.)
    return float(np.linalg.norm(out[:2])), float(centre[2]-half[2]-point[2]), float(np.linalg.norm(out))


def aabb_gap(point, low, high):
    p = np.asarray(point, float)
    return float(np.linalg.norm(np.maximum(np.maximum(np.asarray(low)-p, 0.), p-np.asarray(high))))


def knee_clearance(steps, stand, size, t0, t1):
    """Minimum knee clearances over [t0, t1] (both knees, knee link origins = joint centres, not the link surface)."""
    rows = [s for s in steps if s.get('knees_pos') and t0 <= s['time'] <= t1]
    if not rows:
        return None
    out = {'column_face_x_m': [], 'column_3d_m': [], 'box_side_m': [], 'box_bottom_above_m': [], 'box_3d_m': []}
    for s in rows:
        box = next((o for o in s.get('objects', []) if o['name'] == 'box'), None)
        for knee in s['knees_pos']:
            if stand:
                out['column_face_x_m'].append(stand['min'][0]-knee[0])
                out['column_3d_m'].append(aabb_gap(knee, stand['min'], stand['max']))
            if box:
                side, bottom, full = box_gaps(knee, box['position'], box['quat_wxyz'], size)
                out['box_side_m'].append(side)
                out['box_bottom_above_m'].append(bottom)
                out['box_3d_m'].append(full)
    return {k: (float(min(v)) if v else None) for k, v in out.items()}


def check(run, stance_m=STANCE_M):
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
    if starts and ends:
        # pushed back? the same measure as step 1 without a stand: over the first squat command, start..end
        s0, e0 = starts[0], next((e for e in ends if e['time'] >= starts[0]['time']), None)
        if e0:
            w = [s for s in steps if s0['time'] <= s['time'] <= e0['time']]
            if w:
                r = np.asarray([s['root_pos'][:2] for s in w], float)
                out['squat_pelvis_moved_m'] = float(np.max(np.linalg.norm(r-r[0], axis=1)))
                k = [s['feet_pos'] for s in w if s.get('feet_pos')]
                if k:
                    k = np.asarray(k, float)[:, :, :2]
                    out['squat_feet_moved_m'] = float(np.max(np.linalg.norm(k-k[0], axis=2)))
        # where the walk to the stance ended (negative ahead error = closer to the box than the stance)
        if boxes:
            bx = boxes[0][1]['position']
            walks = [c for c in commands if c['type'] == 'walk' and c['kind'] == 'end' and c['time'] <= s0['time']]
            err = lambda root: [float((bx[0]-root[0])-stance_m), float(root[1]-bx[1])]
            out['stance_errors_m'] = [err(c['measured']['root']) for c in walks]
            out['stance_error_at_squat_m'] = err(s0['measured']['root'])
            before = [s for s in steps if s['time'] <= s0['time']]
            out['closest_ahead_error_m'] = float(min((bx[0]-s['root_pos'][0])-stance_m for s in before)) if before else None
            out['stance_m'] = stance_m
        size = BOX_SIZE_M
        if (run/'loop'/'scene.json').exists():
            size = json.loads((run/'loop'/'scene.json').read_text()).get('box_size_m', [BOX_SIZE_M]*3)
        size = size if isinstance(size, list) else [size]*3
        stand = record and record.get('stand')
        last = max(e['time'] for e in ends)
        out['knees_squat'] = knee_clearance(steps, stand, size, s0['time'], last)
        out['knees_all'] = knee_clearance(steps, stand, size, -1., 1e9)
        if stand:
            out['stand_side_m'] = stand.get('side_m')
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
    if row.get('squat') and row.get('squat_pelvis_moved_m') is not None:
        h = row['squat'][0]['height_m']
        limit = NO_STAND_PELVIS_M.get(round(h, 2))
        if limit is not None and row['squat_pelvis_moved_m'] > limit+PUSH_SLACK_M:
            bad.append(f"被顶后退：下蹲时骨盆水平挪 {row['squat_pelvis_moved_m']:.3f} m > 第 1 步无台 {limit:.3f}+{PUSH_SLACK_M} m")
        if (row.get('squat_feet_moved_m') or 0.) > FEET_STILL_M:
            bad.append(f"被顶后退：下蹲时脚挪 {row['squat_feet_moved_m']:.3f} m > {FEET_STILL_M} m")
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


def knee_table(rows):
    """Second round: stance error and knee clearances of the squat episodes (min over both knees; knee origins)."""
    out = ['| 回合 | 台宽 m | 第一次走完：前后 / 横向误差 cm | 下蹲时误差 cm | 走的过程中比站位最多近了 cm | 下蹲时骨盆水平挪 m | 下蹲时脚挪 m '
           '| 膝离柱子近侧面（x）m | 膝离柱子（3 维）m | 膝离箱子侧面（水平）m | 箱底比膝高 m | 膝离箱子（3 维）m |', '|'+'---|'*12]
    f = lambda v, d=3: '—' if v is None else f'{v:.{d}f}'
    for r in rows:
        if not r.get('squat'):
            continue
        e = r.get('stance_errors_m') or []
        k = r.get('knees_squat') or {}
        cm = lambda v: '—' if v is None else f'{v[0]*100:+.1f} / {v[1]*100:+.1f}'
        out.append('| '+' | '.join([
            r['run'], f(r.get('stand_side_m'), 2), cm(e[0] if e else None), cm(r.get('stance_error_at_squat_m')),
            f(-r['closest_ahead_error_m']*100 if r.get('closest_ahead_error_m') is not None else None, 1),
            f(r.get('squat_pelvis_moved_m')), f(r.get('squat_feet_moved_m')),
            f(k.get('column_face_x_m')), f(k.get('column_3d_m')), f(k.get('box_side_m')), f(k.get('box_bottom_above_m')),
            f(k.get('box_3d_m'))])+' |')
    return '\n'.join(out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('runs', nargs='+', type=Path)
    p.add_argument('--json', type=Path)
    p.add_argument('--stance-m', type=float, default=STANCE_M, help='low_stance_m of the squat episodes (default 0.30)')
    a = p.parse_args()
    rows = [check(run, a.stance_m) for run in sorted(a.runs)]
    print(table(rows))
    if any(r.get('squat') for r in rows):
        print()
        print(knee_table(rows))
    if a.json:
        a.json.write_text(json.dumps(rows, indent=1, default=float))


if __name__ == '__main__':
    main()
