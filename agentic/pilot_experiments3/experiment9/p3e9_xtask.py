"""Third pilot batch, experiment 9, cross-task re-read: how far the model's commands at contact are from the
reference's, and one failure class per failed episode (README "跨任务失败重读", rules committed in 766b404 before
this script). Only reads run folders; the frozen judge, pilot 3 experiment 2's readings and experiment 6's checker
are called, never changed.

    python p3e9_xtask.py --task box --touch p3e9-touch-o1.json --ref 'p3e9eval-pp_box-p3e9_orig-o1-g*r*' \\
        --cell program_c 'exp5eval-pp_box-program_c-pgc-g*r*' ... --out X.json
    python p3e9_xtask.py --task dd --exp6-dir <p3-exp6 worktree>/agentic/pilot_experiments3/experiment6 --ref ... --cell ...
    python p3e9_xtask.py --task door --ref ... --cell ...
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
for _p in (HERE.parents[2], HERE.parents[1]/'scripts', HERE.parents[1]/'pilot_experiments2'/'experiment4',
           HERE.parents[1]/'pilot_experiments2'/'experiment5', HERE.parent/'experiment2', HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from paths import RUNS  # noqa: E402
from p3e9_analysis import EPISODE, executed, end_time, window  # noqa: E402

SIDES = ('left', 'right')
CONTACT_N = 1.0
LIFT_CMD_M = .02
FOLLOW_MIN_M = .01
HOLD_S = 2.0
PERCEIVE_M = .05
MIN_GROUP = 5
ALPHA = .01
DD_LIFT_M = .10
BAR_Y = (-1.57, -1.47)
BAR_NEAR_M = .5
BAR_TILT_DEG = 20.
# README tolerances (cm, deg); press: (model presses less, model presses more)
TOL = {'box': {'xy_cm': 2., 'pelvis_cm': 2., 'angle_deg': 5., 'press_closed_cm': (1.1, 1.5), 'press_lift_cm': (.9, 1.4)},
       'dd': {'along_cm': 10., 'across_cm': 3.4, 'angle_deg': 30.},
       'door': {}}
CLASSES = {1: '看错了', 2: '被规划器拒收', 3: '接触参数没对上', 4: '没核对结果', 5: '步骤错', 6: '其他'}


# ---- small geometry -------------------------------------------------------------------------------
def rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def rot_of(h):
    f, p = np.asarray(h['fingers'], float), np.asarray(h['palm'], float)
    f = f/np.linalg.norm(f)
    p = p-f*(p @ f)
    p = p/np.linalg.norm(p)
    return np.column_stack([f, p, np.cross(f, p)])


def angle_deg(a, b):
    c = (np.trace(a.T @ b)-1)/2
    return float(math.degrees(math.acos(max(-1., min(1., c)))))


def nearest(steps, t):
    return min(steps, key=lambda s: abs(s['time']-t))


# ---- task specifics -------------------------------------------------------------------------------
def obj(task, step, episode):
    """(centre, yaw rad) of the object frame at one step (README)."""
    if task == 'door':
        scene = episode['scene'] or {}
        parts = [p for p in scene.get('door_parts') or [] if 'handle' in p['name'].lower()]
        if parts:
            c = np.mean([np.add(p['min'], p['max'])/2 for p in parts], axis=0)
        else:
            c = np.asarray(scene['door_pose']['position'], float)
        return np.asarray(c, float), math.radians((scene.get('door_pose') or {}).get('yaw_deg', 0.))
    name = 'box' if task == 'box' else 'hammer'
    o = next(o for o in step['objects'] if o['name'] == name)
    return np.asarray(o['position'], float), math.radians(o['yaw_deg'])


def contact(task, step):
    """The touching hand(s) at one step, or None (README)."""
    closed = (step.get('hands_closed') or [False, False])[:2]
    if task == 'box':
        c = step.get('box_contact') or {}
        f = float(c.get('left_n', 0) or 0)+float(c.get('right_n', 0) or 0)
        return ('left', 'right') if all(closed) and f >= CONTACT_N else None
    if task == 'dd':
        c = step.get('hammer_contact') or {}
        hands = tuple(s for i, s in enumerate(SIDES) if closed[i] and float(c.get(f'{s}_n', 0) or 0) >= CONTACT_N)
        return hands or None
    c = step.get('hand_contact_n') or {}
    hands = tuple(s for s in SIDES if float(c.get(s, 0) or 0) >= CONTACT_N)
    return hands or None


def measured(c):
    for k in ('measured', 'reference'):
        v = c.get(k)
        if isinstance(v, dict) and 'root' in v:
            return v
    return None


# ---- ruler 1 --------------------------------------------------------------------------------------
def contact_commands(task, episode):
    steps, cmds = episode['steps'], episode['commands']
    tc = next(((s['time'], contact(task, s)) for s in steps if contact(task, s)), None)
    if tc is None:
        return None
    t_c, hands = tc
    before = [c for c in cmds if executed(c) and c['time'] < t_c-1e-9]
    out = {'t_c': t_c, 'hands': list(hands), 'hand': {}, 'root_xy': None}
    for c in before:
        if c['type'] == 'hand_pose':
            for side, h in (c['command'].get('hands') or {}).items():
                if isinstance(h, dict) and 'position' in h:
                    out['hand'][side] = {'position': h['position'], 'palm': h.get('palm'), 'fingers': h.get('fingers'),
                                         'index': c['index']}
        elif c['type'] in ('walk', 'turn') and (c.get('target') or {}).get('root_xy') is not None:
            out['root_xy'] = c['target']['root_xy']
    first = next((measured(c) for c in cmds if measured(c)), None) or {}
    ph = [c for c in before if c['type'] == 'pelvis_height']
    tp = [c for c in before if c['type'] == 'torso_pitch']
    out['pelvis_m'] = ph[-1]['command']['height_m'] if ph else first.get('pelvis_height_m', steps[0]['root_pos'][2])
    out['pelvis_issued'] = bool(ph)
    out['torso_deg'] = tp[-1]['command']['pitch_deg'] if tp else first.get('torso_pitch_deg')
    out['torso_issued'] = bool(tp)
    centre, yaw = obj(task, nearest(steps, t_c), episode)
    out['frame'] = {'centre': centre.tolist(), 'yaw_deg': math.degrees(yaw)}
    R = rz(-yaw)
    for side, h in out['hand'].items():
        h['local'] = (R @ (np.asarray(h['position'], float)-centre)).tolist()
        h['local_rot'] = (R @ rot_of(h)).tolist() if h.get('palm') and h.get('fingers') else None
    if out['root_xy'] is not None:
        out['root_local'] = (R @ np.r_[np.asarray(out['root_xy'], float)-centre[:2], 0.])[:2].tolist()
    return out


def lift_reading(task, episode, cc):
    """README: the first executed hand_pose after contact raising the closed hand(s) at least 2 cm; lift height and
    the object's rise over the hand's in the next 1 s."""
    if cc is None or task == 'door':
        return None
    steps = episode['steps']
    hands = [s for s in cc['hands']]
    idx = [SIDES.index(s) for s in hands]
    for c in episode['commands']:
        if c['type'] != 'hand_pose' or not executed(c) or c['time'] < cc['t_c']-1e-9:
            continue
        tgt = c['command'].get('hands') or {}
        zs = [tgt[s]['position'][2] for s in hands if isinstance(tgt.get(s), dict) and 'position' in tgt[s]]
        if not zs:
            continue
        s0 = nearest(steps, c['time'])
        w0 = np.mean([s0['wrist_pos'][i][2] for i in idx])
        rise = float(np.mean(zs)-w0)
        if rise < LIFT_CMD_M:
            continue
        s1 = nearest(steps, c['time']+1.)
        dw = float(np.mean([s1['wrist_pos'][i][2] for i in idx])-w0)
        do = float(obj(task, s1, episode)[0][2]-obj(task, s0, episode)[0][2])
        return {'index': c['index'], 'time': c['time'], 'end': end_time(c), 'height_cm': 100*rise,
                'follow': (do/dw) if dw >= FOLLOW_MIN_M else None, 'hand_rise_cm': 100*dw, 'obj_rise_cm': 100*do}
    return None


def press_reading(episode, lift, touch_hw, tools):
    """Box only: press against the command and the touch width at closing / mid-lift, the 12-12 amended reading."""
    import exp2_funnel as fn
    import p3e9_model_readings as mr
    from kimodo_vla.agent.judge import value
    mr.RULE = 'amended'
    if lift is None:
        return None
    t0, t1 = lift['time'], lift['end']
    rest, lifted_m = fn.rest_z(episode), value(tools['thresholds'], 'lifted_height_m')
    out = {}
    for m, span in (('closed', (t0-.2, t0)), ('mid_lift', ((t0+t1)/2-.1, (t0+t1)/2+.1))):
        r = mr.reading(episode, span, touch_hw, rest, lifted_m, m)
        out[m] = None if not r or not r.get('held') else {k: r[k] for k in ('press_cmd_m', 'press_touch_m', 'force_n')}
    return out


def ruler1(task, episode, tools, touch_hw):
    cc = contact_commands(task, episode)
    if cc is None:
        return {'contact': False}
    lift = lift_reading(task, episode, cc)
    out = {'contact': True, 'cc': cc, 'lift': lift}
    if task == 'box':
        out['press'] = press_reading(episode, lift, touch_hw, tools)
    return out


def compare(task, m, r):
    """Model minus reference on one episode: single quantities and the combined reading (README)."""
    if not (m.get('contact') and r.get('contact')):
        return None
    tol = TOL[task]
    pairs = [('same', {s: s for s in SIDES}, np.eye(3))]
    if task == 'box':
        pairs.append(('flipped', {'left': 'right', 'right': 'left'}, rz(math.pi)))
    if task == 'dd':   # the hand that touched the hammer, against the reference's touching hand
        mh, rh = m['cc']['hands'][0], r['cc']['hands'][0]
        pairs = [('touching hand', {mh: rh}, np.eye(3))]
    best = None
    for name, mapping, F in pairs:
        q, items, missing = {}, [], []
        for ms, rs in mapping.items():
            a, b = m['cc']['hand'].get(ms), r['cc']['hand'].get(rs)
            if a is None or b is None:
                missing.append(f'{ms} hand')
                continue
            d = 100*(F @ np.asarray(a['local'])-np.asarray(b['local']))
            q[f'{ms}_dxyz_cm'] = d.tolist()
            ang = None
            if a.get('local_rot') is not None and b.get('local_rot') is not None:
                ang = angle_deg(F @ np.asarray(a['local_rot']), np.asarray(b['local_rot']))
            q[f'{ms}_angle_deg'] = ang
            if task == 'box':
                items += [abs(d[0])/tol['xy_cm'], abs(d[1])/tol['xy_cm']]
            elif task == 'dd':
                items += [abs(d[1])/tol['along_cm'], abs(d[0])/tol['across_cm']]
            if ang is not None and 'angle_deg' in tol:
                items.append(ang/tol['angle_deg'])
        if m['cc'].get('root_local') is not None and r['cc'].get('root_local') is not None:
            dp = 100*((F[:2, :2] @ np.asarray(m['cc']['root_local']))-np.asarray(r['cc']['root_local']))
            q['pelvis_xy_cm'] = float(np.linalg.norm(dp))
            if task == 'box':
                items.append(q['pelvis_xy_cm']/tol['pelvis_cm'])
        else:
            missing.append('pelvis position')
        q['pelvis_height_cm'] = 100*(m['cc']['pelvis_m']-r['cc']['pelvis_m'])
        q['torso_pitch_deg'] = (None if m['cc']['torso_deg'] is None or r['cc']['torso_deg'] is None
                                else m['cc']['torso_deg']-r['cc']['torso_deg'])
        if task == 'box':
            for key, mom in (('press_closed', 'closed'), ('press_lift', 'mid_lift')):
                a = ((m.get('press') or {}).get(mom) or {}).get('press_cmd_m')
                b = ((r.get('press') or {}).get(mom) or {}).get('press_cmd_m')
                if a is None or b is None:
                    missing.append(key)
                    q[f'{key}_cm'] = None
                    continue
                d = 100*(a-b)
                q[f'{key}_cm'] = d
                lo, hi = tol[f'{key}_cm']
                items.append(abs(d)/lo if d < 0 else d/hi)
        q['combined'] = max(items) if items else None
        q['pairing'], q['missing'] = name, missing
        if best is None or (q['combined'] is not None and (best['combined'] is None or q['combined'] < best['combined'])):
            best = q
    return best


# ---- success --------------------------------------------------------------------------------------
def success(task, run, episode, tools, exp6):
    if task == 'box':
        from exp5_analysis import judge_run
        return bool(judge_run(run, tools)['cut']['success'])
    if task == 'dd':
        return bool(exp6.readings(run, cut=True)['kept'])
    return bool((episode['episode'] or {}).get('success'))


# ---- ruler 2 --------------------------------------------------------------------------------------
def done_at(episode):
    s = episode['summary'] or {}
    if s.get('end_reason') != 'commander_done':
        return None
    d = Path(episode['run'])/'loop'/'done.json'
    if d.is_file():
        try:
            return float(json.loads(d.read_text()).get('time', s.get('time')))
        except (TypeError, ValueError):
            pass
    return s.get('time')


def holding_fn(task, episode, hands, tools):
    import exp2_funnel as fn
    from kimodo_vla.agent.judge import value
    if task == 'box':
        rest, lifted = fn.rest_z(episode), value(tools['thresholds'], 'lifted_height_m')
        return lambda s: fn.holding(s, rest, lifted), lambda s: fn.closed(s)
    rest = obj('dd', episode['steps'][0], episode)[0][2]
    idx = [SIDES.index(h) for h in hands]
    closed = lambda s: any(s['hands_closed'][i] for i in idx)
    return lambda s: closed(s) and obj('dd', s, episode)[0][2]-rest >= DD_LIFT_M, closed


def hold_segments(steps, hold, closed):
    """Holding runs; each ends where holding stays false 0.5 s; how: 'drop' (hand still closed) or 'open'."""
    segs, start, off = [], None, None
    for s in steps:
        h = hold(s)
        if h:
            if start is None:
                start = s
            off = None
        elif start is not None:
            off = s if off is None else off
            if s['time']-off['time'] >= .5-1e-9:
                segs.append({'start': start['time'], 'end': off['time'], 'how': 'drop' if closed(off) else 'open'})
                start, off = None, None
    if start is not None:
        segs.append({'start': start['time'], 'end': None, 'how': None})
    return segs


def at_bar(steps, t):
    near = [s for s in window(steps, t-1., t+1.)
            if BAR_Y[0]-BAR_NEAR_M <= s['root_pos'][1] <= BAR_Y[1]+BAR_NEAR_M]
    return bool(near) and max(s.get('tilt_deg', 0) for s in near) > BAR_TILT_DEG


def reached_target(task, episode, tools, hold):
    if task == 'box':
        from exp5_analysis import staged
        from kimodo_vla.agent.judge import value
        return bool(staged(episode, value(tools['thresholds'], 'lifted_height_m'))[1])
    if task == 'dd':
        goal = next((o for o in (episode['scene'] or {}).get('objects', []) if o['name'] == 'basket_goal'), None)
        return goal is not None and any(hold(s) and goal['min'][0] <= obj('dd', s, episode)[0][0] <= goal['max'][0]
                                        and goal['min'][1] <= obj('dd', s, episode)[0][1] <= goal['max'][1]
                                        for s in episode['steps'])
    return True


def ruler2(task, episode, tools, r1):
    """Events with times; the primary class is the earliest one not recovered (README)."""
    steps, cmds = episode['steps'], episode['commands']
    end = steps[-1]['time']
    t_done = done_at(episode)
    t_end = t_done if t_done is not None else end
    ev, unclear = [], []
    # 1 misperceived (only where the model wrote its own estimate)
    notes = [(v['time'], v['vision']['note_box']) for v in episode.get('vlm') or []
             if isinstance(v.get('vision'), dict) and v['vision'].get('note_box')]
    if notes and task == 'box':
        t_close = next((c['time'] for c in cmds if c['type'] == 'hand' and executed(c)
                        and 'close' in (c['command'].get('left'), c['command'].get('right'))), None)
        before = [n for n in notes if t_close is None or n[0] <= t_close+1e-9]
        if before:
            tn, est = before[-1]
            truth = obj('box', nearest(steps, tn), episode)[0]
            err = float(np.linalg.norm(np.asarray(est, float)-truth))
            if err > PERCEIVE_M:
                ev.append((t_close if t_close is not None else t_end, 1, f'估计差 {100*err:.1f} cm'))
    poses = [c for c in cmds if c['type'] == 'hand_pose']
    closes = [c for c in cmds if c['type'] == 'hand' and executed(c)
              and 'close' in (c['command'].get('left'), c['command'].get('right'))]
    fall = next((s['time'] for s in steps if s.get('fallen')), None)
    if fall is None and (episode['episode'] or {}).get('failure_reason') == 'fall':
        fall = end
    if not r1['contact']:
        n_ref = sum(1 for c in poses if not executed(c))
        if poses and (not executed(poses[-1]) or n_ref > len(poses)/2):
            ev.append((t_end, 2, f'伸手 {len(poses)} 条拒 {n_ref} 条'))
        elif task == 'door':
            ev.append((t_end, 5, '没碰到门'))
        elif not closes:
            ev.append((t_end, 5, '从没合手'))
        elif task == 'box' and not any(all(s['hands_closed'][:2]) for s in steps):
            ev.append((t_end, 5, '没把两只手都合上'))
        else:
            unclear.append('空抓（合了手、手没碰到物体，之后再没碰到）')
    elif task != 'door':
        hold, closed = holding_fn(task, episode, r1['cc']['hands'], tools)
        segs = [g for g in hold_segments(steps, hold, closed) if g['start'] >= r1['cc']['t_c']-1e-9]
        if not segs:
            opened = next((s['time'] for s in steps if s['time'] > r1['cc']['t_c'] and not closed(s)), None)
            ev.append((opened if opened is not None else t_end, 3, '没带起来'))
        for i, g in enumerate(segs):
            if g['end'] is None:
                continue
            later = segs[i+1:]
            recovered = any((h['end'] if h['end'] is not None else end)-h['start'] >= HOLD_S-1e-9 for h in later)
            if recovered:
                continue
            if g['how'] == 'drop':
                if task == 'dd' and at_bar(steps, g['end']):
                    ev.append((g['end'], 6, '跨条踉跄脱手'))
                else:
                    ev.append((g['end'], 3, f"{'抬起后 2 s 内掉了' if g['end']-g['start'] < HOLD_S else '搬运中掉了'}"))
            else:
                start_xy = obj(task, steps[0], episode)[0][:2]
                here = obj(task, nearest(steps, g['end']), episode)[0][:2]
                if np.linalg.norm(here-start_xy) < .3:
                    ev.append((g['end'], 5, '拿着又放回原处'))
                else:
                    unclear.append(f"张手放下（{g['end']:.1f} s），物体不在原桌也没成功（放错地方）")
        hold_ok = reached_target(task, episode, tools, hold)
        if t_done is not None and not hold_ok:
            ev.append((t_done, 5, '拿着物体从没走到放的地方'))
        elif t_done is not None:
            ev.append((t_done, 4, '说完成时没成功'))
    elif t_done is not None:
        ev.append((t_done, 4, '说完成时没成功'))
    if fall is not None:
        ev.append((fall, 6, '摔倒'))
    if not ev and not unclear:
        reason = (episode['summary'] or {}).get('end_reason') or (episode['episode'] or {}).get('failure_reason')
        ev.append((end, 6, f'到时间或名额用完时还在推进（{reason}）'))
    ev.sort(key=lambda e: e[0])
    if not ev:
        return {'primary': None, 'unclear': unclear, 'events': []}
    primary = ev[0]
    ties = [e for e in ev if primary and abs(e[0]-primary[0]) < 1e-6 and e[1] != primary[1]]
    if ties:
        unclear.append('同一时刻：' + '、'.join(f'{CLASSES[e[1]]}（{e[2]}）' for e in [primary]+ties))
        return {'primary': None, 'unclear': unclear, 'events': ev}
    return {'primary': primary[1], 'detail': primary[2], 'at': primary[0], 'events': ev,
            'secondary': sorted({e[1] for e in ev[1:]}-{primary[1]}), 'unclear_notes': unclear}


# ---- cells ----------------------------------------------------------------------------------------
def episode_row(task, run, tools, touch, exp6):
    import p3e9_press
    from kimodo_vla.agent.episode_log import load_episode
    episode = load_episode(run)
    seed = p3e9_press.episode_seed_of(run) if task == 'box' else None
    ok = success(task, run, episode, tools, exp6)   # first: fills ``tools`` (judge_run) for the box readings
    r1 = ruler1(task, episode, tools, touch.get(str(seed)) if touch else None)
    row = {'run': run.name, 'success': ok, 'r1': r1}
    if not ok:
        row['r2'] = ruler2(task, episode, tools, r1)
    return row


def cell(task, pattern, tools, touch, exp6):
    out = {}
    for run in sorted(p for p in RUNS.glob(pattern) if (p/'loop').is_dir()):
        m = EPISODE.search(run.name)
        if m:
            out[f'g{m[1]}r{m[2]}'] = episode_row(task, run, tools, touch, exp6)
    return out


def mw(succ, fail):
    if len(succ) < MIN_GROUP or len(fail) < MIN_GROUP:
        return {'tested': False, 'n_success': len(succ), 'n_failure': len(fail)}
    from scipy.stats import mannwhitneyu
    r = mannwhitneyu(succ, fail, alternative='two-sided')
    return {'tested': True, 'n_success': len(succ), 'n_failure': len(fail), 'U': float(r.statistic),
            'p': float(r.pvalue), 'verdict': '成败跟着距离走' if r.pvalue < ALPHA else '说明不了'}


def fmt(v, d=1):
    return '—' if v is None else f'{v:.{d}f}'


def med(vals, d=1):
    vals = [v for v in vals if v is not None]
    if not vals:
        return '—'
    return f'{np.median(vals):.{d}f}（{min(vals):.{d}f}–{max(vals):.{d}f}）'


def summarize(task, name, rows, ref):
    lines = [f'## {name}', '']
    n = len(rows)
    ok = sum(1 for r in rows.values() if r['success'])
    contact = {k: r for k, r in rows.items() if r['r1']['contact']}
    lines.append(f'回合 {n}，成功 {ok}，到了接触 {len(contact)}（其中成功 {sum(1 for r in contact.values() if r["success"])}）')
    comps = {k: compare(task, r['r1'], ref[k]['r1']) if k in ref else None for k, r in contact.items()}
    for k in comps:
        rows[k]['cmp'] = comps[k]
    for grp, sel in (('成功', True), ('失败', False)):
        cs = [comps[k] for k in contact if rows[k]['success'] == sel and comps[k]]
        if not cs:
            continue
        lines.append(f'- {grp}（{len(cs)} 个有参考可比）：合并读法 {med([c["combined"] for c in cs], 2)}')
        for side in SIDES:
            d = [c.get(f'{side}_dxyz_cm') for c in cs if c.get(f'{side}_dxyz_cm')]
            if d:
                lines.append(f'  - {side} 手 dx {med([x[0] for x in d])} dy {med([x[1] for x in d])} dz {med([x[2] for x in d])} cm；'
                             f'朝向差 {med([c.get(f"{side}_angle_deg") for c in cs])}°')
        lines.append(f'  - 骨盆水平差 {med([c.get("pelvis_xy_cm") for c in cs])} cm；骨盆高度差 {med([c.get("pelvis_height_cm") for c in cs])} cm；'
                     f'躯干俯仰差 {med([c.get("torso_pitch_deg") for c in cs])}°')
        if task == 'box':
            lines.append(f'  - 压入差（模型−参考）合手 {med([c.get("press_closed_cm") for c in cs])} cm，抬起中 {med([c.get("press_lift_cm") for c in cs])} cm')
        lifts = [rows[k]['r1'].get('lift') for k in contact if rows[k]['success'] == sel]
        lines.append(f'  - 抬起指令 {sum(1 for x in lifts if x)}/{len(lifts)}，高度 {med([x["height_cm"] for x in lifts if x])} cm，'
                     f'跟手比例 {med([x["follow"] for x in lifts if x], 2)}')
    test = mw([comps[k]['combined'] for k in contact if rows[k]['success'] and comps[k] and comps[k]['combined'] is not None],
              [comps[k]['combined'] for k in contact if not rows[k]['success'] and comps[k] and comps[k]['combined'] is not None])
    rows_test = test
    lines.append('- 检验：' + (f"Mann–Whitney U = {test['U']:.1f}，p = {test['p']:.4f}，{test['verdict']}" if test['tested']
                              else f"不检验（成功 {test['n_success']}、失败 {test['n_failure']}，有一组少于 {MIN_GROUP}）"))
    fails = {k: r for k, r in rows.items() if not r['success']}
    cnt = Counter(r['r2']['primary'] for r in fails.values() if r['r2']['primary'])
    unclear = {k: r['r2'] for k, r in fails.items() if not r['r2']['primary']}
    lines.append(f'- 失败 {len(fails)}：' + '，'.join(f'{i} {CLASSES[i]} {cnt.get(i, 0)}' for i in CLASSES)
                 + f'，分不清 {len(unclear)}')
    if fails:
        lines.append(f'- 主因是 3 或 4：{cnt.get(3, 0)+cnt.get(4, 0)}/{len(fails)}')
    for k, r in unclear.items():
        lines.append(f'  - 分不清 {k}：' + '；'.join(r['unclear']))
    return lines, rows_test


def episode_lines(task, name, rows):
    out = [f'### {name} 逐回合', '', '| 回合 | 成 | 接触 | 合并 | 左 dxyz cm / 角° | 右 dxyz cm / 角° | 骨盆水平 / 高 cm | 俯仰° | 压入差 合手 / 抬起 cm | 抬起 cm / 跟手 | 主因 | 次要 |',
           '|' + '---|'*12]
    for k, r in rows.items():
        c = r.get('cmp') or {}
        hand = lambda s: ('—' if not c.get(f'{s}_dxyz_cm') else
                          '/'.join(f'{x:.1f}' for x in c[f'{s}_dxyz_cm'])+f" / {fmt(c.get(f'{s}_angle_deg'), 0)}")
        lift = r['r1'].get('lift')
        r2 = r.get('r2') or {}
        prim = '—' if r['success'] else (f"{r2['primary']} {r2.get('detail', '')}" if r2.get('primary') else '分不清')
        out.append(f"| {k} | {'成' if r['success'] else '败'} | {'是' if r['r1']['contact'] else '没到'} | {fmt(c.get('combined'), 2)} | "
                   f"{hand('left')} | {hand('right')} | {fmt(c.get('pelvis_xy_cm'))} / {fmt(c.get('pelvis_height_cm'))} | "
                   f"{fmt(c.get('torso_pitch_deg'))} | {fmt(c.get('press_closed_cm'))} / {fmt(c.get('press_lift_cm'))} | "
                   f"{'—' if not lift else fmt(lift['height_cm'])+' / '+fmt(lift['follow'], 2)} | {prim} | "
                   f"{','.join(str(x) for x in r2.get('secondary', [])) or '—'} |")
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--task', choices=('box', 'dd', 'door'), required=True)
    p.add_argument('--touch')
    p.add_argument('--exp6-dir', type=Path)
    p.add_argument('--ref', required=True)
    p.add_argument('--cell', nargs=2, action='append', default=[], metavar=('NAME', 'PATTERN'))
    p.add_argument('--out', type=Path)
    a = p.parse_args()
    touch = json.loads((RUNS/a.touch).read_text()) if a.touch else None
    exp6 = None
    if a.task == 'dd':
        sys.path.insert(0, str(a.exp6_dir))
        import exp6_check as exp6
    tools = {}
    ref = cell(a.task, a.ref, tools, touch, exp6)
    text = ['# reference', '']
    text += [f"REF {k} success={r['success']} contact={r['r1']['contact']} t_c={fmt((r['r1'].get('cc') or {}).get('t_c'), 2)} "
             f"hands={json.dumps({s: [round(x, 3) for x in h['local']] for s, h in ((r['r1'].get('cc') or {}).get('hand') or {}).items()})} "
             f"root={[round(x, 3) for x in (r['r1'].get('cc') or {}).get('root_local') or []]} "
             f"press={json.dumps({m: None if v is None else round(100*v['press_cmd_m'], 2) for m, v in (r['r1'].get('press') or {}).items()})} "
             f"lift={fmt((r['r1'].get('lift') or {}).get('height_cm'))}" for k, r in ref.items()]
    lines, _ = summarize(a.task, 'reference', ref, ref)
    text += [''] + lines
    cells, tests = {}, {}
    for name, pattern in a.cell:
        rows = cell(a.task, pattern, tools, touch, exp6)
        lines, tests[name] = summarize(a.task, name, rows, ref)
        cells[name] = rows
        text += [''] + lines
    for name, rows in {'reference': ref, **cells}.items():
        text += [''] + episode_lines(a.task, name, rows)
    print('\n'.join(text))
    if a.out:
        a.out.write_text(json.dumps({'task': a.task, 'reference': ref, 'cells': cells, 'tests': tests}, indent=1, default=float))


if __name__ == '__main__':
    main()
