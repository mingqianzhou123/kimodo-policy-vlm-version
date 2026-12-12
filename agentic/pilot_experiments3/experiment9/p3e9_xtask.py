"""Third pilot batch, experiment 9, cross-task re-read (README "跨任务失败重读", as amended by the coordinator in
134825c to match 3-10's ee5fa8e; the first version of this script, for the rules of 766b404, is dbe8817).
Only reads run folders; the frozen judge, pilot 3 experiment 2's readings and experiment 6's checker are called,
never changed.

Two phases, so the box-carry cells on two machines share one success set without copying files:
    # 1. per machine: every episode's quantities (kept on the machine) and the successful contacted rows printed
    python p3e9_xtask.py read --task box --touch p3e9-touch-o1.json --ref '<ref glob>' --cell NAME '<glob>' ... --out A.json
    # 2. ranges, leave-one-out, Fisher, failure classes; --extra = the other machine's printed SUCC rows
    python p3e9_xtask.py range --task box --load A.json --extra '<json>' --out B.json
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
LIFT_M = .01
FOLLOW_MIN_M = .01
HOLD_S = 2.0
ONE_HAND_S = 1.0
PERCEIVE_M = .105          # half the 21 cm box side
PERCEIVE_ASIDE_M = .05     # 766b404's threshold, reported aside
MIN_GROUP = 5
ALPHA = .01
WIDEN = {'pos': 1.0, 'ang': 2.0}
DD_LIFT_M = .10
BAR_Y = (-1.57, -1.47)
BAR_NEAR_M = .5
BAR_TILT_DEG = 20.
IMAGE_WH = (640, 480)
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
    c = (np.trace(np.asarray(a).T @ np.asarray(b))-1)/2
    return float(math.degrees(math.acos(max(-1., min(1., c)))))


def nearest(steps, t):
    return min(steps, key=lambda s: abs(s['time']-t))


def wrap(a):
    return (a+math.pi) % (2*math.pi)-math.pi


# ---- task specifics -------------------------------------------------------------------------------
def obj(task, step, episode, heading=None):
    """(centre, yaw rad) of the object frame (README). The box is a cube: of its four equivalent yaws the one
    closest to the robot's heading is taken, the same rule for model and reference."""
    if task == 'door':
        scene = episode['scene'] or {}
        parts = [p for p in scene.get('door_parts') or [] if 'handle' in p['name'].lower()]
        c = (np.mean([np.add(p['min'], p['max'])/2 for p in parts], axis=0) if parts
             else np.asarray(scene['door_pose']['position'], float))
        return np.asarray(c, float), math.radians((scene.get('door_pose') or {}).get('yaw_deg', 0.))
    name = 'box' if task == 'box' else 'hammer'
    o = next(o for o in step['objects'] if o['name'] == name)
    yaw = math.radians(o['yaw_deg'])
    if task == 'box' and heading is not None:
        yaw = min((yaw+k*math.pi/2 for k in range(4)), key=lambda y: abs(wrap(y-heading)))
    return np.asarray(o['position'], float), yaw


def touching(task, step):
    closed = (step.get('hands_closed') or [False, False])[:2]
    if task == 'door':
        c = step.get('hand_contact_n') or {}
        return tuple(s for s in SIDES if float(c.get(s, 0) or 0) >= CONTACT_N)
    c = step.get('box_contact' if task == 'box' else 'hammer_contact') or {}
    return tuple(s for i, s in enumerate(SIDES) if closed[i] and float(c.get(f'{s}_n', 0) or 0) >= CONTACT_N)


def measured(rec):
    for k in ('measured', 'reference'):
        v = (rec or {}).get(k)
        if isinstance(v, dict) and 'root' in v:
            return v
    return None


def closes(c, side=None):
    if c['type'] != 'hand':
        return False
    return (c['command'].get(side) == 'close') if side else 'close' in (c['command'].get('left'), c['command'].get('right'))


def brief(c):
    if c is None:
        return None
    cmd = dict(c['command'])
    if cmd.get('hands'):
        cmd['hands'] = {s: {k: [round(x, 3) for x in v] if isinstance(v, list) else v for k, v in h.items()}
                        for s, h in cmd['hands'].items() if isinstance(h, dict)}
    return {'index': c['index'], 'time': round(c['time'], 2), **cmd}


# Door, second set (README; added by the coordinator 12-12 after seeing the first set's ~1 m differences): the measured
# wrists and root in steps.jsonl at the first step a hand touches the door, relative to the handle (lever) link at that
# step; pelvis height and torso pitch are not in steps.jsonl, so c and d stay empty.
DOOR_AT_TC = False


def quat_mat(q):
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def door_at_tc(t_c, hands, step, episode):
    _, yaw = obj('door', step, episode)
    handle = (step.get('door') or {}).get('handle_link_pos')
    centre = np.asarray(handle, float) if handle is not None else obj('door', step, episode)[0]
    R = rz(-yaw)
    out = {'t_c': t_c, 'hands': list(hands), 'measured': True, 'close_index': None, 'close_time': step['time'],
           'frame': {'centre': centre.tolist(), 'yaw_deg': math.degrees(yaw), 'handle_from_step': handle is not None},
           'pelvis_m': None, 'torso_deg': None,
           'root_local': (R @ np.r_[np.asarray(step['root_pos'][:2], float)-centre[:2], 0.])[:2].tolist(), 'wrist': {},
           'commands': {}}
    for i, side in enumerate(SIDES):
        out['wrist'][side] = {'local': (R @ (np.asarray(step['wrist_pos'][i], float)-centre)).tolist(),
                              'rot': (R @ quat_mat(step['wrist_quat'][i])).tolist()}
    return out


# ---- ruler 1 --------------------------------------------------------------------------------------
def contact_state(task, episode):
    steps, cmds = episode['steps'], episode['commands']
    tc = next(((s['time'], touching(task, s)) for s in steps if touching(task, s)), None)
    if tc is None:
        return None
    t_c, hands = tc
    if task == 'door' and DOOR_AT_TC:
        return door_at_tc(t_c, hands, nearest(steps, t_c), episode)
    if task == 'door':
        src = [c for c in cmds if executed(c) and c['time'] <= t_c+1e-9]
    else:
        src = [c for c in cmds if executed(c) and c['time'] <= t_c+1e-9 and any(closes(c, h) for h in hands)]
    c0 = src[-1] if src else None
    m = measured(c0)
    if m is None:
        return {'t_c': t_c, 'hands': list(hands), 'measured': False}
    heading = math.radians(m['yaw_deg'])
    centre, yaw = obj(task, nearest(steps, c0['time']), episode, heading)
    R = rz(-yaw)
    out = {'t_c': t_c, 'hands': list(hands), 'measured': True, 'close_index': c0['index'], 'close_time': c0['time'],
           'frame': {'centre': centre.tolist(), 'yaw_deg': math.degrees(yaw)},
           'pelvis_m': m['pelvis_height_m'], 'torso_deg': m['torso_pitch_deg'],
           'root_local': (R @ np.r_[np.asarray(m['root'][:2], float)-centre[:2], 0.])[:2].tolist(), 'wrist': {}}
    for side in SIDES:
        w = (m.get('wrists') or {}).get(side)
        if w:
            out['wrist'][side] = {'local': (R @ (np.asarray(w['position'], float)-centre)).tolist(),
                                  'rot': (R @ rot_of(w)).tolist()}
    before = [c for c in cmds if executed(c) and c['time'] < t_c-1e-9]
    last = lambda types: next((c for c in reversed(before) if c['type'] in types), None)
    out['commands'] = {'walk_turn': brief(last(('walk', 'turn'))), 'pelvis_height': brief(last(('pelvis_height',))),
                       'torso_pitch': brief(last(('torso_pitch',)))}
    for side in SIDES:
        hp = next((c for c in reversed(before) if c['type'] == 'hand_pose' and side in (c['command'].get('hands') or {})), None)
        out['commands'][f'hand_pose_{side}'] = brief(hp)
    return out


def lift_reading(task, episode, cs):
    """README: the first executed command after contact (hand pose, pelvis height or torso pitch) after which the
    closed hand(s) are measured at least 1 cm higher than at its start."""
    if cs is None or task == 'door' or not cs.get('measured'):
        return None
    steps = episode['steps']
    hands = cs['hands']
    idx = [SIDES.index(s) for s in hands]
    for c in episode['commands']:
        if c['type'] not in ('hand_pose', 'pelvis_height', 'torso_pitch') or not executed(c) or c['time'] < cs['t_c']-1e-9:
            continue
        a, b = measured(c), measured(c.get('end'))
        if a is None or b is None:
            continue
        z = lambda m: np.mean([m['wrists'][s]['position'][2] for s in hands])
        rise = float(z(b)-z(a))
        if rise < LIFT_M:
            continue
        s0, s1 = nearest(steps, c['time']), nearest(steps, c['time']+1.)
        dw = float(np.mean([s1['wrist_pos'][i][2] for i in idx])-np.mean([s0['wrist_pos'][i][2] for i in idx]))
        do = float(obj(task, s1, episode)[0][2]-obj(task, s0, episode)[0][2])
        return {'index': c['index'], 'type': c['type'], 'time': c['time'], 'end': end_time(c), 'height_cm': 100*rise,
                'follow': (do/dw) if dw >= FOLLOW_MIN_M else None, 'hand_rise_cm': 100*dw, 'obj_rise_cm': 100*do}
    return None


def press_reading(episode, lift, touch_hw, tools):
    """Box only: press against the command and force at closing / mid-lift (the 12-12 amended reading's function),
    timed on the lift command when it is a hand pose."""
    import exp2_funnel as fn
    import p3e9_model_readings as mr
    from kimodo_vla.agent.judge import value
    mr.RULE = 'amended'
    if lift is None or lift['type'] != 'hand_pose':
        return None
    t0, t1 = lift['time'], lift['end']
    rest, lifted_m = fn.rest_z(episode), value(tools['thresholds'], 'lifted_height_m')
    out = {}
    for m, span in (('closed', (t0-.2, t0)), ('mid_lift', ((t0+t1)/2-.1, (t0+t1)/2+.1))):
        r = mr.reading(episode, span, touch_hw, rest, lifted_m, m)
        out[m] = None if not r or not r.get('held') else {k: r[k] for k in ('press_cmd_m', 'press_touch_m', 'force_n')}
    return out


def ruler1(task, episode, tools, touch_hw):
    cs = contact_state(task, episode)
    if cs is None:
        return {'contact': False}
    lift = lift_reading(task, episode, cs)
    out = {'contact': True, 'cs': cs, 'lift': lift}
    if task == 'box':
        out['press'] = press_reading(episode, lift, touch_hw, tools)
    return out


def diffs(task, m, r):
    """Model minus reference (README table a-f); None for a quantity that cannot be compared; 'no_lift' marks f."""
    if not (m.get('contact') and r.get('contact')) or not (m['cs'].get('measured') and r['cs'].get('measured')):
        return None
    out, kinds, raw = {}, {}, {}
    if task == 'box':
        pairs = [(s, s) for s in SIDES]
        one = bool(m.get('one_hand'))
    else:
        pairs = [(m['cs']['hands'][0], r['cs']['hands'][0])]
        one = False
    for ms, rs in pairs:
        tag = {'left': 'L', 'right': 'R'}[ms] if task == 'box' else 'H'
        a, b = m['cs']['wrist'].get(ms), r['cs']['wrist'].get(rs)
        if task == 'box' and one and ms not in m['cs']['hands']:
            for k in ('x', 'y', 'z', 'b'):
                out[f'{tag}_{k}'] = '不可比'
            continue
        if a is None or b is None:
            continue
        d = 100*(np.asarray(a['local'])-np.asarray(b['local']))
        for i, k in enumerate('xyz'):
            out[f'{tag}_{k}'], kinds[f'{tag}_{k}'] = float(d[i]), 'pos'
            raw[f'{tag}_{k}'] = (100*a['local'][i], 100*b['local'][i])
        out[f'{tag}_b'], kinds[f'{tag}_b'] = angle_deg(a['rot'], b['rot']), 'ang'
    if m['cs']['pelvis_m'] is not None and r['cs']['pelvis_m'] is not None:   # empty in the door's second set
        out['c'], kinds['c'] = 100*(m['cs']['pelvis_m']-r['cs']['pelvis_m']), 'pos'
        raw['c'] = (100*m['cs']['pelvis_m'], 100*r['cs']['pelvis_m'])
        out['d'], kinds['d'] = m['cs']['torso_deg']-r['cs']['torso_deg'], 'ang'
        raw['d'] = (m['cs']['torso_deg'], r['cs']['torso_deg'])
    out['e'], kinds['e'] = 100*float(np.linalg.norm(np.subtract(m['cs']['root_local'], r['cs']['root_local']))), 'pos'
    raw['e'] = (m['cs']['root_local'], r['cs']['root_local'])
    if task != 'door':
        if r.get('lift') is None:
            out['f'] = None
        elif m.get('lift') is None:
            out['f'] = 'no_lift'
        else:
            out['f'] = m['lift']['height_cm']-r['lift']['height_cm']
            raw['f'] = (m['lift']['height_cm'], r['lift']['height_cm'])
        kinds['f'] = 'pos'
    return {'d': out, 'kinds': kinds, 'raw': raw, 'one_hand': one}


# ---- quantities with a failing end (listed apart) -------------------------------------------------
def bins(task, row, dd):
    if dd is None:
        return {}
    d, out = dd['d'], {}
    if task == 'box':
        for tag in ('L', 'R'):
            if isinstance(d.get(f'{tag}_x'), float):
                h = math.hypot(d[f'{tag}_x'], d[f'{tag}_y'])
                out[f'{tag}_xy'] = '≤2' if h <= 2 else ('2–5' if h <= 5 else '>5')
                out[f'{tag}_ang'] = '≤5°' if d[f'{tag}_b'] <= 5 else '>5°'
        p = row['r1'].get('press') or {}
        pc = ((p.get('closed') or {}).get('press_cmd_m'))
        pl = ((p.get('mid_lift') or {}).get('press_cmd_m'))
        fl = ((p.get('mid_lift') or {}).get('force_n'))
        if pc is not None:
            pc *= 100
            out['press_closed'] = '≥2.4' if pc >= 2.4 else ('1.2–2.4' if pc > 1.2 else '≤1.2')
        if pl is not None:
            pl *= 100
            out['press_lift'] = '≥2.0' if pl >= 2.0 else ('0.2–2.0' if pl > .2 else '≤0.2')
        if fl is not None:
            out['force_lift'] = ('原版范围' if 14.8 <= fl <= 26.0 else '松的范围' if 6.8 <= fl <= 13.2
                                 else '更低' if fl < 6.8 else '两范围之间或更高')
    elif task == 'dd' and isinstance(d.get('H_x'), float):
        out['along'] = '≤10' if abs(d['H_y']) <= 10 else '>10'      # hammer frame: handle along local y
        out['across'] = '≤3.4' if abs(d['H_x']) <= 3.4 else '>3.4'
        out['angle'] = '≤30°' if d['H_b'] <= 30 else '>30°'
    return out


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
        if hold(s):
            start = s if start is None else start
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
    near = [s for s in window(steps, t-1., t+1.) if BAR_Y[0]-BAR_NEAR_M <= s['root_pos'][1] <= BAR_Y[1]+BAR_NEAR_M]
    return bool(near) and max(s.get('tilt_deg', 0) for s in near) > BAR_TILT_DEG


def on_target(task, episode, step):
    if task == 'box':
        return bool(step.get('arena_success'))
    if task == 'dd':
        return bool(step.get('arena_success'))
    return False


def reached_target(task, episode, tools, hold):
    if task == 'box':
        from exp5_analysis import staged
        from kimodo_vla.agent.judge import value
        return bool(staged(episode, value(tools['thresholds'], 'lifted_height_m'))[1])
    goal = next((o for o in (episode['scene'] or {}).get('objects', []) if o['name'] == 'basket_goal'), None)
    return goal is not None and any(hold(s) and goal['min'][0] <= obj('dd', s, episode)[0][0] <= goal['max'][0]
                                    and goal['min'][1] <= obj('dd', s, episode)[0][1] <= goal['max'][1]
                                    for s in episode['steps'])


def box_in_last_image(episode, t):
    """Self-perception cell: the box centre projected into the last image at or before t (README)."""
    loop = Path(episode['run'])/'loop'
    caps = []
    for p in sorted(loop.glob('capture-*.npz')):
        z = np.load(p, allow_pickle=True)
        if float(z['time']) <= t+1e-9:
            caps.append(z)
    if not caps:
        return None
    z = caps[-1]
    c = np.asarray(z['camera_position_live'] if 'camera_position_live' in z.files else z['camera_position'], float)
    R = np.asarray(z['camera_rotation_live'] if 'camera_rotation_live' in z.files else z['camera_rotation'], float)
    box = obj('box', nearest(episode['steps'], float(z['time'])), episode)[0]
    p = R.T @ (box-c)
    if p[2] <= 0:
        return False
    u, v, w = np.asarray(z['K'], float) @ p
    return bool(0 <= u/w < IMAGE_WH[0] and 0 <= v/w < IMAGE_WH[1])


def ruler2(task, episode, tools, r1):
    steps, cmds = episode['steps'], episode['commands']
    end = steps[-1]['time']
    t_done = done_at(episode)
    t_end = t_done if t_done is not None else end
    ev, unclear, notes = [], [], []
    poses = [c for c in cmds if c['type'] == 'hand_pose']
    t_c = r1['cs']['t_c'] if r1['contact'] else None
    # 1 misperceived
    est = [(v['time'], v['vision']['note_box']) for v in episode.get('vlm') or []
           if isinstance(v.get('vision'), dict) and v['vision'].get('note_box')]
    if est and task == 'box' and poses:
        ref_pose = ([c for c in poses if c['time'] < t_c-1e-9] or [None])[-1] if t_c is not None else poses[-1]
        if ref_pose is not None:
            before = [e for e in est if e[0] <= ref_pose['time']+1e-9]
            if before:
                truth = obj('box', nearest(steps, ref_pose['time']), episode)[0]
                err = float(np.linalg.norm(np.asarray(before[-1][1], float)-truth))
                notes.append(f'估计差 {100*err:.1f} cm')
                if err > PERCEIVE_M:
                    ev.append((ref_pose['time'], 1, f'估计差 {100*err:.1f} cm'))
    fall = next((s['time'] for s in steps if s.get('fallen')), None)
    if fall is None and (episode['episode'] or {}).get('failure_reason') == 'fall':
        fall = end
    closes_all = [c for c in cmds if executed(c) and closes(c)]
    if not r1['contact']:
        refused = [c for c in poses if not executed(c)]
        if poses and (not executed(poses[-1]) or len(refused) > len(poses)/2):
            ev.append((refused[-1]['time'], 2, f'伸手 {len(poses)} 条拒 {len(refused)} 条'))
        elif task == 'door':
            ev.append((t_end, 5, '没碰到门'))
        elif not closes_all:
            ev.append((t_end, 5, '从没合手'))
        else:
            ev.append((closes_all[0]['time'], 3, '3a 空抓'))
    elif task != 'door':
        hands = r1['cs']['hands']
        if task == 'box' and r1.get('one_hand'):
            ev.append((t_c, 5, '只用一只手'))
        hold, closed = holding_fn(task, episode, hands, tools)
        segs = [g for g in hold_segments(steps, hold, closed) if g['start'] >= t_c-1e-9]
        if not segs:
            ev.append((t_c, 3, '3b 没带起来'))
        for i, g in enumerate(segs):
            if g['end'] is None:
                continue
            later = segs[i+1:]
            if any((h['end'] if h['end'] is not None else end)-h['start'] >= HOLD_S-1e-9 for h in later):
                continue
            if g['how'] == 'drop':
                if task == 'dd' and at_bar(steps, g['end']):
                    ev.append((g['end'], 6, '跨条踉跄脱手'))
                else:
                    ev.append((g['end'], 3, '3b 抬起后 2 s 内掉了' if g['end']-g['start'] < HOLD_S else '3b 搬运中掉了'))
            else:
                start_xy = obj(task, steps[0], episode)[0][:2]
                st = nearest(steps, g['end'])
                here = obj(task, st, episode)[0][:2]
                if np.linalg.norm(here-start_xy) < .3:
                    ev.append((g['end'], 5, '拿着又放回原处'))
                elif not on_target(task, episode, nearest(steps, g['end']+1.)):
                    ev.append((g['end'], 3, '3c 放错地方'))
        if t_done is not None:
            if not reached_target(task, episode, tools, hold):
                ev.append((t_done, 5, '拿着物体从没走到放的地方'))
            else:
                ev.append((t_done, 4, '说完成时没成功'))
    elif t_done is not None:
        ev.append((t_done, 4, '说完成时没成功'))
    if any(e[1] == 4 for e in ev) and est:
        seen = box_in_last_image(episode, t_done)
        if not seen:
            ev = [e for e in ev if e[1] != 4]
            unclear.append('说完成时箱子不在最后一张图里（第 4 类判不了）')
    if fall is not None:
        ev.append((fall, 6, '摔倒'))
    if not ev and not unclear:
        reason = (episode['summary'] or {}).get('end_reason') or (episode['episode'] or {}).get('failure_reason')
        ev.append((end, 6, f'到时间或名额用完时还在推进（{reason}）'))
    ev.sort(key=lambda e: (round(e[0], 6), e[1]))
    if not ev:
        return {'primary': None, 'unclear': unclear, 'events': [], 'notes': notes}
    p = ev[0]
    return {'primary': p[1], 'sub': p[2][:2] if p[1] == 3 else None, 'detail': p[2], 'at': p[0],
            'secondary': sorted({e[1] for e in ev[1:]}-{p[1]}), 'events': ev, 'unclear': unclear, 'notes': notes}


# ---- phase 1: read --------------------------------------------------------------------------------
def episode_row(task, run, tools, touch, exp6):
    import p3e9_press
    from kimodo_vla.agent.episode_log import load_episode
    episode = load_episode(run)
    ok = success(task, run, episode, tools, exp6)   # first: fills ``tools`` for the box readings
    seed = p3e9_press.episode_seed_of(run) if task == 'box' else None
    r1 = ruler1(task, episode, tools, touch.get(str(seed)) if touch else None)
    if task == 'box' and r1['contact'] and len(r1['cs']['hands']) == 1:
        t_c = r1['cs']['t_c']
        r1['one_hand'] = not any(all(s['hands_closed'][:2]) for s in window(episode['steps'], t_c, t_c+ONE_HAND_S))
    row = {'run': run.name, 'success': ok, 'r1': r1,
           'end_reason': (episode['summary'] or {}).get('end_reason'),
           'arena_failure': (episode['episode'] or {}).get('failure_reason')}
    if not ok:
        row['r2'] = ruler2(task, episode, tools, r1)
    return row


def read_cells(task, ref_pattern, cells, touch, exp6):
    tools = {}

    def cell(pattern):
        out = {}
        for run in sorted(p for p in RUNS.glob(pattern) if (p/'loop').is_dir()):
            m = EPISODE.search(run.name)
            if m:
                out[f'g{m[1]}r{m[2]}'] = episode_row(task, run, tools, touch, exp6)
        return out
    ref = cell(ref_pattern)
    data = {'reference': ref}
    for name, pattern in cells:
        data[name] = cell(pattern)
    for name, rows in data.items():
        for k, row in rows.items():
            row['diff'] = diffs(task, row['r1'], ref[k]['r1']) if k in ref else None
            row['bins'] = bins(task, row, row['diff'])
    return data


def succ_rows(data):
    out = []
    for name, rows in data.items():
        for k, r in rows.items():
            if r['success'] and r['r1']['contact'] and r.get('diff'):
                out.append({'cell': name, 'ep': k, 'd': r['diff']['d'], 'raw': r['diff']['raw'], 'kinds': r['diff']['kinds']})
    return out


# ---- phase 2: ranges and classes ------------------------------------------------------------------
def num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def ranges(rows, kinds):
    out = {}
    for k, kind in kinds.items():
        vals = [r['d'][k] for r in rows if num(r['d'].get(k))]
        if vals:
            w = WIDEN[kind]
            out[k] = (min(vals)-w, max(vals)+w)
    return out


def outside(d, rng):
    bad = []
    for k, (lo, hi) in rng.items():
        v = d.get(k)
        if v == 'no_lift':
            bad.append(f'{k}(没发抬起)')
        elif num(v) and not lo <= v <= hi:
            bad.append(k)
    return bad


def fisher(a_out, a_n, b_out, b_n):
    from scipy.stats import fisher_exact
    return float(fisher_exact([[a_out, a_n-a_out], [b_out, b_n-b_out]], alternative='two-sided')[1])


def med(vals, d=1):
    vals = [v for v in vals if num(v)]
    return '—' if not vals else f'{np.median(vals):.{d}f}（{min(vals):.{d}f}–{max(vals):.{d}f}）'


def fmt(v, d=1):
    return v if isinstance(v, str) else ('—' if v is None else f'{v:.{d}f}')


def range_phase(task, data, extra):
    local_s = succ_rows(data)
    S = local_s+extra
    kinds = {}
    for r in S:
        kinds.update(r['kinds'])
    rng_all = ranges(S, kinds)
    model_s = [r for r in S if r['cell'] != 'reference']
    base = []
    for r in model_s:
        rest = [x for x in S if not (x['cell'] == r['cell'] and x['ep'] == r['ep'])]
        base.append((r, outside(r['d'], ranges(rest, kinds))))
    b_out = sum(1 for _, o in base if o)
    lines = [f'# {task}', '', f'成功集合 S：{len(S)} 个回合（参考 {sum(1 for r in S if r["cell"] == "reference")}，'
             f'模型 {len(model_s)}；本机 {len(local_s)}，另一台抄来 {len(extra)}）', '',
             '| 量 | 见过能成的范围（放宽后） |', '|---|---|']
    lines += [f'| {k} | {lo:.1f} 到 {hi:.1f} |' for k, (lo, hi) in sorted(rng_all.items())]
    lines += ['', f'成功的模型回合留一法在范围外：{b_out}/{len(base)}'] + \
             [f'- {r["cell"]} {r["ep"]}：{", ".join(o)}' for r, o in base if o]
    # widest seen
    lines += ['', '| 量 | 成功的模型回合离参考最远 | 哪一格哪个回合 | 模型 / 参考原值 |', '|---|---|---|---|']
    for k in sorted(kinds):
        cand = [(abs(r['d'][k]), r) for r in model_s if num(r['d'].get(k))]
        if cand:
            v, r = max(cand, key=lambda x: x[0])
            rv = r['raw'].get(k)
            lines.append(f"| {k} | {r['d'][k]:.1f} | {r['cell']} {r['ep']} | {json.dumps(rv, default=lambda x: round(x, 1)) if rv is not None else '—'} |")
    results = {'ranges': rng_all, 'baseline': {'out': b_out, 'n': len(base),
               'list': [{'cell': r['cell'], 'ep': r['ep'], 'out': o} for r, o in base]}, 'cells': {}}
    for name, rows in data.items():
        lines += ['', f'## {name}', '']
        n = len(rows)
        ok = sum(1 for r in rows.values() if r['success'])
        con = {k: r for k, r in rows.items() if r['r1']['contact']}
        lines.append(f'回合 {n}，成功 {ok}，到了接触 {len(con)}（成功 {sum(1 for r in con.values() if r["success"])}）')
        for grp, sel in (('成功', True), ('失败', False)):
            ds = [r['diff']['d'] for r in con.values() if r['success'] == sel and r.get('diff')]
            if not ds:
                continue
            lines.append(f'- {grp}（{len(ds)} 个可比）：' + '；'.join(f'{k} {med([d.get(k) for d in ds])}' for k in sorted(kinds)))
            lifts = [r['r1'].get('lift') for r in con.values() if r['success'] == sel]
            lines.append(f'  - 发了抬起 {sum(1 for x in lifts if x)}/{len(lifts)}，跟手比 {med([x["follow"] for x in lifts if x], 2)}')
        fails = [r for r in con.values() if not r['success'] and r.get('diff')]
        f_out = []
        for r in fails:
            r['out'] = outside(r['diff']['d'], rng_all)
            f_out.append(bool(r['out']))
        test = None
        if name != 'reference':
            if len(fails) >= MIN_GROUP and len(base) >= MIN_GROUP:
                p = fisher(sum(f_out), len(f_out), b_out, len(base))
                test = {'p': p, 'verdict': '失败的回合落在见过能成的范围之外' if p < ALPHA else '说明不了'}
                lines.append(f'- 检验：失败在范围外 {sum(f_out)}/{len(f_out)}，成功（留一法，全任务）{b_out}/{len(base)}，'
                             f'Fisher p = {p:.4f}，{test["verdict"]}')
            else:
                lines.append(f'- 不检验：到了接触的失败 {len(fails)}，任务里成功的模型回合 {len(base)}；失败在范围外 {sum(f_out)}/{len(f_out)}')
        # single-listed bins
        bkeys = sorted({k for r in rows.values() for k in (r.get('bins') or {})})
        for bk in bkeys:
            c_s = Counter(r['bins'][bk] for r in con.values() if r['success'] and bk in (r.get('bins') or {}))
            c_f = Counter(r['bins'][bk] for r in con.values() if not r['success'] and bk in (r.get('bins') or {}))
            lines.append(f'- 单列 {bk}：成功 {dict(c_s)}；失败 {dict(c_f)}')
        # ruler 2
        fl = {k: r for k, r in rows.items() if not r['success']}
        cnt = Counter(r['r2']['primary'] for r in fl.values() if r['r2']['primary'])
        sub = Counter(r['r2']['sub'] for r in fl.values() if r['r2'].get('primary') == 3)
        unc = {k: r['r2']['unclear'] for k, r in fl.items() if not r['r2']['primary']}
        if fl:
            lines.append(f'- 失败 {len(fl)}：' + '，'.join(f'{i} {CLASSES[i]} {cnt.get(i, 0)}' for i in CLASSES)
                         + f'（3a {sub.get("3a", 0)} / 3b {sub.get("3b", 0)} / 3c {sub.get("3c", 0)}），分不清 {len(unc)}')
            lines.append(f'- 主因是 3 或 4：{cnt.get(3, 0)+cnt.get(4, 0)}/{len(fl)}')
            for k, u in unc.items():
                lines.append(f'  - 分不清 {k}：' + '；'.join(u))
            aside = [k for k, r in fl.items() if any(n.startswith('估计差') and float(n.split()[1]) > 100*PERCEIVE_ASIDE_M
                                                       for n in r['r2'].get('notes', []))]
            if aside:
                lines.append(f'  - 旁注：估计差 > 5 cm 的失败回合 {len(aside)} 个')
        results['cells'][name] = {'n': n, 'success': ok, 'contact': len(con), 'fail_out': sum(f_out),
                                  'fail_n': len(f_out), 'test': test, 'classes': dict(cnt), 'sub3': dict(sub),
                                  'unclear': unc}
    # per-episode lines
    for name, rows in data.items():
        lines += ['', f'### {name} 逐回合', '', '| 回合 | 成 | 接触 | 范围外的量 | 差值 | 单列 | 主因 | 次要 |', '|---|---|---|---|---|---|---|---|']
        for k, r in rows.items():
            d = (r.get('diff') or {}).get('d') or {}
            out = r.get('out')
            if r['success'] and name != 'reference':
                out = next((o for x, o in base if x['cell'] == name and x['ep'] == k), None)
            r2 = r.get('r2') or {}
            prim = '—' if r['success'] else (f"{r2['primary']} {r2.get('detail', '')}" if r2.get('primary') else '分不清：'+'；'.join(r2.get('unclear', [])))
            lines.append(f"| {k} | {'成' if r['success'] else '败'} | {'是' if r['r1']['contact'] else '没到'} | "
                         f"{'—' if out is None else (', '.join(out) or '在范围内')} | "
                         f"{' '.join(f'{q}={fmt(v)}' for q, v in sorted(d.items()))} | "
                         f"{' '.join(f'{q}:{v}' for q, v in sorted((r.get('bins') or {}).items()))} | {prim} | "
                         f"{','.join(str(x) for x in r2.get('secondary', [])) or '—'} |")
    return lines, results


# ---- pre-grasp disturbance (README, 0a7df35) ------------------------------------------------------
KIND = {'hand_pose': '伸手', 'walk': '走路', 'turn': '走路', 'pelvis_height': '下蹲', 'torso_pitch': '下蹲'}
TURN_LINE_DEG = 45.


def quat_angle(a, b):
    d = abs(float(np.dot(np.asarray(a, float), np.asarray(b, float))))
    return math.degrees(2*math.acos(min(1., d)))


def pregrasp(task, run):
    from kimodo_vla.agent.episode_log import load_episode
    episode = load_episode(run)
    steps, cmds = episode['steps'], [c for c in episode['commands'] if executed(c)]
    name = 'box' if task == 'box' else 'hammer'
    pose = lambda s: next(o for o in s['objects'] if o['name'] == name)
    first = next((c for c in cmds if closes(c)), None)
    t1 = first['time'] if first else steps[-1]['time']
    seg = [s for s in steps if s['time'] <= t1+1e-9]
    a, b = pose(seg[0]), pose(seg[-1])
    share = Counter()
    for s0, s1 in zip(seg, seg[1:]):
        dmove = float(np.linalg.norm(np.subtract(pose(s1)['position'], pose(s0)['position'])))
        act = next((c for c in reversed(cmds) if c['time'] <= s1['time']+1e-9 and end_time(c) >= s1['time']-1e-9), None)
        share[KIND.get(act['type'], act['type']) if act else '空隙'] += dmove
    tot = sum(share.values())
    return {'closed': first is not None, 'rot_deg': quat_angle(a['quat_wxyz'], b['quat_wxyz']),
            'move_cm': 100*float(np.linalg.norm(np.subtract(b['position'], a['position']))),
            'during': {k: v/tot for k, v in share.most_common()} if tot > 0 else {}}


def pregrasp_phase(task, data, T, extra, listed):
    from scipy.stats import fisher_exact
    rows = {}
    for name, cell in data.items():
        for k, r in cell.items():
            if 'pre' not in r:
                r['pre'] = pregrasp(task, RUNS/r['run'])
    ref_max = max((r['pre']['move_cm'] for r in data['reference'].values() if r['pre']['closed']), default=None)
    lines = [f'# 合手前拨动 {task}', f'本机参考见过的最大平移 {ref_max:.2f} cm' if ref_max is not None else '本机参考没有合手']
    if T is None:
        print('\n'.join(lines))
        return None
    dist = lambda p: p['rot_deg'] > TURN_LINE_DEG or p['move_cm'] > T
    lines.append(f'线：转角 > {TURN_LINE_DEG:.0f}° 或平移 > {T:.2f} cm')
    succ = [dist(r['pre']) for name, cell in data.items() if name != 'reference'
            for r in cell.values() if r['success'] and r['r1']['contact']] + [bool(x) for x in extra]
    b_out, b_n = sum(succ), len(succ)
    lines.append(f'全任务成功的模型回合被拨动：{b_out}/{b_n}（本机 {b_n-len(extra)}，另一台抄来 {len(extra)}）')
    res = {'T': T, 'ref_max': ref_max, 'baseline': [b_out, b_n], 'cells': {}}
    for name, cell in data.items():
        con = [r for r in cell.values() if r['r1']['contact'] and r['pre']['closed']]
        lines += ['', f'## {name}']
        for grp, sel in (('成功', True), ('失败', False)):
            g = [r['pre'] for r in con if r['success'] == sel]
            if g:
                dur = Counter(max(p['during'], key=p['during'].get) for p in g if p['during'])
                lines.append(f"- {grp} {len(g)}：转角 {med([p['rot_deg'] for p in g])}°，平移 {med([p['move_cm'] for p in g])} cm，"
                             f"被拨动 {sum(dist(p) for p in g)}/{len(g)}，拨动最多发生在 {dict(dur)}")
        nc = [r['pre'] for r in cell.values() if not r['pre']['closed']]
        if nc:
            lines.append(f"- 从没合手 {len(nc)}（读到回合结束，不进检验）：转角 {med([p['rot_deg'] for p in nc])}°，平移 {med([p['move_cm'] for p in nc])} cm")
        nc2 = [r['pre'] for r in cell.values() if r['pre']['closed'] and not r['r1']['contact']]
        if nc2:
            lines.append(f"- 合了手但没到接触 {len(nc2)}（不进检验）：被拨动 {sum(dist(p) for p in nc2)}/{len(nc2)}")
        fails = [dist(r['pre']) for r in con if not r['success']]
        test = None
        if name == 'reference':
            pass
        elif name in listed:
            lines.append(f'- 只列数（写定前看过相近的数）：失败被拨动 {sum(fails)}/{len(fails)}')
        elif len(fails) >= MIN_GROUP and b_n >= MIN_GROUP:
            p = float(fisher_exact([[sum(fails), len(fails)-sum(fails)], [b_out, b_n-b_out]], alternative='two-sided')[1])
            test = {'p': p, 'verdict': '失败的回合合手前物体被拨动了' if p < ALPHA else '说明不了'}
            lines.append(f"- 检验：失败被拨动 {sum(fails)}/{len(fails)} 对 成功 {b_out}/{b_n}，Fisher p = {p:.4f}，{test['verdict']}")
        else:
            lines.append(f'- 不检验：到了接触的失败 {len(fails)}，成功模型回合 {b_n}；失败被拨动 {sum(fails)}/{len(fails)}')
        res['cells'][name] = {'fail': [sum(fails), len(fails)], 'test': test}
    lines += ['', '| 格 | 回合 | 成 | 接触 | 转角° | 平移 cm | 被拨动 | 发生在 |', '|---|---|---|---|---|---|---|---|']
    for name, cell in data.items():
        for k, r in cell.items():
            p = r['pre']
            lines.append(f"| {name} | {k} | {'成' if r['success'] else '败'} | {'是' if r['r1']['contact'] else '否'} | "
                         f"{p['rot_deg']:.1f} | {p['move_cm']:.1f} | {'是' if dist(p) else '否'} | "
                         f"{' '.join(f'{a}{b:.0%}' for a, b in p['during'].items())} |")
    print('\n'.join(lines))
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument('phase', choices=('read', 'range', 'pregrasp'))
    p.add_argument('--task', choices=('box', 'dd', 'door'), required=True)
    p.add_argument('--touch')
    p.add_argument('--exp6-dir', type=Path)
    p.add_argument('--ref')
    p.add_argument('--cell', nargs=2, action='append', default=[], metavar=('NAME', 'PATTERN'))
    p.add_argument('--load', type=Path)
    p.add_argument('--extra', default='[]')
    p.add_argument('--out', type=Path)
    p.add_argument('--T', type=float)
    p.add_argument('--listed', nargs='*', default=[])
    p.add_argument('--door-at-tc', action='store_true', help='door, second set')
    a = p.parse_args()
    global DOOR_AT_TC
    DOOR_AT_TC = a.door_at_tc
    if a.phase == 'read':
        touch = json.loads((RUNS/a.touch).read_text()) if a.touch else None
        exp6 = None
        if a.task == 'dd':
            sys.path.insert(0, str(a.exp6_dir))
            import exp6_check as exp6
        data = read_cells(a.task, a.ref, a.cell, touch, exp6)
        ref = data['reference']
        for k, r in ref.items():
            cs = r['r1'].get('cs') or {}
            print(f"REF {k} ok={int(r['success'])} t_c={fmt(cs.get('t_c'), 2)} hands={''.join(h[0] for h in cs.get('hands', []))} "
                  f"pelvis={fmt(100*cs['pelvis_m'] if cs.get('pelvis_m') is not None else None)} torso={fmt(cs.get('torso_deg'))} "
                  f"root={[round(100*x, 1) for x in cs.get('root_local') or []]} "
                  f"wrists={ {s: [round(100*x, 1) for x in w['local']] for s, w in (cs.get('wrist') or {}).items()} } "
                  f"lift={fmt((r['r1'].get('lift') or {}).get('height_cm'))}")
        print('SUCC ' + json.dumps([{**x, 'raw': {k: v for k, v in x['raw'].items()}} for x in succ_rows(data)
                                    if x['cell'] != 'reference'], default=lambda v: round(float(v), 2), separators=(',', ':')))
        if a.out:
            a.out.write_text(json.dumps(data, indent=1, default=float))
    elif a.phase == 'pregrasp':
        data = json.loads(a.load.read_text())
        res = pregrasp_phase(a.task, data, a.T, json.loads(a.extra), set(a.listed))
        if a.out and res is None:   # first pass: keep the per-episode values so the second pass only applies the line
            a.out.write_text(json.dumps(data, default=float))
        elif a.out:
            a.out.write_text(json.dumps({'results': res, 'rows': {n: {k: {'run': r['run'], 'success': r['success'],
                                         'contact': r['r1']['contact'], 'pre': r['pre']} for k, r in c.items()}
                                         for n, c in data.items()}}, indent=1, default=float))
        if res is not None:
            print('SUCCPRE ' + json.dumps([int(r['pre']['rot_deg'] > TURN_LINE_DEG or r['pre']['move_cm'] > a.T)
                                           for n, c in data.items() if n != 'reference' for r in c.values()
                                           if r['success'] and r['r1']['contact']]))
    else:
        data = json.loads(a.load.read_text())
        extra = json.loads(a.extra)
        lines, results = range_phase(a.task, data, extra)
        print('\n'.join(lines))
        if a.out:
            a.out.write_text(json.dumps({'results': results, 'data': data}, indent=1, default=float))


if __name__ == '__main__':
    main()
