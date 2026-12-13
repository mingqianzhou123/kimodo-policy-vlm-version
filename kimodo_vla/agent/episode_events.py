"""Per-episode events under one fixed set of definitions (pilot batch 3, experiment 13; the rules are written in
``agentic/pilot_experiments3/experiment13/README.md`` and were committed before any reading, 0b43787).

The readers work on ``Frames`` (per-record arrays) and a normalised command list, so the same code reads the Arena
box carry (``loop/steps.jsonl``), the Arena double desk hammer and SIMPLE (``bridge-steps.jsonl``). Task-specific
things the caller passes in: which hands count, the region test for "reached the placement area", the settle check
and the success readings. Nothing here changes the frozen judge; it is only called.

Two "held" rules side by side (README):
  A  the existing one: the hands closed and the object at least ``lift_a_m`` above its start;
  B  the hands closed, each counted hand pressing the object (0.2 s centred median >= 1 N; SIMPLE: in contact on most
     records of that window), the object >= 2 cm above its start, and its offset from the hands (heading frame) within
     8 cm of the offset at the start of this closed stretch's first pressing record.
"""
from collections import Counter
import math

import numpy as np

SIDES = ('left', 'right')
F_TOUCH_N = 1.0
LIFT_B_M = .02
DRIFT_M = .08
F_WIN_S = .2
OFF_S = .5
HOLD_S = 2.0
LIFT_RISE_M = .01
POSE_DZ_M = .01
KNOCK_DEG, KNOCK_CM = 45., 9.95
AFTER_LIFT_S = 2.0
NOFORCE_S = .5
EPS = 1e-9


# ---- data --------------------------------------------------------------------------------------
class Frames:
    """Per-record arrays. ``force`` is (N, 2) newtons per hand (NaN where the log has none); ``touch`` (N, 2) bool is
    the per-record contact used by rule B when there is no force (SIMPLE)."""

    def __init__(self, t, closed, wrist, obj, quat, yaw, force=None, touch=None, other=None, fallen=None, arena=None,
                 external=None):
        self.t = np.asarray(t, float)
        self.closed = np.asarray(closed, bool)
        self.wrist = np.asarray(wrist, float)
        self.obj = np.asarray(obj, float)
        self.quat = np.asarray(quat, float)
        self.yaw = np.asarray(yaw, float)
        n = len(self.t)
        self.force = np.full((n, 2), np.nan) if force is None else np.asarray(force, float)
        self.touch = (self.force >= F_TOUCH_N) if touch is None else np.asarray(touch, bool)
        self.other = np.zeros(n) if other is None else np.asarray(other, float)
        self.fallen = np.zeros(n, bool) if fallen is None else np.asarray(fallen, bool)
        self.arena = arena   # list of True / False / None per record, or None
        self.has_force = force is not None
        self.external = None if external is None else np.asarray(external, float)   # object on anything outside the robot

    def __len__(self):
        return len(self.t)

    def at(self, t):
        """Index of the record nearest time t."""
        i = int(np.searchsorted(self.t, t))
        if i <= 0:
            return 0
        if i >= len(self.t):
            return len(self.t)-1
        return i if abs(self.t[i]-t) < abs(self.t[i-1]-t) else i-1


def yaw_of(q):
    w, x, y, z = q
    return math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))


def quat_angle_deg(a, b):
    d = abs(float(np.dot(np.asarray(a, float), np.asarray(b, float))))
    return math.degrees(2*math.acos(min(1., d)))


def box_frames(episode, name='box', contact='box_contact'):
    """Arena logs (box carry, double desk): Frames for object ``name``."""
    steps = episode['steps']
    obj = [next(o for o in s['objects'] if o['name'] == name) for s in steps]
    force = [[float((s.get(contact) or {}).get(f'{h}_n', np.nan)) for h in SIDES] for s in steps]
    return Frames(
        t=[s['time'] for s in steps], closed=[(s.get('hands_closed') or [False, False])[:2] for s in steps],
        wrist=[s['wrist_pos'] for s in steps], obj=[o['position'] for o in obj],
        quat=[o.get('quat_wxyz', [1, 0, 0, 0]) for o in obj], yaw=[yaw_of(s['root_quat']) for s in steps],
        force=force, other=[float((s.get(contact) or {}).get('robot_other_n', 0.) or 0.) for s in steps],
        fallen=[bool(s.get('fallen')) for s in steps], arena=[s.get('arena_success') for s in steps],
        external=[float((s.get(contact) or {}).get('external_n', np.nan)) for s in steps])


# ---- commands ----------------------------------------------------------------------------------
def measured(rec):
    for k in ('measured', 'reference'):
        v = (rec or {}).get(k)
        if isinstance(v, dict) and 'root' in v:
            return v
    return None


def end_time(c):
    return (c.get('end') or {}).get('time', c['time'])


def executed(c, refused):
    return not refused(c)


def closes(c, side=None):
    if c['type'] != 'hand':
        return False
    cmd = c['command']
    return cmd.get(side) == 'close' if side else 'close' in (cmd.get('left'), cmd.get('right'))


def opens(c):
    return c['type'] == 'hand' and 'open' in (c['command'].get('left'), c['command'].get('right'))


def pose_dz(c):
    """Target wrist-midpoint height minus the measured one at the command's start (hand_pose only)."""
    target = [w['position'] for w in ((c.get('target') or {}).get('wrists') or {}).values()]
    now = [w['position'] for w in ((c.get('measured') or {}).get('wrists') or {}).values()]
    if not (target and now):
        return None
    return float(np.mean([p[2] for p in target])-np.mean([p[2] for p in now]))


# ---- held rules --------------------------------------------------------------------------------
def _window_bounds(t, half):
    return np.searchsorted(t, t-half-EPS, 'left'), np.searchsorted(t, t+half+EPS, 'right')


def pressing(fr, hands):
    """Per record and hand: the 0.2 s centred median force >= 1 N (or, without force, contact on more than half of the
    window's records)."""
    lo, hi = _window_bounds(fr.t, F_WIN_S/2)
    out = np.zeros((len(fr), 2), bool)
    for h in hands:
        if fr.has_force:
            col = fr.force[:, h]
            out[:, h] = [np.nanmedian(col[a:b]) >= F_TOUCH_N if np.isfinite(col[a:b]).any() else False
                         for a, b in zip(lo, hi)]
        else:
            col = fr.touch[:, h].astype(float)
            out[:, h] = [col[a:b].mean() > .5 for a, b in zip(lo, hi)]
    return out


def heading_offset(fr, i, hands):
    """Object centre minus the midpoint of the counted wrists, rotated into the pelvis heading frame."""
    mid = fr.wrist[i, list(hands)].mean(axis=0)
    c, s = math.cos(-fr.yaw[i]), math.sin(-fr.yaw[i])
    d = fr.obj[i]-mid
    return np.array([c*d[0]-s*d[1], s*d[0]+c*d[1], d[2]])


def held_a(fr, rest, lift_m, hands):
    up = fr.obj[:, 2]-rest >= lift_m-EPS
    return up & fr.closed[:, list(hands)].all(axis=1)


def held_b(fr, rest, hands, press=None):
    """Rule B for one set of hands that must all be closed and pressing (box: both; hammer, SIMPLE: one)."""
    hands = list(hands)
    press = pressing(fr, hands) if press is None else press
    closed = fr.closed[:, hands].all(axis=1)
    pr = press[:, hands].all(axis=1)
    up = fr.obj[:, 2]-rest >= LIFT_B_M-EPS
    out = np.zeros(len(fr), bool)
    anchor = None
    for i in range(len(fr)):
        if not closed[i]:
            anchor = None
            continue
        if anchor is None and pr[i]:
            anchor = heading_offset(fr, i, hands)
        if anchor is None:
            continue
        out[i] = pr[i] and up[i] and np.linalg.norm(heading_offset(fr, i, hands)-anchor) <= DRIFT_M+EPS
    return out


B2_HAND_N = .1      # added column B2 (README, after the first vscx reading): each hand touches the object
B2_SUPPORT_N = 1.0  # nothing outside the robot and no other robot body carries the object (0.2 s medians)


def _median_series(t, col):
    lo, hi = _window_bounds(t, F_WIN_S/2)
    return np.array([np.nanmedian(col[a:b]) if np.isfinite(col[a:b]).any() else np.nan for a, b in zip(lo, hi)])


def held_b2(fr, rest, hands):
    """Column B2 (added after the first vscx reading, README): the counted hands closed, each counted hand touching
    the object (0.2 s median >= 0.1 N), and neither anything outside the robot nor another robot body carrying it
    (0.2 s medians of external_n and robot_other_n < 1 N). No height condition: the target shelf can be lower than
    the table, and an object resting on anything already fails the external condition. None when the log has no
    external force."""
    if fr.external is None or not np.isfinite(fr.external).any() or not fr.has_force:
        return None
    hands = list(hands)
    ext = _median_series(fr.t, fr.external)
    oth = _median_series(fr.t, fr.other)
    hf = np.stack([_median_series(fr.t, fr.force[:, h]) for h in hands], 1)
    return (fr.closed[:, hands].all(axis=1) & (hf >= B2_HAND_N).all(axis=1)
            & (ext < B2_SUPPORT_N) & (oth < B2_SUPPORT_N))


def any_hand(fr, per_hand_fn):
    """Single-hand tasks: held if either hand alone satisfies the rule; also which hand (first that holds)."""
    cols = [per_hand_fn((h,)) for h in range(2)]
    held = cols[0] | cols[1]
    which = np.where(cols[0], 0, np.where(cols[1], 1, -1))
    return held, which


# ---- segments ----------------------------------------------------------------------------------
def segments(fr, held):
    """Runs of ``held``; each ends at the first record from which it stays false OFF_S seconds. end None = held to the
    log's end."""
    segs, start, off = [], None, None
    for i in range(len(fr)):
        if held[i]:
            start = i if start is None else start
            off = None
        elif start is not None:
            off = i if off is None else off
            if fr.t[i]-fr.t[off] >= OFF_S-EPS:
                segs.append((start, off))
                start, off = None, None
    if start is not None:
        segs.append((start, None))
    return segs


def first_run(fr, held, length_s=HOLD_S):
    """(start, completed) times of the first stretch of ``held`` lasting length_s; None if none."""
    start = None
    for i in range(len(fr)):
        if held[i]:
            start = i if start is None else start
            if fr.t[i]-fr.t[start] >= length_s-EPS:
                return float(fr.t[start]), float(fr.t[i])
        else:
            start = None
    return None


# ---- command at a moment -----------------------------------------------------------------------
CATEGORY = {'walk': '走', 'turn': '转', 'pelvis_height': '骨盆高度', 'torso_pitch': '躯干前倾'}


def category(c, lift_indices=()):
    if c['type'] == 'hand':
        return '合手' if closes(c) else '张手'
    if c['type'] == 'hand_pose':
        if c['index'] in lift_indices:
            return '抬起'
        dz = pose_dz(c)
        if dz is None:
            return '伸手'
        return '抬起' if dz > POSE_DZ_M else ('放低' if dz < -POSE_DZ_M else '平移')
    if c['index'] in lift_indices:
        return '抬起'
    return CATEGORY.get(c['type'], c['type'])


def running(cmds, t, lift_indices=()):
    """(category, index, between?) of the executed command running at t; between two commands '指令之间' + the
    previous one."""
    started = [c for c in cmds if c['time'] <= t+EPS]
    if not started:
        return {'cat': '开始之前', 'index': None, 'between': False}
    c = started[-1]
    cat = category(c, lift_indices)
    if t > end_time(c)+EPS:
        return {'cat': '指令之间', 'index': c['index'], 'between': True, 'prev': cat}
    return {'cat': cat, 'index': c['index'], 'between': False}


# ---- the event row -----------------------------------------------------------------------------
def lift_commands(fr, cmds, hands_of_close):
    """Every executed hand_pose / pelvis_height / torso_pitch that starts with a hand closed and whose closed wrists
    (measured at start and end) rise >= 1 cm."""
    out = []
    for c in cmds:
        if c['type'] not in ('hand_pose', 'pelvis_height', 'torso_pitch'):
            continue
        a, b = measured(c), measured(c.get('end'))
        i = fr.at(c['time'])
        hands = [h for h in hands_of_close if fr.closed[i, h]]
        if a is None or b is None or not hands:
            continue
        z = lambda m: np.mean([m['wrists'][SIDES[h]]['position'][2] for h in hands])
        try:
            rise = float(z(b)-z(a))
        except (KeyError, TypeError):
            continue
        if rise >= LIFT_RISE_M-EPS:
            out.append({'index': c['index'], 'type': c['type'], 'time': c['time'], 'end': end_time(c), 'rise_cm': 100*rise})
    return out


def first_lift_311(fr, cmds, t_c, hands_c):
    """3-11's first lift (p3e9_xtask.lift_reading): after t_c, the first executed hand_pose / pelvis_height /
    torso_pitch whose closed-and-touching hands (at t_c) rise >= 1 cm measured start to end."""
    if t_c is None:
        return None
    for c in cmds:
        if c['type'] not in ('hand_pose', 'pelvis_height', 'torso_pitch') or c['time'] < t_c-EPS:
            continue
        a, b = measured(c), measured(c.get('end'))
        if a is None or b is None:
            continue
        try:
            rise = float(np.mean([b['wrists'][SIDES[h]]['position'][2] for h in hands_c])
                         - np.mean([a['wrists'][SIDES[h]]['position'][2] for h in hands_c]))
        except (KeyError, TypeError):
            continue
        if rise >= LIFT_RISE_M-EPS:
            return {'index': c['index'], 'type': c['type'], 'time': c['time'], 'end': end_time(c), 'rise_cm': 100*rise}
    return None


def episode_events(fr, commands, refused, *, rest, quat0, lift_a_m, hands, single_hand=False, reached_fn=None,
                   settle=None, done=None, success=None, close_measured=None):
    """One event row (README "事件表"). ``commands``: load_episode's merged list; ``refused``: the frozen judge's.
    ``hands``: hand indices that must hold (box (0, 1); single-hand tasks: both candidates, any one holds).
    ``reached_fn(pos) -> bool``: inside the placement area (None = the task has none). ``settle``: dict from the
    caller ({'settled': True/False/None, 'openings': [...]}). ``done``: {'said': bool, 'time': float|None,
    'end_reason': str}. ``success``: the caller's success readings (dict). ``close_measured``: 3-11's requirement
    that the closing command carries a measured state (box: True)."""
    cmds = [c for c in commands if not refused(c)]
    ref = [c for c in commands if refused(c)]
    n, t = len(fr), fr.t
    row = {'end_time': float(t[-1])}

    # 1. touch
    any_touch = fr.touch.any(axis=1)
    row['t_touch'] = float(t[np.argmax(any_touch)]) if any_touch.any() else None
    closed_touch = (fr.touch & fr.closed)
    k = np.argmax(closed_touch.any(axis=1)) if closed_touch.any() else None
    row['t_c'] = None if k is None else float(t[k])
    hands_c = [] if k is None else [h for h in range(2) if closed_touch[k, h]]
    row['t_c_hands'] = [SIDES[h] for h in hands_c]
    body = fr.other >= F_TOUCH_N
    row['t_body_touch'] = float(t[np.argmax(body)]) if body.any() else None

    # 2. before the first closing
    first_close = next((c for c in cmds if closes(c)), None)
    t1 = first_close['time'] if first_close else float(t[-1])
    i1 = fr.at(t1)
    row['closed_ever_cmd'] = first_close is not None
    row['pre_move_cm'] = 100*float(np.linalg.norm(fr.obj[i1]-fr.obj[0]))
    row['pre_rot_deg'] = quat_angle_deg(fr.quat[0], fr.quat[i1])
    if row['t_touch'] is not None and row['t_touch'] <= t1+EPS:
        i0 = fr.at(row['t_touch'])
        row['pre_move_after_touch_cm'] = 100*float(np.linalg.norm(fr.obj[i1]-fr.obj[i0]))
        row['pre_rot_after_touch_deg'] = quat_angle_deg(fr.quat[i0], fr.quat[i1])
    else:
        row['pre_move_after_touch_cm'] = row['pre_rot_after_touch_deg'] = None
    row['knocked'] = row['pre_rot_deg'] > KNOCK_DEG or row['pre_move_cm'] > KNOCK_CM
    knock_t = None
    for i in range(i1+1):
        if (100*np.linalg.norm(fr.obj[i]-fr.obj[0]) > KNOCK_CM or quat_angle_deg(fr.quat[0], fr.quat[i]) > KNOCK_DEG):
            knock_t = float(t[i])
            break
    row['knock_time'] = knock_t

    # 3. closings and lifts
    row['closings'] = [{'index': c['index'], 'time': c['time'], 'end': end_time(c),
                        'hands': [s for s in SIDES if c['command'].get(s) == 'close']} for c in cmds if closes(c)]
    row['lifts'] = lift_commands(fr, cmds, list(hands) if not single_hand else [0, 1])
    lift_idx = {x['index'] for x in row['lifts']}
    first = first_lift_311(fr, cmds, row['t_c'], hands_c) if (close_measured is not False) else None
    row['first_lift'] = first
    row['single_hand'] = single_hand
    row['both_closed_ever'] = bool(fr.closed[:, list(hands)].all(axis=1).any()) if not single_hand else bool(fr.closed.any())

    # held rules
    if single_hand:
        ha, which_a = any_hand(fr, lambda hh: held_a(fr, rest, lift_a_m, hh))
        press = pressing(fr, [0, 1])
        hb, which_b = any_hand(fr, lambda hh: held_b(fr, rest, hh, press))
        noforce = ha & ~(press.any(axis=1))
        hb2 = None if fr.external is None else any_hand(fr, lambda hh: held_b2(fr, rest, hh))[0]
    else:
        ha = held_a(fr, rest, lift_a_m, hands)
        press = pressing(fr, hands)
        hb = held_b(fr, rest, hands, press)
        noforce = ha & ~press[:, list(hands)].all(axis=1)
        hb2 = held_b2(fr, rest, hands)
    dt = np.diff(t, append=t[-1])
    row['a_without_force_s'] = float(dt[noforce].sum())

    def offset(i):
        if single_hand:
            h = 0 if fr.closed[i, 0] and press[i, 0] else 1
            return heading_offset(fr, i, (h,))
        return heading_offset(fr, i, hands)

    rules = [('A', ha), ('B', hb)] + ([('B2', hb2)] if hb2 is not None else [])
    row['rules'] = [n for n, _ in rules]
    if hb2 is not None:
        row['a_body_carried_s'] = float(dt[ha & (_median_series(t, fr.other) >= B2_SUPPORT_N)].sum())
    for name, held in rules:
        r = {}
        r['ever'] = bool(held.any())
        r['first_held'] = float(t[np.argmax(held)]) if held.any() else None
        # 4. second 2 after the first lift's end
        if first is None:
            r['at_lift_end_2s'] = None
            r['window_short'] = False
        else:
            tr = first['end']+AFTER_LIFT_S
            r['window_short'] = bool(t[-1] < tr-EPS)
            r['at_lift_end_2s'] = bool(held[fr.at(tr)])
            r['at_lift_end_1s'] = bool(held[fr.at(first['end']+1.)])
        # 5. ever held 2 s
        run = first_run(fr, held)
        r['held_2s'] = run is not None
        r['held_2s_from'], r['held_2s_at'] = run if run else (None, None)
        # 6. releases
        rel = []
        for a, b in segments(fr, held):
            last = (b-1) if b is not None else n-1
            while last > a and not held[last]:
                last -= 1
            o0, o1 = offset(a), offset(last)
            item = {'start': float(t[a]), 'held_s': float(t[last]-t[a]),
                    'slide_cm': 100*float(np.linalg.norm(o1-o0)), 'slide_z_cm': 100*float(o1[2]-o0[2])}
            if b is None:
                item['to_end'] = True
            else:
                tb = float(t[b])
                item.update(to_end=False, time=tb, how='先张手' if not fr.closed[b, list(hands)].all() else '手合着、物体没了',
                            running=running(cmds, tb, lift_idx),
                            dz_after_1s_cm=100*float(fr.obj[fr.at(tb+1.), 2]-rest),
                            on_target_after=on_target_between(fr, tb, tb+ON_TARGET_S),
                            after_first_lift_end_s=None if first is None else tb-first['end'])
            rel.append(item)
        r['segments'] = rel
        r['releases'] = [x for x in rel if not x['to_end']]
        r['held_at_end'] = bool(rel and rel[-1]['to_end'])
        r['regrasped'] = len(rel) >= 2
        # walks / turns while held
        r['walk_while_held'] = sum(1 for c in cmds if c['type'] in ('walk', 'turn') and held[fr.at(c['time'])])
        r['walk_refused_while_held'] = sum(1 for c in ref if c['type'] in ('walk', 'turn') and held[fr.at(c['time'])])
        # 8. reached the placement area while held
        r['reached'] = None if reached_fn is None else bool(any(held[i] and reached_fn(fr.obj[i]) for i in range(n)))
        row[name] = r

    # 7. refusals
    row['refused'] = [{'index': c['index'], 'time': c['time'], 'type': c['type']} for c in ref]
    # 9-11
    row['settle'] = settle or {}
    row['done'] = done or {}
    row['success'] = success or {}
    if done and done.get('time') is not None:
        i = fr.at(done['time'])
        for name, held in rules:
            row['done'][f'held_{name}_at_done'] = bool(held[i])
    row['fall_time'] = float(t[np.argmax(fr.fallen)]) if fr.fallen.any() else None
    row['arena_any'] = None if fr.arena is None else bool(any(a for a in fr.arena if a))
    row['empty_grasp_time'] = empty_grasp(fr, cmds, hands, single_hand)
    for name in row['rules']:
        row[name]['earliest'] = earliest(row, name)
        row[name]['cause'] = direct_cause(row, name)
        row[name]['cause_v2'] = direct_cause_v2(row, name)
        row[name]['tags'] = tags(row, name)
    return row


ON_TARGET_S = 1.5   # added column (README): a release followed within this long by Arena's on-target flag is a put-down


def on_target_between(fr, t0, t1):
    if fr.arena is None:
        return None
    vals = [fr.arena[i] for i in range(len(fr)) if t0-EPS <= fr.t[i] <= t1+EPS and fr.arena[i] is not None]
    return bool(any(vals)) if vals else None


def direct_cause_v2(row, name):
    """Added column (README, after the first vscx reading): as direct_cause, but a settled episode goes to 8 first, and
    a release with the hands closed that is followed within 1.5 s by Arena's on-target flag is a put-down, not a drop."""
    r = row[name]
    if row['fall_time'] is not None:
        return '1 摔倒'
    if not row['both_closed_ever']:
        return '2 手从没合上' if row.get('single_hand') else '2 两手从没同时合上'
    if not r['ever']:
        return '3 合上了但从没拿着'
    if row.get('no_placement'):   # SIMPLE pick tasks: no placing step; success = the official lift
        if row['success'].get('cut'):
            return '0 成功'
        last = r['segments'][-1]
        if last['to_end']:
            return '6p 到结束还拿着，没到官方成功'
        if last['how'] == '手合着、物体没了':
            return '4 掉了（最后一段手合着、物体没了，之后没再拿着）'
        return '5p 自己张手放下了'
    settled = row['settle'].get('settled')
    if settled:
        return '8 放稳了，截断判定没成' if not row['success'].get('cut') else '0 成功'
    last = r['segments'][-1]
    reached = r['reached']
    put_down = (not last['to_end']) and last.get('on_target_after')
    if not last['to_end'] and last['how'] == '手合着、物体没了' and not put_down:
        return '4 掉了（最后一段手合着、物体没了，之后没再拿着）'
    if not last['to_end'] and not put_down and reached is False:
        return '5 自己放下了，从没进入放置区域'
    if last['to_end'] and reached is False:
        return '6 到结束还拿着，没进入放置区域'
    if settled is None:
        return '7w 进入过放置区域，放没放稳窗口不够'
    return '7 进入过放置区域（或放到层板上），没放稳'


def empty_grasp(fr, cmds, hands, single_hand):
    """Start of the first executed closing after which, while the hands stay closed, no closed hand presses >= 1 N."""
    for c in cmds:
        if not closes(c):
            continue
        i = fr.at(end_time(c))
        hs = [0, 1] if single_hand else list(hands)
        if not fr.closed[i, hs].any():
            continue
        j = i
        touched = False
        while j < len(fr) and fr.closed[j, hs].any():
            if (fr.touch[j] & fr.closed[j]).any():
                touched = True
                break
            j += 1
        if not touched:
            return float(c['time'])
    return None


def earliest(row, name):
    ev = []
    if row['knock_time'] is not None:
        ev.append((row['knock_time'], 1, '被拨动'))
    if row['refused']:
        ev.append((row['refused'][0]['time'], 2, '被拒收'))
    if row['empty_grasp_time'] is not None:
        ev.append((row['empty_grasp_time'], 3, '空抓'))
    if row[name]['releases']:
        ev.append((row[name]['releases'][0]['time'], 4, '离手'))
    if row['fall_time'] is not None:
        ev.append((row['fall_time'], 5, '摔倒'))
    d = row['done']
    if d.get('said') and not row['success'].get('cut'):
        ev.append((d['time'] if d.get('time') is not None else row['end_time'], 6, '说了完成但没成'))
    if d.get('end_reason') in ('command_budget', 'commander_call_budget', 'refused_replies', 'time_budget'):
        ev.append((row['end_time'], 7, '名额或时间用完'))
    if not ev:
        return {'what': '无', 'time': None}
    tm, _, what = min(ev)
    return {'what': what, 'time': tm}


def direct_cause(row, name):
    r = row[name]
    if row['fall_time'] is not None:
        return '1 摔倒'
    if not row['both_closed_ever']:
        return '2 手从没合上' if row.get('single_hand') else '2 两手从没同时合上'
    if not r['ever']:
        return '3 合上了但从没拿着'
    if row.get('no_placement'):   # SIMPLE pick tasks: no placing step; success = the official lift
        if row['success'].get('cut'):
            return '0 成功'
        last = r['segments'][-1]
        if last['to_end']:
            return '6p 到结束还拿着，没到官方成功'
        if last['how'] == '手合着、物体没了':
            return '4 掉了（最后一段手合着、物体没了，之后没再拿着）'
        return '5p 自己张手放下了'
    last = r['segments'][-1]
    reached = r['reached']
    if not last['to_end'] and last['how'] == '手合着、物体没了':
        return '4 掉了（最后一段手合着、物体没了，之后没再拿着）'
    if not last['to_end'] and last['how'] == '先张手' and reached is False:
        return '5 自己放下了，从没进入放置区域'
    if last['to_end'] and reached is False:
        return '6 到结束还拿着，没进入放置区域'
    settled = row['settle'].get('settled')
    if reached is not False and settled is False:
        return '7 进入过放置区域，没放稳'
    if settled is None and reached is not False:
        return '7w 进入过放置区域，放没放稳窗口不够'
    if settled and not row['success'].get('cut'):
        return '8 放稳了，截断判定没成'
    return '9 其他'


def tags(row, name):
    r, d = row[name], row['done']
    out = []
    if row['knocked']:
        out.append('被拨动过')
    if row['refused']:
        out.append('被拒收过')
    if r['walk_refused_while_held']:
        out.append('拿着时走或转被拒')
    if row['empty_grasp_time'] is not None:
        out.append('空抓过')
    if r['releases']:
        out.append('离手过')
    if r['regrasped']:
        out.append('重新拿起过')
    if r['walk_while_held'] and r['reached'] is False:
        out.append('走错地方')
    if d and not d.get('said'):
        out.append('没说完成')
    if d.get('said') and row['settle'].get('settled') is not True:
        out.append('说早了')
    elif d.get('said') and row['settle'].get('settled') and d.get('time') is not None and \
            row['settle'].get('settled_at') is not None and d['time'] < row['settle']['settled_at']+5.-EPS:
        out.append('说早了（放稳前不到 5 s）')
    if row['a_without_force_s'] >= NOFORCE_S-EPS:
        out.append('手上没力却 A 判拿着')
    if row['fall_time'] is not None:
        out.append('摔倒')
    if r.get('window_short') or row['settle'].get('settled') is None:
        out.append('窗口不够')
    if d.get('end_reason') in ('command_budget', 'commander_call_budget', 'refused_replies', 'time_budget'):
        out.append('名额用完')
    return out


# ---- per-cell summaries ------------------------------------------------------------------------
def release_bins(rows, name, first_only=True):
    cats, delay = Counter(), Counter()
    for r in rows:
        rel = r[name]['releases'][:1] if first_only else r[name]['releases']
        for x in rel:
            run = x['running']
            cats[run['cat'] if run['cat'] != '指令之间' else f"指令之间（前一条{run['prev']}）"] += 1
            d = x.get('after_first_lift_end_s')
            delay['没有首次抬起' if d is None else ('< 2 s' if d < 2 else ('2–10 s' if d <= 10 else '> 10 s'))] += 1
    return cats, delay


def command_sources(episode):
    """Command index -> 'model' / 'reference' / 'program' from the call that produced it (vlm.jsonl 'ladder' or
    'source'); same rule as pilot 3 experiment 2's ``sources``, with programs named."""
    calls = {v.get('call'): v for v in episode.get('vlm') or []}
    out = {}
    for c in episode['commands']:
        call = calls.get(c.get('source_call')) or {}
        ladder = call.get('ladder') or {}
        src = ladder.get('source') or ('reference' if c.get('budget_exempt') else None)
        if src is None:
            src = 'program' if call.get('source') == 'program' else 'model'
        out[c['index']] = src
    return out
