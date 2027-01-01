"""Pilot batch 3, experiment 2: the staged funnel, observation time by ending, and drop timing, from existing episode
logs only (rules in experiment2/README.md, written before computing). No simulator, no model.

    python agentic/pilot_experiments3/experiment2/exp2_funnel.py \\
        --cell step1 <folder with exp5eval-...-g0r00 ...> --cell step2 <folder> \\
        --drops step1 --compare step2 --out <json outside the repository>

Each ``--cell NAME FOLDER``: every sub-folder of FOLDER that holds ``loop/`` and ends in ``-g<d>r<dd>`` is one
episode. ``--drops NAME``: the drop-timing table for that cell's episodes that the frozen judge (cut at done) puts on
link 5; ``--compare NAME``: the same layouts in that cell, for the grip comparison. The frozen judge
(``kimodo_vla/agent/judge.py``) and experiment 5's readings (``exp5_analysis``) are called, never changed.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PILOTS2 = HERE.parents[1]/'pilot_experiments2'
for _p in (HERE.parents[2], HERE.parents[1]/'scripts', PILOTS2/'experiment4', PILOTS2/'experiment5'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from kimodo_vla.agent.judge import kept_after, refused, value  # noqa: E402

EPISODE = re.compile(r'-g(\d)r(\d\d)$')
THRESHOLDS = PILOTS2/'experiment3'/'exp3_thresholds.json'
STAGES = [('closed', '1 两手合上'), ('lifted', '2 抬起 5 cm'), ('held_2s', '3 拿住至少 2 s'),
          ('held_at_carry', '4 参考开始搬运时还拿着'), ('reached', '5 带进放置区域'), ('on_board', '6 放到层板上'),
          ('hands_off', '7 两手离开'), ('settled', '8 松手后 5 s 还在（物理上放稳）'), ('said_done', '9 模型正确说了完成')]
MOVED_M = .01        # README section 0
HOLD_S = 2.0         # funnel stage 3
TABLE_M = .01        # drop timing: "back at table height"
GRIP_WINDOW_S = .2
SERIES_STEP_S = .1


def thresholds():
    return json.loads(THRESHOLDS.read_text())


# ---- small readers ------------------------------------------------------------------------------
def box(step):
    return next((o for o in step.get('objects') or [] if o['name'] == 'box'), None)


def rest_z(episode):
    b = next((o for o in (episode.get('scene') or {}).get('objects') or [] if o['name'] == 'box'), None)
    return (b or box(episode['steps'][0]))['position'][2]


def closed(step):
    return all((step.get('hands_closed') or [False, False])[:2])


def opened(step):
    return not any((step.get('hands_closed') or [True, True])[:2])


def forces(step):
    c = step.get('box_contact') or {}
    return float(c.get('left_n', np.nan)), float(c.get('right_n', np.nan))


def gap(step):
    w = np.asarray(step['wrist_pos'], float)
    return float(np.linalg.norm(w[0]-w[1]))


def holding(step, rest, lifted_m):
    """README: both hands closed and the box centre at least lifted_height_m above where it started."""
    b = box(step)
    return closed(step) and b is not None and b['position'][2]-rest >= lifted_m


def sources(episode):
    """Command index -> 'model' / 'reference' from the call that produced it (vlm.jsonl 'ladder'), else 'model'."""
    calls = {v.get('call'): v for v in episode.get('vlm') or []}
    out = {}
    for c in episode['commands']:
        ladder = (calls.get(c.get('source_call')) or {}).get('ladder') or {}
        out[c['index']] = ladder.get('source') or ('reference' if c.get('budget_exempt') else 'model')
    return out


def end_time(c):
    return (c.get('end') or {}).get('time', c['time'])


def is_hand(c, what):
    return c['type'] == 'hand' and what in (c['command'].get('left'), c['command'].get('right'))


def step_at(steps, t):
    times = np.array([s['time'] for s in steps])
    return steps[min(int(np.searchsorted(times, t-1e-9)), len(steps)-1)]


# ---- section 0: the first reach ----------------------------------------------------------------
def first_reach_moved(episode):
    """(moved metres, yaw change degrees) of the box between the start of the first executed hand_pose and the start
    of the next command (or the reach's end); None without a reach."""
    cmds = [c for c in episode['commands'] if not refused(c)]
    k = next((i for i, c in enumerate(cmds) if c['type'] == 'hand_pose'), None)
    if k is None:
        return None
    t0 = cmds[k]['time']
    t1 = cmds[k+1]['time'] if k+1 < len(cmds) else end_time(cmds[k])
    a, b = box(step_at(episode['steps'], t0)), box(step_at(episode['steps'], t1))
    yaw = abs((b.get('yaw_deg', 0.)-a.get('yaw_deg', 0.)+180.) % 360.-180.)
    return float(np.linalg.norm(np.subtract(b['position'], a['position']))), float(yaw)


# ---- the funnel ---------------------------------------------------------------------------------
def openings(episode):
    """Hand openings after the first closing (released_and_kept's list), times only."""
    cmds = [c for c in episode['commands'] if not refused(c)]
    first = next((c['time'] for c in cmds if is_hand(c, 'close')), None)
    return [] if first is None else [c['time'] for c in cmds if is_hand(c, 'open') and c['time'] > first]


def funnel(episode, t, done_time=None, end_reason=None):
    """Per-stage True / False / None (None = observation time not enough, stages 8-9 only), cumulative; plus the
    moments used."""
    from exp5_analysis import staged
    steps, cmds = episode['steps'], episode['commands']
    rest, lifted_m, off = rest_z(episode), value(t, 'lifted_height_m'), value(t, 'place_hands_off_n')
    src = sources(episode)
    hold = [holding(s, rest, lifted_m) for s in steps]
    out = {'closed': any(closed(s) for s in steps)}
    t_lift = next((s['time'] for s, h in zip(steps, hold) if h), None)
    out['lifted'] = t_lift is not None
    run_start, held2 = None, None
    for s, h in zip(steps, hold):
        run_start = (run_start if run_start is not None else s['time']) if h else None
        if run_start is not None and s['time']-run_start >= HOLD_S-1e-9:
            held2 = run_start
            break
    out['held_2s'] = held2 is not None
    carrier = 'reference' if 'reference' in src.values() else None   # README: cells without a reference, anyone
    carry = None if t_lift is None else next(
        (c for c in cmds if (carrier is None or src[c['index']] == carrier) and c['type'] in ('walk', 'turn')
         and c['time'] >= t_lift-1e-9 and not refused(c)), None)
    out['held_at_carry'] = carry is not None and holding(step_at(steps, carry['time']), rest, lifted_m)
    out['reached'] = staged(episode, lifted_m)[1]
    t_board = next((s['time'] for s in steps if s.get('arena_success')), None)
    out['on_board'] = t_board is not None
    out['hands_off'] = t_board is not None and any(
        s['time'] >= t_board and opened(s) and max(forces(s)) < off for s in steps)
    kept = [(o, kept_after(steps, o, t)) for o in openings(episode)]
    settled_at = next((o for o, k in kept if k), None)
    out['settled'] = True if settled_at is not None else (None if any(k is None for _, k in kept) else False)
    out['said_done'] = (None if out['settled'] is None else bool(
        out['settled'] and end_reason == 'commander_done' and done_time is not None and done_time >= settled_at-1e-9))
    passed, cum = True, {}
    for key, _ in STAGES:
        v = out[key]
        if passed is None:
            cum[key] = None
        elif not passed:
            cum[key] = False
        else:
            cum[key] = v
        passed = cum[key]
    return {'stages': out, 'cumulative': cum, 't_lift': t_lift, 'held_2s_from': held2,
            'carry_start': carry['time'] if carry else None, 'settled_opening': settled_at,
            'openings': [{'time': o, 'kept': k} for o, k in kept]}


def observation_time(episode, t, done_time):
    """Seconds of log after the last hand opening (after the first closing), in the cut log (to done) and the whole
    log; None without an opening."""
    o = openings(episode)
    if not o:
        return None
    last, end = o[-1], episode['steps'][-1]['time']
    cut_end = min(end, done_time) if done_time is not None else end
    hold = value(t, 'place_hold_s')
    return {'last_opening': last, 'cut_after_s': cut_end-last, 'full_after_s': end-last,
            'cut_enough': cut_end-last >= hold, 'full_enough': end-last >= hold}


def ending(summary):
    """The loop's end_reason (kimodo_vla/agent/loop.py) in the README's three kinds; no summary = Arena ended first."""
    reason = (summary or {}).get('end_reason')
    if reason == 'commander_done':
        return '模型宣布完成'
    if reason in ('command_budget', 'commander_call_budget', 'refused_replies', 'time_budget'):
        return '名额用完'
    if summary is None or reason == 'arena_ended':
        return 'Arena 结束'
    return f'其他（{reason}）'


# ---- drop timing --------------------------------------------------------------------------------
# The reference's queue items by stage (exp4_ladder.GRASP_TAGS / PLACE_TAGS, exp3_scripted.TaskScript): names in order.
QUEUE_NAMES = {'approach': ['走近'], 'carry': ['搬运行走'],
               'grasp': ['靠近路径', '靠近路径', '靠近路径', '合手', '往里压', '抬起', '往身体收', '后退'],
               'place': ['调高度（insert）', '调高度（insert check）', '走进货架', '放下', '松开', '张手', '撤手', '退开',
                         '张手', '张手']}
OWNED = {1: ('stance',), 2: ('stance', 'hands'), 3: ('stance', 'hands'), 4: ('stance', 'hands'), 5: ('stance', 'hands', 'hand')}


def commander(episode):
    """'程序' when the calls come from a written program (vlm.jsonl source 'program'), else '模型'."""
    return '程序' if any(v.get('source') == 'program' for v in episode.get('vlm') or []) else '模型'


def ladder_step(episode):
    return next(((v.get('ladder') or {}).get('step') for v in episode.get('vlm') or [] if v.get('ladder')), None)


def reference_names(episode):
    """Reference command index -> which queue item it is, read from loop/ladder.jsonl's 'reference plan' events in
    order (the ladder hands the reference's items out in queue order; items the step leaves to the model are skipped,
    and the insert check is skipped when it returned nothing). Empty without ladder events."""
    events, step = episode.get('ladder') or [], ladder_step(episode)
    if not events or step not in OWNED:
        return {}
    items = []
    for e in events:
        if e.get('event') != 'reference plan':
            continue
        names = QUEUE_NAMES.get(e['stage'], [])
        for i, kind in enumerate(e['items']):
            name = names[i] if i < len(names) else names[-1] if names else e['stage']
            if kind in OWNED[step]:
                items.append(name)
    src = sources(episode)
    out, k = {}, 0
    for c in episode['commands']:
        if src[c['index']] != 'reference':
            continue
        if k < len(items) and items[k] == '调高度（insert check）' and c['type'] != 'hand_pose':
            k += 1
        if k < len(items):
            name = items[k]
            if name == '搬运行走' and c['type'] == 'hand_pose':
                name = '搬运中放低到层板下（carry height）'
            out[c['index']] = name
        k += 1
    return out


def label(episode, c, t_lift=None):
    """Who sent the command and which kind (README, drop timing; reference items from the ladder's queue log)."""
    if c is None:
        return '—'
    src = sources(episode)[c['index']]
    if src == 'model':
        who = commander(episode)
        if c['type'] == 'hand':
            return f'{who}：合手' if is_hand(c, 'close') else f'{who}：张手'
        if c['type'] == 'hand_pose':
            target = [w['position'] for w in (c.get('target') or {}).get('wrists', {}).values()]
            now = [w['position'] for w in ((c.get('measured') or {}).get('wrists') or {}).values()]
            if target and now:
                dz = float(np.mean([p[2] for p in target])-np.mean([p[2] for p in now]))
                return f'{who}：伸手（抬起）' if dz > .01 else (f'{who}：伸手（放低）' if dz < -.01 else f'{who}：伸手（平移）')
            return f'{who}：伸手'
        name = {'walk': '走路', 'turn': '转身', 'pelvis_height': '骨盆高度', 'torso_pitch': '躯干前倾'}.get(c['type'], c['type'])
        held = c['type'] in ('walk', 'turn') and t_lift is not None and c['time'] >= t_lift-1e-9
        return f"{who}：{name}" + ('（拿着以后）' if held else '')
    name = reference_names(episode).get(c['index'])
    return f'参考：{name}' if name else f"参考：{c['type']}"


def active(episode, t):
    """(command, in a gap?) executing at t; between two commands the earlier one."""
    if t is None:
        return None, False
    cmds = [c for c in episode['commands'] if c['time'] <= t+1e-9]
    if not cmds:
        return None, False
    c = cmds[-1]
    return c, t > end_time(c)+1e-9


def window(steps, t0, t1):
    return [s for s in steps if t0-1e-9 <= s['time'] <= t1+1e-9]


def summary_at(steps, t0, t1):
    w = window(steps, t0, t1) or [step_at(steps, t1)]
    return {'gap_m': float(np.median([gap(s) for s in w])), 'left_n': float(np.median([forces(s)[0] for s in w])),
            'right_n': float(np.median([forces(s)[1] for s in w]))}


def grip_moment(episode, t_lift, rise_m=TABLE_M):
    """README (as amended 2026-12-11): the last frame before t_lift at which the box is at most rise_m above its
    height when the closing that preceded t_lift began."""
    if t_lift is None:
        return None
    cmds = [c for c in episode['commands'] if is_hand(c, 'close') and not refused(c) and c['time'] <= t_lift+1e-9]
    if not cmds:
        return None
    steps = episode['steps']
    z0 = box(step_at(steps, cmds[-1]['time']))['position'][2]
    before = [s for s in steps if s['time'] < t_lift-1e-9 and box(s)['position'][2]-z0 <= rise_m]
    return before[-1]['time'] if before else cmds[-1]['time']


def sustained_loss(steps, off, hold_s):
    """Added after the first computation (README): the first frame from which both hands stay closed with both
    forces under ``off`` for ``hold_s`` seconds."""
    start = None
    for s in steps:
        if closed(s) and max(forces(s)) < off:
            start = s['time'] if start is None else start
            if s['time']-start >= hold_s-1e-9:
                return start
        else:
            start = None
    return None


def drop_timing(episode, t, verdict):
    """The drop moments of one episode (README), with the command executing at each and the grip figures."""
    steps = episode['steps']
    rest, lifted_m, off = rest_z(episode), value(t, 'lifted_height_m'), value(t, 'place_hands_off_n')
    t_lift = next((s['time'] for s in steps if holding(s, rest, lifted_m)), None)
    v = (verdict.get('failed_check') or {}).get('value') or {}
    judged = v.get('dropped_at') if isinstance(v, dict) else None
    fell = v.get('fell_at') if isinstance(v, dict) else None
    later = [s for s in steps if t_lift is not None and s['time'] > t_lift]
    lost = next((s['time'] for s in later if closed(s) and max(forces(s)) < off), None)
    lost_05 = sustained_loss(later, off, .5)
    table = next((s['time'] for s in later if box(s)['position'][2]-rest < TABLE_M), None)
    out = {'t_lift': t_lift, 'judge_dropped_at': judged, 'judge_fell_at': fell, 'force_lost_at': lost,
           'force_lost_05_at': lost_05, 'table_at': table}
    end_ = judged if judged is not None else (table if table is not None else steps[-1]['time'])
    src = sources(episode)
    out['reference_refused_before_drop'] = 0 if t_lift is None else sum(
        1 for c in episode['commands'] if src[c['index']] == 'reference' and refused(c) and t_lift <= c['time'] <= end_)
    for key in ('judge_dropped_at', 'force_lost_at', 'force_lost_05_at', 'table_at'):
        c, between = active(episode, out[key])
        out[key.replace('_at', '_command')] = None if c is None else (
            label(episode, c, t_lift)+(f"（#{c['index']}）")+('，指令间隙' if between else ''))
    grip = grip_moment(episode, t_lift)
    out['grip_at'] = grip
    out['grip'] = None if grip is None else summary_at(steps, grip-GRIP_WINDOW_S, grip)
    out['at_lift'] = None if t_lift is None else summary_at(steps, t_lift, t_lift)
    out['hold_2s'] = None if t_lift is None else summary_at(steps, t_lift, t_lift+2.)
    out['before_lost'] = None if lost is None else summary_at(steps, lost-.5, lost-.5)
    out['at_lost'] = None if lost is None else summary_at(steps, lost, lost)
    end = judged or lost or table
    out['series'] = [] if t_lift is None else [
        {'t': s['time'], 'dz_m': box(s)['position'][2]-rest, 'gap_m': gap(s), 'left_n': forces(s)[0],
         'right_n': forces(s)[1], 'closed': closed(s)}
        for s in window(steps, t_lift-1., (end if end is not None else t_lift+2.)+.5)
        if abs(round(s['time']/SERIES_STEP_S)*SERIES_STEP_S-s['time']) < .011]
    return out


HOLD_END_S = .5     # README, program B extras: "holding" must stay false this long


def hold_end(episode, t, t_lift):
    """README (program B extras): the first moment after the lift from which "holding" stays false for 0.5 s; how
    it ended (hands open first, or hands closed with the box under 5 cm) and the box 1 s later."""
    if t_lift is None:
        return None
    steps = episode['steps']
    rest, lifted_m = rest_z(episode), value(t, 'lifted_height_m')
    start = None
    for s in steps:
        if s['time'] < t_lift-1e-9:
            continue
        if holding(s, rest, lifted_m):
            start = None
            continue
        start = s if start is None else start
        if s['time']-start['time'] >= HOLD_END_S-1e-9:
            break
    else:
        return {'held_to_end': True}
    c, between = active(episode, start['time'])
    after = step_at(steps, start['time']+1.)
    return {'held_to_end': False, 'at': start['time'], 'after_lift_s': start['time']-t_lift,
            'how': 'box_low' if closed(start) else 'hands_open',
            'command': None if c is None else label(episode, c, t_lift)+f"（#{c['index']}）"+('，指令间隙' if between else ''),
            'dz_after_1s_m': box(after)['position'][2]-rest}


def walk_split(episode, t, t_lift):
    """README (program B extras): every walk / turn by the box state at its start; refused ones apart."""
    steps = episode['steps']
    rest, lifted_m = rest_z(episode), value(t, 'lifted_height_m')
    out = {'commands': len(episode['commands']), 'walk': 0, 'turn': 0, 'refused': 0,
           'before': 0, 'holding': 0, 'after': 0, 'holding_walk': 0, 'holding_turn': 0,
           'refused_before': 0, 'refused_holding': 0, 'refused_after': 0}

    def state_at(c):
        if t_lift is None or c['time'] < t_lift-1e-9:
            return 'before'
        return 'holding' if holding(step_at(steps, c['time']), rest, lifted_m) else 'after'
    for c in episode['commands']:
        if c['type'] not in ('walk', 'turn'):
            continue
        out[c['type']] += 1
        if refused(c):
            out['refused'] += 1
            out['refused_'+state_at(c)] += 1
            continue
        state = state_at(c)
        out[state] += 1
        if state == 'holding':
            out['holding_'+c['type']] += 1
    return out


TUCK_M = .05        # README, program C extras: target wrist midpoint at least this much closer to the pelvis


def _horizontal(a, b):
    return float(np.hypot(a[0]-b[0], a[1]-b[1]))


def tucked(episode, t_lift):
    """README (program C extras): an executed hand_pose (anyone's) after the lift and before the first executed walk
    or turn after the lift whose target wrist midpoint is >= 5 cm closer (horizontally) to the pelvis than the
    measured wrist midpoint at its start. None if never lifted."""
    if t_lift is None:
        return None
    cmds = [c for c in episode['commands'] if c['time'] >= t_lift-1e-9 and not refused(c)]
    stop = next((c['time'] for c in cmds if c['type'] in ('walk', 'turn')), None)
    for c in cmds:
        if stop is not None and c['time'] >= stop-1e-9:
            break
        if c['type'] != 'hand_pose':
            continue
        target = [w['position'] for w in ((c.get('target') or {}).get('wrists') or {}).values()]
        m = c.get('measured') or {}
        now = [w['position'] for w in (m.get('wrists') or {}).values()]
        root = m.get('root')
        if not (target and now and root):
            continue
        if _horizontal(np.mean(now, axis=0), root)-_horizontal(np.mean(target, axis=0), root) >= TUCK_M-1e-9:
            return True
    return False


def stance_required(run):
    """README (program C extras, item 3): commands whose end record mentions STANCE_REQUIRED."""
    path = Path(run)/'loop'/'commands.jsonl'
    n = 0
    for line in path.read_text().splitlines():
        if line.strip():
            c = json.loads(line)
            n += c.get('kind') != 'start' and 'STANCE_REQUIRED' in json.dumps(c)
    return n


LOSS = {1: '从没抬起', 2: '拿住了但走被拒', 3: '抬起时滑出', 4: '拿着走或转时掉', 5: '走过以后、放低 / 放下时离手',
        6: '到结束还拿着（其他）'}


def loss_class(episode, t, t_lift, hold, walks, held_2s):
    """README (program D extras, item 1): where the box was lost, first rule that holds. ``hold`` = hold_end()."""
    if t_lift is None:
        return 1
    if held_2s and walks['refused_holding']:
        return 2
    if hold['held_to_end']:
        return 6
    first = next((c['time'] for c in episode['commands'] if c['type'] in ('walk', 'turn') and not refused(c)
                  and c['time'] >= t_lift-1e-9), None)
    if first is None or hold['at'] < first-1e-9:
        return 3
    c, _ = active(episode, hold['at'])
    return 4 if c is not None and c['type'] in ('walk', 'turn') else 5


def yaw_of(q):
    w, x, y, z = q
    return float(np.degrees(np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))))


def fold45(deg):
    d = deg % 90.
    return float(min(d, 90.-d))


def hand_position(episode, t_lift):
    """README (program D extras, item 2): at the grip moment (0.2 s median), the wrist gap, the wrist midpoint
    relative to the box centre in the pelvis-heading frame, the angle between the wrist line and the nearest box face
    normal, and the target gap of the last executed hand_pose that started by then."""
    g = grip_moment(episode, t_lift)
    if g is None:
        return None
    steps = episode['steps']
    rows = []
    for s in window(steps, g-GRIP_WINDOW_S, g) or [step_at(steps, g)]:
        w = np.asarray(s['wrist_pos'], float)
        b = box(s)
        h = np.radians(yaw_of(s['root_quat']))
        f, l = np.array([np.cos(h), np.sin(h)]), np.array([-np.sin(h), np.cos(h)])
        d = (w[0]+w[1])/2-np.asarray(b['position'], float)
        line = w[0]-w[1]
        rows.append([gap(s), float(d[:2] @ f), float(d[:2] @ l), float(d[2]),
                     fold45(np.degrees(np.arctan2(line[1], line[0]))-b.get('yaw_deg', 0.))])
    med = np.median(np.asarray(rows), axis=0)
    pose = [c for c in episode['commands'] if c['type'] == 'hand_pose' and not refused(c) and c['time'] <= g+1e-9]
    tw = ((pose[-1].get('target') or {}).get('wrists') or {}) if pose else {}
    target = float(np.linalg.norm(np.subtract(tw['left']['position'], tw['right']['position']))) \
        if 'left' in tw and 'right' in tw else None
    return {'grip_at': g, 'gap_m': float(med[0]), 'forward_m': float(med[1]), 'left_m': float(med[2]),
            'up_m': float(med[3]), 'face_deg': float(med[4]), 'target_gap_m': target}


def layout(episode):
    """README (program D extras, item 3): the start box against the (axis-aligned) table."""
    objs = {o['name']: o for o in (episode.get('scene') or {}).get('objects') or []}
    b, tab = objs.get('box'), objs.get('table')
    if not b or not tab:
        return None
    x, y, z = b['position']
    yaw = np.radians(b.get('yaw_deg', 0.))
    hx, hy = np.asarray(b.get('size', [.21, .21, .21]), float)[:2]/2
    half = {'x': hx*abs(np.cos(yaw))+hy*abs(np.sin(yaw)), 'y': hx*abs(np.sin(yaw))+hy*abs(np.cos(yaw))}
    edges = {'x-': x-tab['min'][0], 'x+': tab['max'][0]-x, 'y-': y-tab['min'][1], 'y+': tab['max'][1]-y}
    edge = min(edges, key=edges.get)
    return {'box': [x, y, z], 'yaw_fold_deg': fold45(b.get('yaw_deg', 0.)), 'edge': edge, 'edge_m': float(edges[edge]),
            'margin_m': float(edges[edge]-half[edge[0]]), 'z_m': float(z)}


def command_counts(episode, t_lift=None):
    """README (program D extras, item 3): closings, reaches, executed / refused, the last five commands."""
    cmds = episode['commands']
    return {'close': sum(1 for c in cmds if is_hand(c, 'close')), 'hand_pose': sum(1 for c in cmds if c['type'] == 'hand_pose'),
            'executed': sum(1 for c in cmds if not refused(c)), 'refused': sum(1 for c in cmds if refused(c)),
            'last': [label(episode, c, t_lift)+f"（#{c['index']}{'，被拒' if refused(c) else ''}）" for c in cmds[-5:]]}


# ---- one run, one cell --------------------------------------------------------------------------
def episode_row(run, t, tools):
    """Everything for one run folder: the funnel, observation time, ending, the frozen readings and drop timing."""
    from exp5_analysis import cut_at, done_time
    from kimodo_vla.agent.episode_log import load_episode
    from kimodo_vla.agent.judge import judge
    if 'fk' not in tools:
        from exp5_analysis import AGENTIC, REPO
        from kimodo_vla.core.types import G1_JOINT_NAMES
        from kimodo_vla.oracle.geometry import XmlFK
        tools['grasp'] = json.loads((AGENTIC/'configs'/'grasp-loop.json').read_text())
        tools['fk'] = XmlFK(REPO/'kimodo_vla/skeleton/assets/g1skel34/xml/g1.xml', G1_JOINT_NAMES)
    episode = load_episode(run)
    ladder = Path(run)/'loop'/'ladder.jsonl'
    episode['ladder'] = [json.loads(x) for x in ladder.read_text().splitlines() if x.strip()] if ladder.exists() else []
    done = done_time(run, episode)
    summary = episode.get('summary') or {}
    full = judge(episode, t, fk=tools['fk'], grasp_config=tools['grasp'])
    cut = judge(cut_at(episode, done), t, fk=tools['fk'], grasp_config=tools['grasp']) if done is not None else full
    f = funnel(episode, t, done, summary.get('end_reason'))
    moved = first_reach_moved(episode)
    row = {'run': Path(run).name, 'done_time': done, 'end_reason': summary.get('end_reason'),
           'ending': ending(episode.get('summary')), 'first_reach': moved, **f,
           'observation': observation_time(episode, t, done),
           'frozen': {'cut': {'success': bool(cut['success']), 'link': 'success' if cut['success'] else str(cut['link']),
                              'phase': cut.get('phase')},
                      'tail': {'success': bool(full['success']), 'link': 'success' if full['success'] else str(full['link']),
                               'phase': full.get('phase')}}}
    if str(cut['link']) == '5' and not cut['success']:
        row['drop'] = drop_timing(cut_at(episode, done) if done is not None else episode, t, cut)
    row['grip_figures'] = drop_timing(episode, t, {}) if not row.get('drop') else None
    row['hold_end'] = hold_end(cut_at(episode, done) if done is not None else episode, t, f['t_lift'])
    row['walks'] = walk_split(episode, t, f['t_lift'])
    row['tuck'] = tucked(episode, f['t_lift'])
    row['stance_required'] = stance_required(run)
    row['loss'] = loss_class(episode, t, f['t_lift'], row['hold_end'], row['walks'], f['stages']['held_2s'])
    row['hand_position'] = hand_position(episode, f['t_lift'])
    row['layout'] = layout(episode)
    row['counts'] = command_counts(episode, f['t_lift'])
    row['arena_any'] = any(s.get('arena_success') for s in episode['steps'])
    row['arena_first'] = next((s['time'] for s in episode['steps'] if s.get('arena_success')), None)
    for key, v in (('cut', cut), ('tail', full)):
        fc = v.get('failed_check') or {}
        row['frozen'][key].update(reason=v.get('reason'), check=fc.get('check'),
                                  check_value=json.dumps(fc.get('value'), default=str, ensure_ascii=False)[:300]
                                  if fc else None, openings=v.get('openings'), judge_arena=v.get('arena_success'))
    return row


def cell(folder, t=None, tools=None):
    t, tools = t or thresholds(), {} if tools is None else tools
    out = {}
    for run in sorted(p for p in Path(folder).iterdir() if (p/'loop').is_dir()):
        m = EPISODE.search(run.name)
        if m:
            out[f'g{m[1]}r{m[2]}'] = episode_row(run, t, tools)
    return out


# ---- tables -------------------------------------------------------------------------------------
def count(rows, key):
    vals = [r['cumulative'][key] for r in rows]
    n_none = sum(v is None for v in vals)
    return f"{sum(v is True for v in vals)}" + (f"（观察时间不够 {n_none}）" if n_none else '')


def funnel_table(cells):
    names = list(cells)
    n = {k: len(v) for k, v in cells.items()}
    out = ['| 关 | '+' | '.join(f'{k}（{n[k]} 个）' for k in names)+' |', '|---'*(len(names)+1)+'|']
    moved = lambda v: sum(1 for r in v.values() if r['first_reach'] and r['first_reach'][0] > MOVED_M)
    out.append('| 0 第一次伸手后箱子被碰动 > 1 cm（诊断，不是一关） | '+' | '.join(str(moved(cells[k])) for k in names)+' |')
    for key, name in STAGES:
        out.append(f'| {name} | '+' | '.join(count(list(cells[k].values()), key) for k in names)+' |')
    for reading, title in (('cut', '冻结判定：截在宣布完成处'), ('tail', '冻结判定：带 6 s 空跑')):
        out.append(f'| {title} | '+' | '.join(str(sum(r['frozen'][reading]['success'] for r in cells[k].values()))
                                             for k in names)+' |')
    return out+['']


def ending_table(cells):
    out = ['| 格 | 结束方式 | 回合数 | 没张过手 | 最后一次张手后：截断的日志不到 5 s | 整份日志也不到 5 s |', '|---|---|---|---|---|---|']
    for k, v in cells.items():
        for e, rows in sorted(Counter(r['ending'] for r in v.values()).items()):
            rs = [r for r in v.values() if r['ending'] == e]
            no = sum(r['observation'] is None for r in rs)
            cut = sum(1 for r in rs if r['observation'] and not r['observation']['cut_enough'])
            full = sum(1 for r in rs if r['observation'] and not r['observation']['full_enough'])
            out.append(f'| {k} | {e} | {len(rs)} | {no} | {cut} | {full} |')
    return out+['']


def first_failure(r):
    return next((name for key, name in STAGES if r['cumulative'][key] is not True), '全过')


def episode_table(cells):
    names = list(cells)
    keys = sorted(set().union(*cells.values()))
    out = ['| 回合 | '+' | '.join(f'{k}：停在哪一关（冻结判定截断 / 带空跑）' for k in names)+' |', '|---'*(len(names)+1)+'|']
    for key in keys:
        row = []
        for k in names:
            r = cells[k].get(key)
            if r is None:
                row.append('—')
                continue
            f = r['frozen']
            row.append(f"{first_failure(r)}（{f['cut']['link']} / {f['tail']['link']}）")
        out.append(f'| {key} | '+' | '.join(row)+' |')
    return out+['']


def fmt(x, d=2):
    return '—' if x is None else f'{x:.{d}f}'


def fig(s):
    return '—' if s is None else f"{s['gap_m']:.3f} / {s['left_n']:.1f} / {s['right_n']:.1f}"


def drop_table(cells, name, compare=None):
    rows = {k: r for k, r in cells[name].items() if r.get('drop')}
    out = ['| 回合 | 抬起时刻 s | 冻结判定的离手时刻（指令） | 手上的力消失，第一帧（指令） | 手上的力消失并持续 0.5 s（指令；算完第一遍后加） '
           '| 箱子回到桌面高度（指令） | 抬起到离手之间参考被拒收的指令 |', '|---|---|---|---|---|---|---|']
    for k, r in rows.items():
        d = r['drop']
        rel = lambda x: '—' if x is None or d['t_lift'] is None else f"+{x-d['t_lift']:.2f} s"
        cell_ = lambda key: f"{rel(d[key+'_at'])}（{d[key+'_command'] or '—'}）"
        out.append(f"| {k} | {fmt(d['t_lift'])} | {cell_('judge_dropped')}"
                   f"{'，摔倒 '+fmt(d['judge_fell_at']) if d['judge_fell_at'] else ''} | {cell_('force_lost')} "
                   f"| {cell_('force_lost_05')} | {cell_('table')} | {d['reference_refused_before_drop']} |")
    out += ['', '两手间距 m / 左手力 N / 右手力 N（每只手的力是各部件受力的向量和，见限定语）：', '',
            '| 回合 | 夹紧时刻 | 抬起时刻 | 力消失前 0.5 s | 力消失那一帧 | '
            + (f'{compare} 同一布局：夹紧时刻 | {compare}：抬起时刻 | {compare}：抬起后 2 s 中位数 |' if compare else ''),
            '|---|---|---|---|---|' + ('---|---|---|' if compare else '')]
    for k, r in rows.items():
        d = r['drop']
        line = f"| {k} | {fig(d['grip'])} | {fig(d['at_lift'])} | {fig(d['before_lost'])} | {fig(d['at_lost'])} |"
        if compare:
            c = (cells[compare].get(k) or {})
            g = c.get('drop') or c.get('grip_figures') or {}
            line += f" {fig(g.get('grip'))} | {fig(g.get('at_lift'))} | {fig(g.get('hold_2s'))} |"
        out.append(line)
    return out+['']


HOW = {'hands_open': '手先张开', 'box_low': '手合着、箱子低于 5 cm'}


def hold_end_table(cells, name):
    """README (program B extras): one row per lifted episode."""
    out = ['| 回合 | 抬起时刻 s | 冻结判定（截断） | “拿着”结束：离抬起 | 那一刻的指令 | 怎么不成立 | 1 s 后箱子比开局高 m |',
           '|---|---|---|---|---|---|---|']
    for k, r in cells[name].items():
        h = r.get('hold_end')
        if h is None:
            continue
        link = r['frozen']['cut']['link']
        if h['held_to_end']:
            out.append(f"| {k} | {fmt(r['t_lift'])} | {link} | 到结束还拿着 | — | — | — |")
        else:
            out.append(f"| {k} | {fmt(r['t_lift'])} | {link} | +{h['after_lift_s']:.2f} s | {h['command']} "
                       f"| {HOW[h['how']]} | {h['dz_after_1s_m']:+.3f} |")
    return out+['']


def walk_table(cells):
    """README (program B extras): walk / turn commands by the box state, per cell."""
    out = ['| 格 | 全部指令 | 走 | 转 | 被拒的走、转 | 拿起之前 | 拿着 | 拿起过但不在手里 | 拿着的走、转：每回合条数（有的回合） |',
           '|---|---|---|---|---|---|---|---|---|']
    for name, rows in cells.items():
        w = [r['walks'] for r in rows.values()]
        tot = {k: sum(x[k] for x in w) for k in w[0]}
        per = sorted((x['holding'] for x in w if x['holding']), reverse=True)
        n = tot['commands']
        pct = lambda v: f"{v}（{100*v/n:.0f}%）" if n else str(v)
        out.append(f"| {name} | {n} | {tot['walk']} | {tot['turn']} | {tot['refused']} | {pct(tot['before'])} "
                   f"| {pct(tot['holding'])} | {pct(tot['after'])} | {'、'.join(map(str, per)) or '—'} |")
    return out+['']


def old_problems(rows):
    """README (program C extras, item 1) for one group of episodes."""
    lifted = [r for r in rows if r['t_lift'] is not None]
    grips = [(r.get('drop') or r.get('grip_figures') or {}) for r in lifted]
    med = lambda xs: float(np.median(xs)) if xs else None
    g = [x['grip'] for x in grips if x.get('grip')]
    al = [x['at_lift'] for x in grips if x.get('at_lift')]
    early = [r for r in lifted if r['hold_end'] and not r['hold_end']['held_to_end'] and r['hold_end']['after_lift_s'] < HOLD_S]
    refused_hold = [r for r in rows if r['walks']['refused_holding']]
    stuck = [r for r in rows if r['stages']['held_2s'] and r['walks']['refused_holding']]
    return {'n': len(rows), 'lifted': len(lifted), 'gap': med([x['gap_m'] for x in g]),
            'grip_l': med([x['left_n'] for x in g]), 'grip_r': med([x['right_n'] for x in g]),
            'lift_l': med([x['left_n'] for x in al]), 'lift_r': med([x['right_n'] for x in al]),
            'tuck': sum(1 for r in lifted if r['tuck']), 'early': len(early),
            'refused_holding': sum(r['walks']['refused_holding'] for r in rows), 'refused_holding_eps': len(refused_hold),
            'stuck': len(stuck), 'stuck_never': sum(1 for r in stuck if not r['walks']['holding'])}


def old_problems_table(cells, name, others):
    groups = {f'{name} 成功': [r for r in cells[name].values() if r['frozen']['cut']['success']],
              f'{name} 失败': [r for r in cells[name].values() if not r['frozen']['cut']['success']]}
    groups.update({o: list(cells[o].values()) for o in others})
    out = ['| 组 | 回合 | 抬起过 | 夹紧时：间距 m / 左 N / 右 N | 抬起那一刻：左 N / 右 N | 抬起后往身体收 | 老问题一：抬起后 2 s 内滑出 '
           '| 拿着时被拒的走、转（条 / 回合） | 老问题二：拿住 2 s 但走被拒（其中一直没走成） |', '|---|---|---|---|---|---|---|---|---|']
    for k, rows in groups.items():
        o = old_problems(rows)
        out.append(f"| {k} | {o['n']} | {o['lifted']} | {fmt(o['gap'], 3)} / {fmt(o['grip_l'], 1)} / {fmt(o['grip_r'], 1)} "
                   f"| {fmt(o['lift_l'], 1)} / {fmt(o['lift_r'], 1)} | {o['tuck']} | {o['early']} "
                   f"| {o['refused_holding']} / {o['refused_holding_eps']} | {o['stuck']}（{o['stuck_never']}） |")
    return out+['']


def arena_gap_table(cells, name):
    out = ['| 回合 | 截断：环 / 阶段 / 没过的检查 | 带空跑：环 / 阶段 / 没过的检查 | 6 层板上 / 7 两手离开 / 8 放稳 / 9 说完成 '
           '| Arena 第一次判成 − 最后一次张手 | 宣布完成 − 最后一次张手 | 张手各次（时刻 s，放稳没有） |', '|---|---|---|---|---|---|---|']
    yn = {True: '过', False: '没过', None: '观察不够'}
    for k, r in cells[name].items():
        if not r['arena_any'] or r['frozen']['cut']['success']:
            continue
        c, tl = r['frozen']['cut'], r['frozen']['tail']
        st = r['stages']
        last = r['openings'][-1]['time'] if r['openings'] else None
        rel = lambda x: '—' if x is None or last is None else f'{x-last:+.2f} s'
        out.append(f"| {k} | {c['link']} / {c['phase']} / {c['check'] or c['reason']} | {tl['link']} / {tl['phase']} / "
                   f"{tl['check'] or tl['reason']} | {' / '.join(yn[st[x]] for x in ('on_board', 'hands_off', 'settled', 'said_done'))} "
                   f"| {rel(r.get('arena_first'))} | {rel(r['done_time'])} "
                   f"| {'、'.join(f'{o['time']:.2f}（{yn[o['kept']]}）' for o in r['openings']) or '—'} |")
    return out+['']


def stance_table(cells):
    out = ['| 格 | 含 STANCE_REQUIRED 的指令 | 涉及回合 |', '|---|---|---|']
    for name, rows in cells.items():
        n = [r['stance_required'] for r in rows.values()]
        out.append(f'| {name} | {sum(n)} | {sum(1 for x in n if x)} |')
    return out+['']


def loss_table(cells, names):
    """README (program D extras, item 1): failed episodes by where the box was lost."""
    out = ['| 格 | 失败回合 | '+' | '.join(LOSS.values())+' | 冻结检查“张手之前一直拿着箱子”没过 |', '|---'*(len(LOSS)+3)+'|']
    for name in names:
        fails = {k: r for k, r in cells[name].items() if not r['frozen']['cut']['success']}
        by = {i: sorted(k for k, r in fails.items() if r['loss'] == i) for i in LOSS}
        kept = sum(1 for r in fails.values() if r['frozen']['cut']['check'] == 'kept the box until the hands opened')
        out.append(f"| {name} | {len(fails)} | "+' | '.join(f"{len(v)}" + (f"（{'、'.join(v)}）" if v else '')
                                                         for v in by.values())+f' | {kept} |')
    return out+['']


def hand_table(cells, name, ref):
    """README (program D extras, item 2): per layout, the cell against the reference at the grip moment."""
    out = [f'| 回合 | {name}：间距 / 目标间距 m | {name}：中点 往前 / 往左 / 往上 m | {name}：两手连线偏侧面 ° '
           f'| {ref}：间距 / 目标间距 m | {ref}：中点 往前 / 往左 / 往上 m | {ref}：偏侧面 ° | 间距差（{name} − {ref}） '
           '| 开局箱子位置相差 m |', '|---|---|---|---|---|---|---|---|---|']
    keys = sorted(set(cells[name]) | set(cells[ref]))
    col = {k: [] for k in ('a', 'b')}
    show = lambda h: ('—', '—', '—') if h is None else (
        f"{h['gap_m']:.3f} / {fmt(h['target_gap_m'], 3)}", f"{h['forward_m']:+.3f} / {h['left_m']:+.3f} / {h['up_m']:+.3f}",
        f"{h['face_deg']:.1f}")
    for k in keys:
        a, b = (cells[name].get(k) or {}), (cells[ref].get(k) or {})
        ha, hb = a.get('hand_position'), b.get('hand_position')
        la, lb = a.get('layout'), b.get('layout')
        moved = '—' if not (la and lb) else f"{float(np.linalg.norm(np.subtract(la['box'], lb['box']))):.4f}"
        diff = '—' if not (ha and hb) else f"{ha['gap_m']-hb['gap_m']:+.3f}"
        if ha:
            col['a'].append(ha)
        if hb:
            col['b'].append(hb)
        out.append(f"| {k} | "+' | '.join(show(ha))+' | '+' | '.join(show(hb))+f' | {diff} | {moved} |')
    med = lambda hs, key: float(np.median([h[key] for h in hs if h[key] is not None])) if hs else None
    m = {x: {key: med(col[x], key) for key in ('gap_m', 'target_gap_m', 'forward_m', 'left_m', 'up_m', 'face_deg')}
         for x in col}
    out.append(f"| 中位数 | {fmt(m['a']['gap_m'], 3)} / {fmt(m['a']['target_gap_m'], 3)} | {m['a']['forward_m']:+.3f} / "
               f"{m['a']['left_m']:+.3f} / {m['a']['up_m']:+.3f} | {m['a']['face_deg']:.1f} | {fmt(m['b']['gap_m'], 3)} / "
               f"{fmt(m['b']['target_gap_m'], 3)} | {m['b']['forward_m']:+.3f} / {m['b']['left_m']:+.3f} / "
               f"{m['b']['up_m']:+.3f} | {m['b']['face_deg']:.1f} | {m['a']['gap_m']-m['b']['gap_m']:+.3f} | |")
    return out+['']


def d_fail_table(cells, name):
    """README (program D extras, item 3)."""
    out = ['| 回合 | 停在哪一关 | 截断：环 / 阶段 / 没过的检查 | 结束方式 | 合手 / 伸手 | 执行成 / 被拒 | 最后五条指令 |',
           '|---|---|---|---|---|---|---|']
    for k, r in cells[name].items():
        if r['frozen']['cut']['success']:
            continue
        c, n = r['frozen']['cut'], r['counts']
        out.append(f"| {k} | {first_failure(r)} | {c['link']} / {c['phase']} / {c['check'] or c['reason']} | {r['ending']} "
                   f"| {n['close']} / {n['hand_pose']} | {n['executed']} / {n['refused']} | {'；'.join(n['last'])} |")
    return out+['']


def layout_table(cells, name, focus):
    """README (program D extras, item 3): the start layout, every episode, with the rank of each focus episode."""
    rows = {k: r['layout'] for k, r in cells[name].items() if r.get('layout')}
    out = ['| 回合 | 箱子朝向偏桌边 ° | 最近桌沿 | 中心离桌沿 m | 侧面余量 m | 中心高 m | 余量从小到大排第几（共 %d） |' % len(rows),
           '|---|---|---|---|---|---|---|']
    order = sorted(rows, key=lambda k: rows[k]['margin_m'])
    yaw_order = sorted(rows, key=lambda k: -rows[k]['yaw_fold_deg'])
    for k, v in rows.items():
        mark = '**' if k in focus else ''
        out.append(f"| {mark}{k}{mark} | {v['yaw_fold_deg']:.1f}（偏得大排第 {yaw_order.index(k)+1}） | {v['edge']} "
                   f"| {v['edge_m']:.3f} | {v['margin_m']:.3f} | {v['z_m']:.3f} | {order.index(k)+1} |")
    return out+['']


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--cell', nargs=2, action='append', metavar=('NAME', 'FOLDER'), required=True)
    p.add_argument('--drops', action='append', default=[])
    p.add_argument('--compare')
    p.add_argument('--extras', action='append', default=[], help='README program B extras for this cell')
    p.add_argument('--c-extras', nargs='+', metavar='NAME', help='README program C extras: the cell, then the cells to compare')
    p.add_argument('--d-extras', nargs=3, metavar=('NAME', 'OTHER', 'REFERENCE'),
                   help='README program D extras: the cell, the cell to set beside it, the reference cell')
    p.add_argument('--out', type=Path)
    a = p.parse_args()
    t, tools = thresholds(), {}
    cells = {name: cell(folder, t, tools) for name, folder in a.cell}
    text = ['### 漏斗（累积通过数）', ''] + funnel_table(cells)
    text += ['### 结束方式和观察时间', ''] + ending_table(cells)
    for name in a.drops:
        text += [f'### 掉落时机：{name}', ''] + drop_table(cells, name, a.compare)
    for name in a.extras:
        text += [f'### “拿着”结束的时刻：{name}', ''] + hold_end_table(cells, name)
    if a.extras:
        text += ['### 走、转指令按箱子在哪分', ''] + walk_table(cells)
    if a.c_extras:
        name, *others = a.c_extras
        text += [f'### 成功 / 失败对照两类老问题：{name}', ''] + old_problems_table(cells, name, others)
        text += [f'### Arena 判成、冻结判定没判成：{name}', ''] + arena_gap_table(cells, name)
        text += ['### STANCE_REQUIRED', ''] + stance_table(cells)
    if a.d_extras:
        name, other, ref = a.d_extras
        text += ['### 失败回合按箱子在哪一步没的', ''] + loss_table(cells, [name, other, ref])
        text += [f'### 两类老问题：{name}（并排 {other}、{ref}）', ''] + old_problems_table(cells, name, [other, ref])
        text += [f'### 夹紧时的手位：{name} 对 {ref}', ''] + hand_table(cells, name, ref)
        fails = [k for k, r in cells[name].items() if not r['frozen']['cut']['success']]
        text += [f'### {name} 没成功的回合', ''] + d_fail_table(cells, name)
        text += [f'### 开局布局：{name}', ''] + layout_table(cells, name, fails)
    text += ['### 每回合停在哪一关', ''] + episode_table(cells)
    print('\n'.join(text))
    if a.out:
        a.out.write_text(json.dumps(cells, indent=1, default=str, ensure_ascii=False))


if __name__ == '__main__':
    main()
