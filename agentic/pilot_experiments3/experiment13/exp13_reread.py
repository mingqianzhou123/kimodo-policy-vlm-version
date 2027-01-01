"""Pilot batch 3, experiment 13: every model episode re-read under one set of definitions (README, committed before
reading, 0b43787). Reads run folders only; the frozen judge (kimodo_vla/agent/judge.py) and experiment 5's readings
are called, never changed. No simulator, no model, CPU only. Runs on the dev box where the episodes are.

    python agentic/pilot_experiments3/experiment13/exp13_reread.py box \\
        --cell vscx '<runs>/exp5eval-pp_box-vision_codex-vscx-g*r*' [--cell NAME GLOB ...] \\
        --out <json on the box> [--md <md on the box>] [--reconcile vscx]

The event extraction itself is the shared ``kimodo_vla.agent.episode_events``.
"""
import argparse
from collections import Counter
import glob
import json
import math
from pathlib import Path
import re
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
AGENTIC = HERE.parents[1]
for _p in (AGENTIC.parent, AGENTIC/'scripts', AGENTIC/'pilot_experiments2'/'experiment4',
           AGENTIC/'pilot_experiments2'/'experiment5'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from kimodo_vla.agent import episode_events as ev  # noqa: E402

EPISODE = re.compile(r'-g(\d)r(\d\d)$')
BUDGET = ('command_budget', 'commander_call_budget', 'refused_replies', 'time_budget')


def plain(x):
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, (np.generic,)):
        return x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


# ---- box carry (Arena P&PBox) ------------------------------------------------------------------
def box_tools():
    from exp5_analysis import judge_run  # noqa: F401  (imports the judge's inputs lazily)
    from kimodo_vla.agent.judge import value
    from kimodo_vla.core.types import G1_JOINT_NAMES
    from kimodo_vla.oracle.geometry import XmlFK
    from paths import REPO
    thresholds = json.loads((AGENTIC/'pilot_experiments2'/'experiment3'/'exp3_thresholds.json').read_text())
    return {'thresholds': thresholds, 'grasp': json.loads((AGENTIC/'configs'/'grasp-loop.json').read_text()),
            'fk': XmlFK(REPO/'kimodo_vla/skeleton/assets/g1skel34/xml/g1.xml', G1_JOINT_NAMES),
            'lifted_m': value(thresholds, 'lifted_height_m')}


def _med(fr, col, i):
    lo, hi = ev._window_bounds(fr.t, ev.F_WIN_S/2)
    v = np.asarray(col[lo[i]:hi[i]], float)
    v = v[np.isfinite(v)]
    return None if not len(v) else float(np.median(v))


def where_after_opening(fr, episode, cmds, layer, half, openings, kept):
    """README "张手后箱子在哪" (added 23:30 before reading s2cx): for each executed opening after the first closing, at
    +1 s and +5 s: bottom above the board, over the board, hand / body / outside forces, verdict at 5 s."""
    from exp5_tool import over_board
    out = []
    top = float(layer['min'][2])
    for o, k in zip(openings, kept):
        item = {'time': float(o), 'kept_after': k}
        for dt in (1., 5.):
            if o+dt > fr.t[-1]+1e-9:
                item[f'at{int(dt)}'] = None
                continue
            i = fr.at(o+dt)
            item[f'at{int(dt)}'] = {
                'gap_cm': 100*(float(fr.obj[i][2])-top-half), 'over': bool(over_board(fr.obj[i], layer)),
                'left_n': _med(fr, fr.force[:, 0], i), 'right_n': _med(fr, fr.force[:, 1], i),
                'other_n': _med(fr, fr.other, i),
                'external_n': None if fr.external is None else _med(fr, fr.external, i),
                'arena': fr.arena[i] if fr.arena is not None else None}
        a = item['at5']
        if a is None:
            item['verdict'] = '窗口不够'
        elif a['over'] and abs(a['gap_cm']) <= 1. and (a['left_n'] or 0) < 1 and (a['right_n'] or 0) < 1:
            item['verdict'] = '落到板上'
        elif a['gap_cm'] > 1. and ((a['left_n'] or 0) >= 1 or (a['right_n'] or 0) >= 1 or (a['other_n'] or 0) >= 1):
            item['verdict'] = '夹在两手之间'
        else:
            item['verdict'] = '其他'
        out.append(item)
    return out


def fall_detail(fr, row, cmds, rest, lift_m):
    t = row['fall_time']
    if t is None:
        return None
    lift_idx = {x['index'] for x in row['lifts']}
    run = ev.running(cmds, t, lift_idx)
    c = next((c for c in cmds if c['index'] == run.get('index')), None)
    ha = ev.held_a(fr, rest, lift_m, (0, 1))
    hb2 = ev.held_b2(fr, rest, (0, 1))
    i, j = fr.at(t), fr.at(t-1.)
    return {'time': float(t), 'running': run, 'type': None if c is None else c['type'],
            'held_A': bool(ha[i]), 'held_A_1s_before': bool(ha[j]), 'held_B2': bool(hb2[i]), 'held_B2_1s_before': bool(hb2[j]),
            'box_up_cm': 100*(float(fr.obj[i][2])-rest)}


def box_row(run, tools):
    from exp5_analysis import cut_at, done_time, judge_run, obj, staged
    from exp5_tool import over_board
    from kimodo_vla.agent.episode_log import load_episode
    from kimodo_vla.agent.judge import judge, kept_after, refused
    run = Path(run)
    episode = load_episode(run)
    t = tools['thresholds']
    judged = judge_run(run, tools)
    fr = ev.box_frames(episode)
    box0 = obj((episode.get('scene') or {}).get('objects'), 'box') or obj(episode['steps'][0]['objects'], 'box')
    rest = box0['position'][2]
    layer = obj((episode.get('scene') or {}).get('objects'), 'shelf_target_layer')
    reached_fn = (lambda p: bool(over_board(p, layer))) if layer is not None else None
    # settle: every executed opening after the first closing, kept_after on the whole log (3-2 stage 8, not cumulative)
    cmds = [c for c in episode['commands'] if not refused(c)]
    first_close = next((c['time'] for c in cmds if ev.closes(c)), None)
    openings = [] if first_close is None else [c['time'] for c in cmds if ev.opens(c) and c['time'] > first_close]
    kept = [(o, kept_after(episode['steps'], o, t)) for o in openings]
    settled_at = next((o for o, k in kept if k), None)
    settled = True if settled_at is not None else (None if any(k is None for _, k in kept) else False)
    summary = episode.get('summary') or {}
    td = done_time(run, episode)
    said = summary.get('end_reason') == 'commander_done'
    done = {'said': said, 'time': td if said else None, 'end_reason': summary.get('end_reason') or 'arena_ended'}
    success = {'cut': judged['cut']['success'], 'tail': judged['tail']['success'],
               'cut_link': judged['cut']['link'], 'tail_link': judged['tail']['link']}
    row = ev.episode_events(fr, episode['commands'], refused, rest=rest, quat0=fr.quat[0], lift_a_m=tools['lifted_m'],
                            hands=(0, 1), reached_fn=reached_fn,
                            settle={'settled': settled, 'settled_at': settled_at,
                                    'openings': [{'time': o, 'kept': k} for o, k in kept]},
                            done=done, success=success)
    row['run'] = run.name
    m = EPISODE.search(run.name)
    row['ep'] = f'g{m[1]}r{m[2]}' if m else run.name
    size = (box0.get('size') or [0.21]*3)
    row['after_opening'] = None if layer is None else where_after_opening(
        fr, episode, cmds, layer, float(size[2])/2, [o for o, _ in kept], [k for _, k in kept])
    row['fall_detail'] = fall_detail(fr, row, cmds, rest, tools['lifted_m'])
    row['staged_reached_full'] = bool(staged(episode, tools['lifted_m'])[1])
    row['staged_reached_cut'] = bool(judged['cut']['reached_placement'])
    # said done but no logged moment (3-3's reference runs have no done.json), or no summary: cannot be read
    row['said_done_correctly'] = (None if (not summary or (said and td is None)) else
                                  bool(settled and said and td is not None and td >= settled_at-1e-9))
    # ---- reconciliation readings (README step 2) ----
    rec = {}
    src = ev.command_sources(episode)
    rec['has_reference'] = 'reference' in src.values()
    a = row['A']
    t_lift = a['first_held']
    carrier = 'reference' if rec['has_reference'] else None
    carry = None if t_lift is None else next(
        (c for c in cmds if (carrier is None or src[c['index']] == carrier) and c['type'] in ('walk', 'turn')
         and c['time'] >= t_lift-1e-9), None)
    held_a = ev.held_a(fr, rest, tools['lifted_m'], (0, 1))
    first_at = lambda tc: min(int(np.searchsorted(fr.t, tc-1e-9)), len(fr)-1)   # 3-2's step_at
    rec['held_at_carry'] = bool(carry is not None and held_a[first_at(carry['time'])])
    stages = [('closed', bool(fr.closed.all(axis=1).any())), ('lifted', a['ever']), ('held_2s', a['held_2s']),
              ('held_at_carry', rec['held_at_carry']), ('reached', row['staged_reached_full']),
              ('on_board', bool(row['arena_any'])), ('settled', settled)]
    cum, passed = {}, True
    for k, v in stages:
        cum[k] = None if passed is None else (False if not passed else v)
        passed = cum[k]
    rec['funnel_cum'] = cum
    fl = row['first_lift']
    if fl is not None:
        tr = fl['end']+ev.AFTER_LIFT_S
        idx = [i for i in range(len(fr)) if fl['time']-1e-9 <= fr.t[i] <= tr+1e-9]
        rec['picked_311'] = bool(any(held_a[i] for i in idx) and held_a[fr.at(tr)])
        w = [i for i in range(len(fr)) if fl['end']+.9-1e-9 <= fr.t[i] <= fl['end']+1.1+1e-9]
        if w:
            f = np.nanmedian(fr.force[w], axis=0)
            rec['force_1s'] = {'left': float(f[0]), 'right': float(f[1]), 'mean': float(f.mean()),
                               'held_A': bool(held_a[fr.at(fl['end']+1.)])}
    else:
        rec['picked_311'] = False
    cut_ep = cut_at(episode, td) if td is not None else episode
    verdict = judge(cut_ep, t, fk=tools['fk'], grasp_config=tools['grasp'])
    v = (verdict.get('failed_check') or {}).get('value') or {}
    rec['judge_cut_link'] = 'success' if verdict['success'] else str(verdict.get('link'))
    rec['judge_dropped_at'] = v.get('dropped_at') if isinstance(v, dict) else None
    rec['judge_fell_at'] = v.get('fell_at') if isinstance(v, dict) else None
    lift_idx = {x['index'] for x in row['lifts']}
    if rec['judge_dropped_at'] is not None:
        rec['judge_drop_running'] = ev.running(cmds, rec['judge_dropped_at'], lift_idx)
        rec['judge_drop_after_t_lift_s'] = None if t_lift is None else rec['judge_dropped_at']-t_lift
    row['reconcile'] = rec
    return row


# ---- double desk hammer (3-6) ------------------------------------------------------------------
def load_exp6(path):
    """3-6's own reading program (its branch's ``exp6_check.py``, called, not copied or changed)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location('exp6_check', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def hammer_row(run, exp6):
    """README "双桌搬锤子": one hand holds (any one); A = that hand closed + hammer >= 10 cm up (3-6 lifted_m);
    placement area = basket_goal footprint; success = 3-6's kept read at the declared done (cut) / whole log (tail);
    settled = 3-6's kept on the whole log (after the first opening of the grasping hand, as 3-6 reads it)."""
    from kimodo_vla.agent.episode_log import load_episode
    from kimodo_vla.agent.judge import refused
    run = Path(run)
    episode = load_episode(run)
    thr = json.loads((Path(exp6.__file__).parent/'exp6_thresholds.json').read_text())
    whole, cut = exp6.readings(run, thr, cut=False), exp6.readings(run, thr, cut=True)
    fr = ev.box_frames(episode, 'hammer', 'hammer_contact')
    rest = float(fr.obj[0][2])
    scene = json.loads((run/'loop'/'scene.json').read_text()) if (run/'loop'/'scene.json').exists() else {}
    goal = next((o for o in scene.get('objects', []) if o['name'] == 'basket_goal'), None)
    reached_fn = None if goal is None else (lambda p: bool(goal['min'][0] <= p[0] <= goal['max'][0]
                                                            and goal['min'][1] <= p[1] <= goal['max'][1]))
    summary = json.loads((run/'loop'/'summary.json').read_text()) if (run/'loop'/'summary.json').exists() else {}
    td = exp6.done_time(run/'loop', summary)
    said = summary.get('end_reason') == 'commander_done'
    done = {'said': said, 'time': td if said else None, 'end_reason': summary.get('end_reason') or 'arena_ended'}
    opened = whole.get('opened_s')
    # as the box reader: no opening after the closing -> not settled (exp6_check gives None there); None only when
    # the log ends within 5 s of the opening
    settled = whole['kept'] if opened is not None else False
    success = {'cut': bool(cut['kept']), 'tail': bool(whole['kept']), 'cut_link': cut['stage'], 'tail_link': whole['stage']}
    row = ev.episode_events(fr, episode['commands'], refused, rest=rest, quat0=fr.quat[0],
                            lift_a_m=float(exp6.value(thr, 'lifted_m')), hands=(0, 1), single_hand=True,
                            reached_fn=reached_fn,
                            settle={'settled': settled, 'settled_at': opened if settled else None,
                                    'openings': [] if opened is None else [{'time': opened, 'kept': settled}]},
                            done=done, success=success)
    row['run'] = run.name
    m = EPISODE.search(run.name)
    row['ep'] = f'g{m[1]}r{m[2]}' if m else run.name
    # the "进入放置区域" rows: 3-6's own "over_basket" test (the grasping hand closed, between its closing and the
    # first opening, hammer centre over the goal box's footprint), whole log / cut at the declared done.
    # exp6_check's stage moves on to 'released' after an opening, so the test is redone here with its inputs.
    hidx = [ev.SIDES.index(h) for h in (whole.get('hand') or '').split('+') if h]
    c0, c1 = whole.get('closed_s'), whole.get('opened_s')

    def over_basket(t_end):
        if reached_fn is None or c0 is None or not hidx:
            return False
        return any(fr.closed[i, hidx].any() and c0-.01 <= fr.t[i] < (np.inf if c1 is None else c1-.01)
                   and fr.t[i] <= t_end+1e-9 and reached_fn(fr.obj[i]) for i in range(len(fr)))
    row['staged_reached_full'] = over_basket(np.inf)
    row['staged_reached_cut'] = over_basket(np.inf if td is None else td)
    row['said_done_correctly'] = (None if not summary else
                                  bool(settled and said and td is not None and opened is not None and td >= opened-1e-9))
    row['exp6'] = {'whole': {k: whole.get(k) for k in ('stage', 'kept', 'arena', 'hand', 'closed_s', 'opened_s', 'lift_m')},
                   'cut': {k: cut.get(k) for k in ('stage', 'kept', 'arena')}}
    row['reconcile'] = {}
    return row


# ---- SIMPLE (3-10) -----------------------------------------------------------------------------
def simple_frames(steps, fall_step):
    """bridge-steps.jsonl -> Frames. Hand closed = hand bit >= 0.5; touch = a link of that hand in the box's contact
    list; force only when the run logged ``hand_force_n`` (3-11 switches), else none; no external / other-body
    force, so B2 is not read (None)."""
    side_of = lambda name: 0 if name.startswith('left') else (1 if name.startswith('right') else None)
    touch = [[any(side_of(n) == h for n in (s.get('hand_box_contacts') or [])) for h in (0, 1)] for s in steps]
    has_force = all('hand_force_n' in s for s in steps)
    return ev.Frames(
        t=[s['time'] for s in steps], closed=[[v >= .5 for v in s['hands'][:2]] for s in steps],
        wrist=[s['wrists'][:2] for s in steps], obj=[s['box'] for s in steps], quat=[s['box_quat'] for s in steps],
        yaw=[ev.yaw_of(s['root'][3:7]) for s in steps], force=[s['hand_force_n'][:2] for s in steps] if has_force else None,
        touch=touch, fallen=[fall_step is not None and s['step'] >= fall_step for s in steps],
        arena=[bool(s.get('success')) for s in steps])


def simple_row(run, bounds):
    """README "SIMPLE": one hand holds (any one); A = a closed hand + box >= 5 cm up (3-10's lift); success = the
    official success within the official step limit (bridge-summary.json, as 3-10 counts it). The episode stops at the
    official success, so a successful episode's log ends there. Placement area only in the carry task (basket bounds)."""
    from kimodo_vla.agent.episode_log import load_episode
    from kimodo_vla.agent.judge import refused
    run = Path(run)
    episode = load_episode(run)
    summ = json.loads((run/'bridge-summary.json').read_text())
    steps = [json.loads(l) for l in (run/'bridge-steps.jsonl').read_text().splitlines() if l.strip()]
    fr = simple_frames(steps, summ.get('fall_step'))
    rest = float(fr.obj[0][2])
    b = (bounds or {}).get(run.name)
    carry = 'BetweenTables' in summ.get('env_id', '')   # the carry task; the other three are pick tasks
    reached_fn = None
    if carry and b is not None:
        reached_fn = lambda p: bool(b['basket_min'][0] <= p[0] <= b['basket_max'][0]
                                    and b['basket_min'][1] <= p[1] <= b['basket_max'][1])
    ok = summ.get('success_by_official_max')
    if ok is None:   # older summaries (3-10's carry reference): the official limit there is 1200 steps
        ok = summ.get('success_by_1200')
    ok = bool(ok)
    # these runs keep no loop summary; "said done" = a commander reply whose command is done (vlm.jsonl)
    said_at = next((float(v['time']) for v in episode.get('vlm') or []
                    if isinstance(v.get('command'), dict) and v['command'].get('type') == 'done'), None)
    said = said_at is not None
    loop_summary = episode.get('summary') or summ.get('loop_summary') or {}
    done = {'said': said, 'time': said_at, 'end_reason': 'commander_done' if said else (loop_summary.get('end_reason') or 'sim_ended')}
    td = said_at
    # carry: "settled" = the official success (box in the basket ends the episode); pick tasks have no placing step
    settle = {'settled': ok if carry else False, 'settled_at': float(fr.t[-1]) if (carry and ok) else None, 'openings': []}
    row = ev.episode_events(fr, episode['commands'], refused, rest=rest, quat0=fr.quat[0], lift_a_m=.05,
                            hands=(0, 1), single_hand=True, reached_fn=reached_fn, settle=settle, done=done,
                            success={'cut': ok, 'tail': ok, 'cut_link': 'success' if ok else 'fail', 'tail_link': None},
                            close_measured=True)
    row['run'] = run.name
    row['ep'] = run.name
    row['task'] = summ.get('env_id')
    row['no_placement'] = not carry
    row['staged_reached_full'] = row['staged_reached_cut'] = bool(row['A'].get('reached'))
    row['said_done_correctly'] = None   # the episode stops at the official success: "said after settling" does not apply
    row['official'] = {k: summ.get(k) for k in ('success_step', 'official_max_steps', 'lift_5cm_step', 'max_box_lift_m',
                                                'fell', 'fall_step', 'steps')}
    for name in ('A', 'B'):
        row[name]['cause'] = ev.direct_cause(row, name)
        row[name]['cause_v2'] = ev.direct_cause_v2(row, name)
    row['reconcile'] = {}
    return row


# ---- step 4: replay shortlist (a list only; nothing is copied anywhere) -------------------------
def replay_key(r):
    """The quantity a category is ordered by: seconds from the end of the first lift to the first release under A
    (released episodes), else the episode's length."""
    rel = r['A']['releases']
    if rel and rel[0].get('after_first_lift_end_s') is not None:
        return float(rel[0]['after_first_lift_end_s'])
    return float(r['end_time'])


def shortlist(cells, roots):
    """Rule (README step 4): per cell, failures grouped by direct cause v2 under A; per group the typical episode
    (its key nearest the group's median) and, with >= 2 in the group, the anomalous one (farthest from the median);
    plus every failure whose direct cause differs between A and B2 (where the two rules part); the cell's first
    success as a control. Each pick is shown with its video files (count, bytes)."""
    out, total_n, total_b = [], 0, 0
    for name, rows in cells.items():
        root = Path(roots[name])
        fails = [r for r in rows if not r['success']['cut']]
        groups = {}
        for r in fails:
            groups.setdefault(r['A']['cause_v2'], []).append(r)
        picks = []
        for cause, rs in sorted(groups.items(), key=lambda kv: -len(kv[1])):
            med = float(np.median([replay_key(r) for r in rs]))
            order = sorted(rs, key=lambda r: abs(replay_key(r)-med))
            picks.append((order[0], f'{cause}（{len(rs)} 个）典型'))
            if len(rs) >= 2:
                picks.append((order[-1], f'{cause}（{len(rs)} 个）反常'))
        for r in fails:
            if 'B2' in r and r['B2']['cause_v2'] != r['A']['cause_v2'] and r not in [p[0] for p in picks]:
                picks.append((r, f'A / B2 直接原因不同：{r["A"]["cause_v2"]} / {r["B2"]["cause_v2"]}'))
        ok = [r for r in rows if r['success']['cut']]
        if ok:
            picks.append((ok[0], '成功对照'))
        for r, why in picks:
            vids = sorted(Path(root, r['run']).glob('videos/*.mp4')) if (root/r['run']).is_dir() else []
            size = sum(v.stat().st_size for v in vids)
            total_n += len(vids)
            total_b += size
            out.append(f'| {name} | {r["ep"]} | {why} | {replay_key(r):.2f} | {len(vids)} | {size/1e6:.1f} MB |')
    head = ['| 格 | 回合 | 为什么挑 | 排序量（s） | 视频文件数 | 大小 |', '|---|---|---|---|---|---|']
    return '\n'.join(head+out+[f'| 合计 | {len(out)} 个回合 | | | {total_n} | {total_b/1e6:.1f} MB |'])


# ---- tables ------------------------------------------------------------------------------------
def runs_of(pattern):
    return sorted(p for p in glob.glob(pattern) if Path(p, 'loop').is_dir() and EPISODE.search(Path(p).name))


def yes(x):
    return x is True


def segment_table(cells):
    names = list(cells)
    rules = ('A', 'B', 'B2')
    R = lambda r, n: r.get(n) or {}
    rows = [
        ('碰到箱子（手，≥ 1 N）', lambda r: r['t_touch'] is not None),
        ('两手合上（某一记录点两手都合着）', lambda r: r['both_closed_ever']),
        ('合着的手碰到（t_c）', lambda r: r['t_c'] is not None),
        ('首次抬起指令（3-11 定义）', lambda r: r['first_lift'] is not None)]
    rows += [(f'拿着过 {n}', lambda r, n=n: R(r, n).get('ever')) for n in rules]
    rows += [(f'首次抬起后第 2 秒拿着 {n}', lambda r, n=n: yes(R(r, n).get('at_lift_end_2s')) and not R(r, n).get('window_short'))
             for n in rules]
    rows += [('…其中窗口不够（单列）', lambda r: r['A'].get('window_short'))]
    rows += [(f'曾连续拿着 2 s {n}', lambda r, n=n: R(r, n).get('held_2s')) for n in rules]
    rows += [(f'拿着时执行过走或转 {n}', lambda r, n=n: (R(r, n).get('walk_while_held') or 0) > 0) for n in rules]
    rows += [(f'{n} 拿着时箱子在放置区域上方', lambda r, n=n: yes(R(r, n).get('reached'))) for n in rules]
    rows += [('进入放置区域（实验 5 staged，整份日志：抬起 5 cm 以后两手一直合着期间）', lambda r: r['staged_reached_full']),
             ('进入放置区域（实验 5 staged，截在宣布完成处）', lambda r: r['staged_reached_cut'])]
    rows += [
        ('Arena 到层板（任一记录点）', lambda r: yes(r['arena_any'])),
        ('放稳（张手后 5 s，整份日志）', lambda r: r['settle'].get('settled') is True),
        ('…放稳窗口不够（单列）', lambda r: r['settle'].get('settled') is None),
        ('正确说了完成（放稳后才说）', lambda r: r['said_done_correctly']),
        ('冻结判定 cut', lambda r: r['success']['cut']), ('冻结判定 tail', lambda r: r['success']['tail']),
    ]
    out = ['| 行 | ' + ' | '.join(f'{n}（{len(cells[n])}）' for n in names) + ' |', '|---|' + '---|'*len(names)]
    def cell(rs, f, label):
        n_yes = sum(1 for r in rs if f(r))
        if 'B2' in label and not any('B2' in (r.get('rules') or []) for r in rs):
            return '读不了'   # no force on anything but the hands in these logs
        n_none = sum(1 for r in rs if f(r) is None) if label.startswith('正确说了完成') else 0
        if n_none == len(rs):
            return '读不了'
        return f'{n_yes}（{n_none} 个读不了）' if n_none else str(n_yes)
    for label, f in rows:
        out.append(f'| {label} | ' + ' | '.join(cell(cells[n], f, label) for n in names) + ' |')
    return '\n'.join(out)


def release_table(cells):
    out = []
    for n, rows in cells.items():
        for name in [x for x in ('A', 'B', 'B2') if all(x in r for r in rows)]:
            cats, delay = ev.release_bins(rows, name, True)
            allc, _ = ev.release_bins(rows, name, False)
            put = sum(1 for r in rows for x in r[name]['releases'][:1] if x.get('on_target_after'))
            short = sum(1 for r in rows for x in r[name]['releases'][:1] if x['held_s'] < .5)
            long_c = Counter((x['running']['cat'] if x['running']['cat'] != '指令之间' else '指令之间')
                             for r in rows for x in [y for y in r[name]['releases'] if y['held_s'] >= .5][:1])
            out.append(f'- {n} 判法 {name}：第一次离手 {sum(cats.values())} 个回合 —— '
                       + '、'.join(f'{k} {v}' for k, v in cats.most_common())
                       + f'；离首次抬起结束：' + '、'.join(f'{k} {v}' for k, v in sorted(delay.items()))
                       + f'；所有离手 {sum(allc.values())} 次 —— ' + '、'.join(f'{k} {v}' for k, v in allc.most_common())
                       + f'（新增）第一次离手里 1.5 s 内 Arena 判在层板上的 {put} 个、这一段拿了不到 0.5 s 的 {short} 个；'
                       + '只算拿了 ≥ 0.5 s 的段，第一次离手：' + '、'.join(f'{k} {v}' for k, v in long_c.most_common()))
    return '\n'.join(out)


def failure_table(cells):
    out = []
    for n, rows in cells.items():
        fails = [r for r in rows if not r['success']['cut']]
        for name in [x for x in ('A', 'B', 'B2') if all(x in r for r in rows)]:
            e = Counter(r[name]['earliest']['what'] for r in fails)
            c = Counter(r[name]['cause'] for r in fails)
            c2 = Counter(r[name]['cause_v2'] for r in fails)
            t = Counter(x for r in fails for x in r[name]['tags'])
            out.append(f'- {n} 判法 {name}，没成 {len(fails)} 个：最早异常 ' + '、'.join(f'{k} {v}' for k, v in e.most_common())
                       + '；直接原因 ' + '、'.join(f'{k} {v}' for k, v in sorted(c.items()))
                       + '；直接原因（新增列 v2）' + '、'.join(f'{k} {v}' for k, v in sorted(c2.items()))
                       + '；标签 ' + '、'.join(f'{k} {v}' for k, v in t.most_common()))
    return '\n'.join(out)


def disagreements(cells):
    out = []
    for n, rows in cells.items():
        for other in [x for x in ('B', 'B2') if all(x in r for r in rows)]:
            for key, label in (('at_lift_end_2s', '第 2 秒拿着'), ('held_2s', '曾连续拿着 2 s')):
                diff = [r for r in rows if bool(r['A'][key]) != bool(r[other][key])]
                out.append(f'- {n} {label} A≠{other} {len(diff)} 个：' + '；'.join(
                    f"{r['ep']}（A {'是' if r['A'][key] else '否'} / {other} {'是' if r[other][key] else '否'}，"
                    f"A 成立而两手力不都过 1 N {r['a_without_force_s']:.1f} s，A 成立而身体别处托着 {r.get('a_body_carried_s', 0):.1f} s）"
                    for r in diff))
    return '\n'.join(out)


def fmt(x, d=1):
    return '—' if x is None else (f'{x:.{d}f}' if isinstance(x, float) else str(x))


def episode_table(rows):
    head = ('| 回合 | cut | 碰到 s | 合手前移 cm / 转 ° | 首次抬起（结束 s） | 第2秒 A/B/B2 | 连续2s A/B/B2（A 起点 s） | '
            '第一次离手 A：时刻 s、指令、怎么离、滑 cm | 第一次离手 B | 拒收 | 放置 A/B | 放稳 | 说完成 s | 最早异常 A | 直接原因 A | 直接原因 B | 直接原因 B2 | 第一次离手 B2 | 直接原因 v2 A | 直接原因 v2 B2 |')
    out = [head, '|' + '---|'*20]
    for r in rows:
        fl = r['first_lift']
        rel = lambda name: '—' if not r[name]['releases'] else (
            lambda x: f"{x['time']:.2f}、{x['running']['cat']}{'（前' + x['running']['prev'] + '）' if x['running']['between'] else ''}、{x['how']}、{x['slide_cm']:.1f}")(r[name]['releases'][0])
        yn = lambda v: '—' if v is None else ('是' if v else '否')
        out.append('| ' + ' | '.join([
            r['ep'], '成' if r['success']['cut'] else '败', fmt(r['t_touch'], 2),
            f"{r['pre_move_cm']:.1f} / {r['pre_rot_deg']:.0f}",
            '—' if fl is None else f"{fl['type']}#{fl['index']}（{fl['end']:.2f}）",
            '/'.join(yn(r[n]['at_lift_end_2s']) for n in ('A', 'B', 'B2') if n in r) + ('（窗口不够）' if r['A'].get('window_short') else ''),
            '/'.join(yn(r[n]['held_2s']) for n in ('A', 'B', 'B2') if n in r) + f"（{fmt(r['A']['held_2s_from'], 2)}）",
            rel('A'), rel('B'), str(len(r['refused'])), f"{yn(r['A']['reached'])}/{yn(r['B']['reached'])}",
            {True: '是', False: '否', None: '窗口不够'}[r['settle'].get('settled')],
            fmt(r['done'].get('time'), 2), r['A']['earliest']['what'], r['A']['cause'], r['B']['cause'],
            (r.get('B2') or {}).get('cause', '—'), rel('B2') if 'B2' in r else '—', r['A']['cause_v2'],
            (r.get('B2') or {}).get('cause_v2', '—')]) + ' |')
    return '\n'.join(out)


# ---- reconciliation (README step 2, box only) ---------------------------------------------------
def after_opening_table(rows):
    out = ['| 回合 | 张手 s | 5 s 时底面比板面高 cm | 在板上方 | 左/右手 N | 身体其他 N | 外界 N | 冻结判定放稳 | Arena | 判 |',
           '|---|---|---|---|---|---|---|---|---|---|']
    f = lambda x: '—' if x is None else f'{x:.1f}'
    for r in rows:
        for o in r.get('after_opening') or []:
            a = o['at5']
            if a is None:
                out.append(f"| {r['ep']} | {o['time']:.2f} | — | — | — | — | — | {o['kept_after']} | — | 窗口不够 |")
                continue
            out.append(f"| {r['ep']} | {o['time']:.2f} | {a['gap_cm']:.1f} | {'是' if a['over'] else '否'} | "
                       f"{f(a['left_n'])}/{f(a['right_n'])} | {f(a['other_n'])} | {f(a['external_n'])} | {o['kept_after']} | "
                       f"{a['arena']} | {o['verdict']} |")
    c = Counter(o['verdict'] for r in rows for o in (r.get('after_opening') or []))
    eps = Counter()
    for r in rows:
        for k in {o['verdict'] for o in (r.get('after_opening') or [])}:
            eps[k] += 1
    return '\n'.join(out + ['', '张手次数：' + '、'.join(f'{k} {v}' for k, v in c.most_common())
                            + '；回合数（有过这种张手的）：' + '、'.join(f'{k} {v}' for k, v in eps.most_common())])


def fall_table(rows):
    out = ['| 回合 | 倒的时刻 s | 正在执行 | A 拿着（那一刻 / 1 s 前） | B2 拿着（那一刻 / 1 s 前） | 箱子比开局高 cm |',
           '|---|---|---|---|---|---|']
    yn = lambda x: '是' if x else '否'
    for r in rows:
        d = r.get('fall_detail')
        if not d:
            continue
        run = d['running']
        what = run['cat'] + (f"（前一条 {run.get('prev')}）" if run.get('between') else '') + f"，#{run.get('index')} {d['type']}"
        out.append(f"| {r['ep']} | {d['time']:.2f} | {what} | {yn(d['held_A'])} / {yn(d['held_A_1s_before'])} | "
                   f"{yn(d['held_B2'])} / {yn(d['held_B2_1s_before'])} | {d['box_up_cm']:.1f} |")
    return '\n'.join(out)


def fisher_two_sided(a, b, c, d):
    from scipy.stats import fisher_exact
    return float(fisher_exact([[a, b], [c, d]])[1])


def reconcile(rows):
    lines = []
    cum = Counter()
    for r in rows:
        for k, v in r['reconcile']['funnel_cum'].items():
            cum[k] += v is True
    lines.append('- 3-2 漏斗（累积）重算：' + ' / '.join(f'{k} {cum[k]}' for k in
                                                ('closed', 'lifted', 'held_2s', 'held_at_carry', 'reached', 'on_board', 'settled')))
    picked = [r for r in rows if r['reconcile']['picked_311']]
    lines.append(f"- 3-11 picked（首次抬起后第 2 秒拿住）：{len(picked)}：" + '、'.join(r['ep'] for r in picked))
    knocked = [r for r in rows if r['knocked']]
    lines.append(f"- 3-9 合手前被拨动（> 45° 或 > 9.95 cm）：{len(knocked)}/{len(rows)}；到了接触（t_c）的失败里 "
                 f"{sum(1 for r in knocked if r['t_c'] is not None and not r['success']['cut'])}/"
                 f"{sum(1 for r in rows if r['t_c'] is not None and not r['success']['cut'])}，成功里 "
                 f"{sum(1 for r in knocked if r['success']['cut'])}/{sum(1 for r in rows if r['success']['cut'])}")
    k_p = sum(1 for r in rows if r['knocked'] and r['reconcile']['picked_311'])
    k_n = sum(1 for r in rows if r['knocked'])
    u_p = sum(1 for r in rows if not r['knocked'] and r['reconcile']['picked_311'])
    u_n = len(rows)-k_n
    lines.append(f"- Codex 复算 1（被拨动 × picked）：被拨动 {k_p}/{k_n}，没被拨动 {u_p}/{u_n}，Fisher p = "
                 f"{fisher_two_sided(k_p, k_n-k_p, u_p, u_n-u_p):.3f}")
    low = [r for r in rows if (r['reconcile'].get('force_1s') or {}).get('held_A') and r['reconcile']['force_1s']['mean'] < 2.5]
    lines.append(f"- Codex 复算 2（抬起结束后 1 s 还拿着(A)、两手平均力 < 2.5 N）：{len(low)} 个，其中 picked "
                 f"{sum(1 for r in low if r['reconcile']['picked_311'])}：" + '、'.join(
                     f"{r['ep']}（{r['reconcile']['force_1s']['mean']:.2f} N，picked {'是' if r['reconcile']['picked_311'] else '否'}）" for r in low))
    g = next((r for r in rows if r['ep'] == 'g1r02'), None)
    if g:
        lines.append(f"- Codex 复算 3（g1r02）：picked {g['reconcile']['picked_311']}；1 s 力 {g['reconcile'].get('force_1s')}；"
                     f"A 成立而 B 第 2 条（两手力）不成立累计 {g['a_without_force_s']:.2f} s；第 2 秒 A {g['A']['at_lift_end_2s']} / B {g['B']['at_lift_end_2s']}")
    drops = [r for r in rows if r['reconcile']['judge_cut_link'] == '5']
    cats = Counter()
    for r in drops:
        run = r['reconcile'].get('judge_drop_running')
        d = r['reconcile'].get('judge_drop_after_t_lift_s')
        cats[('无 dropped_at' if run is None else (run['cat'] if run['cat'] != '指令之间' else '指令之间（前' + run['prev'] + '）'))] += 1
    lines.append(f"- 冻结判定 cut 第 5 环 {len(drops)} 个，dropped_at 时正在执行：" + '、'.join(f'{k} {v}' for k, v in cats.most_common()))
    lines.append('  逐个：' + '；'.join(
        f"{r['ep']} {fmt(r['reconcile'].get('judge_dropped_at'), 2)}（+{fmt(r['reconcile'].get('judge_drop_after_t_lift_s'), 2)} s，"
        f"{(r['reconcile'].get('judge_drop_running') or {}).get('cat', '—')}"
        f"{'/前' + r['reconcile']['judge_drop_running']['prev'] if (r['reconcile'].get('judge_drop_running') or {}).get('between') else ''}）"
        for r in drops))
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('task', choices=['box', 'hammer', 'simple', 'shortlist'])
    ap.add_argument('--from-json', nargs=3, action='append', metavar=('JSON', 'CELL', 'RUNS_ROOT'),
                    help='shortlist: a cell from an earlier output and where its run folders are')
    ap.add_argument('--bounds', help="SIMPLE carry: 3-10's eval-basket-bounds.json")
    ap.add_argument('--exp6', help="3-6's exp6_check.py (hammer)")
    ap.add_argument('--cell', nargs=2, action='append', metavar=('NAME', 'GLOB'), default=[])
    ap.add_argument('--out', required=True)
    ap.add_argument('--md')
    ap.add_argument('--reconcile', action='append', default=[])
    ap.add_argument('--episodes', action='append', default=[], help='print the per-episode table for this cell')
    ap.add_argument('--shelf', action='append', default=[], help='box: where the box is after each opening, this cell')
    ap.add_argument('--falls', action='append', default=[], help='box: the falls of this cell')
    args = ap.parse_args()
    if args.task == 'shortlist':
        cells, roots = {}, {}
        for path, cell, root in args.from_json:
            cells[cell] = json.loads(Path(path).read_text())[cell]
            roots[cell] = root
        text = '## 重放挑选清单\n' + shortlist(cells, roots)
        Path(args.out).write_text(text)
        print(text)
        return
    if args.task == 'box':
        tools = box_tools()
        read = lambda r: box_row(r, tools)
    elif args.task == 'hammer':
        exp6 = load_exp6(args.exp6)
        read = lambda r: hammer_row(r, exp6)
    else:
        bounds = json.loads(Path(args.bounds).read_text()) if args.bounds else {}
        read = lambda r: simple_row(r, bounds)
    cells = {}
    for name, pattern in args.cell:
        runs = runs_of(pattern) if args.task != 'simple' else sorted(
            p for p in glob.glob(pattern) if Path(p, 'bridge-steps.jsonl').is_file())
        cells[name] = [read(r) for r in runs]
        print(f'# {name}: {len(runs)} episodes', file=sys.stderr)
    Path(args.out).write_text(json.dumps(plain(cells), ensure_ascii=False, indent=1))
    md = ['## 分段表', segment_table(cells), '', '## 离手时刻', release_table(cells), '', '## 失败标注', failure_table(cells),
          '', '## 两种判法不一致的回合', disagreements(cells)]
    for name in args.reconcile:
        md += ['', f'## 对账：{name}', reconcile(cells[name])]
    for name in args.episodes:
        md += ['', f'## 逐回合：{name}', episode_table(cells[name])]
    for name in args.shelf:
        md += ['', f'## 张手后箱子在哪：{name}', after_opening_table(cells[name])]
    for name in args.falls:
        md += ['', f'## 摔倒：{name}', fall_table(cells[name])]
    text = '\n'.join(md)
    if args.md:
        Path(args.md).write_text(text)
    print(text)


if __name__ == '__main__':
    main()
