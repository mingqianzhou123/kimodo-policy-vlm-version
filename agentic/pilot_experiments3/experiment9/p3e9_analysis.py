"""Third pilot batch, experiment 9: the readings (rules in experiment9/README.md, written before the runs). Only reads
the run folders; the frozen judge (``kimodo_vla/agent/judge.py`` with experiment 3's thresholds) and the readings of
experiment 5 (``exp5_analysis.judge_run``: cut at done / whole log, lifted, reached placement) and of pilot 3
experiment 2 (``exp2_funnel``: holding, hold end, loss class) are called, never changed.

    python agentic/pilot_experiments3/experiment9/p3e9_analysis.py \\
        --cell orig 'p3e9eval-pp_box-p3e9_orig-<tag>-g*r*' --cell surf 'p3e9eval-pp_box-p3e9_surf-<tag>-g*r*' ... \\
        --out <json outside the repository>

Per episode: success both ways, Arena, lifted, reached placement, the judge's link / phase / failed check, planner
refusals, the first moment Arena judged success (simulation clock), the reference's grasp commands (close, squeeze,
lift) and what happened during and after the lift, the commanded and measured wrist gaps, and the box's contact force
from each robot body at three moments (after closing, mid-lift, 1 s after the lift). Every cell is compared with
``orig`` (exact McNemar; threshold >= 25 percentage points and p < 0.01).
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PILOTS2 = HERE.parents[1]/'pilot_experiments2'
for _p in (HERE.parents[2], HERE.parents[1]/'scripts', PILOTS2/'experiment4', PILOTS2/'experiment5',
           HERE.parent/'experiment2'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from paths import RUNS  # noqa: E402
from exp4_analysis import mcnemar_exact, pct, wilson  # noqa: E402,F401

EPISODE = re.compile(r'-g(\d)r(\d\d)$')
OLD_TABLE = PILOTS2/'experiment3'/'README.md'
SLIP_S = 2.0          # README: "slipped out after the lift" = holding ended within this long of the lift
LIFT_MISS_S = 1.0     # README: "not carried up" = no lift by this long after the lift command's end
MOMENTS = ('closed', 'mid_lift', 'after_lift_1s')
TOUCH_N = .5          # README: a body "touches" in an episode when its median force at the moment is at least this


def lines(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()] if Path(path).exists() else []


def old_times():
    """First Arena success per episode of the reference's second measurement on the 60 official layouts (experiment 3
    README, table "逐回合（两次并排）"), simulation clock; episodes where Arena never judged success are left out."""
    out, inside = {}, False
    for line in OLD_TABLE.read_text().splitlines():
        if line.startswith('#### 逐回合（两次并排）'):
            inside = True
            continue
        if inside and line.startswith('#'):
            break
        m = re.match(r'^\| (g\dr\d\d) \| [^|]+ \| [^|]+ \| ([\d.]+) s', line) if inside else None
        if m:
            out[m[1]] = float(m[2])
    return out


# ---- the reference's grasp -----------------------------------------------------------------------
def executed(c):
    from kimodo_vla.agent.judge import refused
    return not refused(c)


def both_close(c):
    return c['type'] == 'hand' and c['command'].get('left') == 'close' and c['command'].get('right') == 'close'


def grasp_commands(episode):
    """(close, squeeze, lift): the first executed command closing both hands after an executed hand_pose, and the
    next two commands if they are executed hand_pose commands (the reference's squeeze and lift); None if missing."""
    cmds = episode['commands']
    seen_pose = False
    for i, c in enumerate(cmds):
        if c['type'] == 'hand_pose' and executed(c):
            seen_pose = True
        if seen_pose and both_close(c) and executed(c):
            nxt = [d for d in cmds[i+1:i+3]]
            ok = [d if d['type'] == 'hand_pose' and executed(d) else None for d in nxt]
            ok += [None]*(2-len(ok))
            return c, ok[0], (ok[1] if ok[0] is not None else None)
    return None, None, None


def end_time(c):
    return (c.get('end') or {}).get('time', c['time'])


def target_gap(c):
    if c is None:
        return None
    h = c['command']['hands']
    return float(np.linalg.norm(np.subtract(h['left']['position'], h['right']['position'])))


def window(steps, t0, t1):
    return [s for s in steps if t0-1e-9 <= s['time'] <= t1+1e-9]


def moments(squeeze, lift):
    """README: the three windows (start, end) in simulation time, or None where the command is missing."""
    out = {k: None for k in MOMENTS}
    if squeeze is not None:
        t = end_time(squeeze)
        out['closed'] = (t-.2, t)
    if lift is not None:
        mid = (lift['time']+end_time(lift))/2
        out['mid_lift'] = (mid-.1, mid+.1)
        t = end_time(lift)
        out['after_lift_1s'] = (t+.9, t+1.1)
    return out


def body_forces(rows):
    """Per body: median over the frames of |force| (0 in a frame where the body does not touch)."""
    names = sorted({n for s in rows for n in (s.get('box_contact_bodies') or {})})
    return {n: float(np.median([np.linalg.norm((s.get('box_contact_bodies') or {}).get(n, [0, 0, 0])) for s in rows]))
            for n in names}


def side_of(name):
    from arena.grasp_scene import hand_side
    return hand_side(name) or 'other'


def at_moment(episode, span, active_pose):
    if span is None:
        return None
    rows = window(episode['steps'], *span)
    if not rows:
        return None
    if not all('box_contact_bodies' in s for s in rows):
        raise ValueError(f"{episode['run']}: steps without box_contact_bodies (run without KVLA_BOX_CONTACT_BODIES=1)")
    bodies = body_forces(rows)
    per_side = defaultdict(float)
    for n, f in bodies.items():
        per_side[side_of(n)] += f
    gap = float(np.median([np.linalg.norm(np.subtract(*np.asarray(s['wrist_pos'], float)[:2])) for s in rows]))
    half_y = float(np.median([abs(s['wrist_pos'][0][1]-s['wrist_pos'][1][1])/2 for s in rows]))
    vec = lambda k: float(np.median([(s.get('box_contact') or {}).get(k, np.nan) for s in rows]))
    tg = target_gap(active_pose)
    return {'bodies': bodies, 'sum_of_bodies_n': dict(per_side), 'vector_sum_n': {'left': vec('left_n'), 'right': vec('right_n')},
            'wrist_gap_m': gap, 'target_gap_m': tg, 'half_gap_y_m': half_y, 'press_per_hand_m': None if tg is None else (gap-tg)/2,
            'box_dz_m': float(np.median([next(o for o in s['objects'] if o['name'] == 'box')['position'][2] for s in rows]))}


def pose_at(episode, t):
    """The last executed hand_pose started at or before t."""
    poses = [c for c in episode['commands'] if c['type'] == 'hand_pose' and executed(c) and c['time'] <= t+1e-9]
    return poses[-1] if poses else None


# ---- one episode -------------------------------------------------------------------------------
def episode_row(run, tools):
    from exp5_analysis import judge_run, done_time, cut_at
    from kimodo_vla.agent.episode_log import load_episode
    from kimodo_vla.agent.judge import judge, value
    import exp2_funnel as fn
    run = Path(run)
    row = judge_run(run, tools)
    episode = load_episode(run)
    t_done = done_time(run, episode)
    cut = cut_at(episode, t_done) if t_done is not None else episode
    verdict = judge(cut, tools['thresholds'], fk=tools['fk'], grasp_config=tools['grasp'])
    row['failed_check'] = None if verdict['success'] else (verdict.get('failed_check') or {}).get('check')
    commands = lines(run/'loop'/'commands.jsonl')
    row['refused'] = [{'index': c['index'], 'type': c['type'], 'time': c['time'], 'error': str(c.get('error', ''))[:160]}
                      for c in commands if c['kind'] == 'end' and c.get('status') == 'planner_refused']
    row['arena_first_s'] = next((s['time'] for s in episode['steps'] if s.get('arena_success')), None)
    press = run/'loop'/'p3e9_press.json'
    row['press'] = json.loads(press.read_text()) if press.exists() else None
    steps, t = episode['steps'], tools['thresholds']
    rest, lifted_m = fn.rest_z(episode), value(t, 'lifted_height_m')
    t_lift = next((s['time'] for s in steps if fn.holding(s, rest, lifted_m)), None)
    close, squeeze, lift = grasp_commands(episode)
    row['grasp'] = {'close_t': None if close is None else close['time'],
                    'squeeze': None if squeeze is None else [squeeze['time'], end_time(squeeze)],
                    'lift': None if lift is None else [lift['time'], end_time(lift)],
                    'squeeze_target_gap_m': target_gap(squeeze), 'lift_target_gap_m': target_gap(lift),
                    't_lift': t_lift}
    # what happened during and after the lift (README "抬起")
    hold = fn.hold_end(episode, t, t_lift)
    if lift is None:
        outcome = 'no_lift_command'
    elif t_lift is None or t_lift > end_time(lift)+LIFT_MISS_S:
        outcome = 'not_carried_up'
    elif not hold['held_to_end'] and hold['after_lift_s'] < SLIP_S:
        outcome = 'slipped_2s' if hold['how'] == 'box_low' else 'opened_2s'
    else:
        outcome = 'held_2s'
    rise = None
    if lift is not None:
        w = window(steps, lift['time'], end_time(lift)+LIFT_MISS_S)
        rise = max((next(o for o in s['objects'] if o['name'] == 'box')['position'][2]-rest for s in w), default=None)
    row['lift_outcome'] = {'outcome': outcome, 'max_rise_during_lift_m': rise,
                           'hold_end_after_lift_s': None if hold is None or hold.get('held_to_end') else hold['after_lift_s'],
                           'hold_end_after_lift_cmd_s': (None if hold is None or hold.get('held_to_end') or lift is None
                                                         else hold['at']-lift['time']),
                           'hold_end_how': None if hold is None or hold.get('held_to_end') else hold['how'],
                           'hold_end_command': None if hold is None or hold.get('held_to_end') else hold['command']}
    if not row['cut']['success']:   # where the box was lost (pilot 3 experiment 2's classes), on the log cut at done
        f = fn.funnel(cut, t, t_done, (episode.get('summary') or {}).get('end_reason'))
        hold_cut = fn.hold_end(cut, t, f['t_lift'])
        row['loss_class'] = fn.LOSS[fn.loss_class(cut, t, f['t_lift'], hold_cut, fn.walk_split(cut, t, f['t_lift']),
                                                  f['stages']['held_2s'])]
    spans = moments(squeeze, lift)
    row['moments'] = {}
    for k in MOMENTS:
        span = spans[k]
        row['moments'][k] = None if span is None else at_moment(episode, span, pose_at(episode, (span[0]+span[1])/2))
    return row


def cell(pattern, tools):
    out = {}
    for run in sorted(p for p in RUNS.glob(pattern) if (p/'loop').is_dir()):
        m = EPISODE.search(run.name)
        if m:
            out[f'g{m[1]}r{m[2]}'] = episode_row(run, tools)
    return out


# ---- tables ------------------------------------------------------------------------------------
def summary_table(cells, keys):
    n = len(keys)
    out = ['| 条件 | 成功（截在说完成） | 95% Wilson | 成功（带 6 s） | Arena | 拿起 | 抬的时候没带起来 | 抬起后 2 s 内滑出（时间 s） '
           '| 进入放置 | 规划器拒收（条 / 回合） | 指令合计 |', '|'+'---|'*11]
    for name, v in cells.items():
        s = lambda r, f: sum(v[k][r][f] for k in keys)
        lo, hi = wilson(s('cut', 'success'), n)
        outc = Counter(v[k]['lift_outcome']['outcome'] for k in keys)
        times = sorted(v[k]['lift_outcome']['hold_end_after_lift_s'] for k in keys if v[k]['lift_outcome']['outcome'] == 'slipped_2s')
        ref = sum(len(v[k]['refused']) for k in keys)
        ref_ep = sum(bool(v[k]['refused']) for k in keys)
        out.append(f"| {name} | {s('cut', 'success')}/{n} | {100*lo:.1f}%–{100*hi:.1f}% | {s('tail', 'success')}/{n} "
                   f"| {s('cut', 'arena_success')}/{n} | {s('cut', 'lifted')}/{n} | {outc['not_carried_up']} "
                   f"| {outc['slipped_2s']}{'（' + '、'.join(f'{x:.2f}' for x in times) + '）' if times else ''} "
                   f"| {s('cut', 'reached_placement')}/{n} | {ref} / {ref_ep} | {sum(v[k]['commands'] for k in keys)} |")
    return out+['']


def comparison_table(cells, keys, base='orig', reading='cut'):
    out = ['| 比较 | 成功率差 | 只在前者成功 | 只在 orig 成功 | 精确 McNemar p（双侧） | 过门槛（≥ 25 个百分点且 p < 0.01） |',
           '|---|---|---|---|---|---|']
    n = len(keys)
    for name in cells:
        if name == base or base not in cells:
            continue
        a, b = cells[name], cells[base]
        up = sum(a[k][reading]['success'] and not b[k][reading]['success'] for k in keys)
        down = sum(b[k][reading]['success'] and not a[k][reading]['success'] for k in keys)
        diff = 100*(sum(a[k][reading]['success'] for k in keys)-sum(b[k][reading]['success'] for k in keys))/n
        p = mcnemar_exact(up, down)
        out.append(f'| {name} 对 {base} | {diff:+.1f} 个百分点 | {up} | {down} | {p:.3g} | {"是" if abs(diff) >= 25 and p < .01 else "否"} |')
    return out+['']


def part(name):
    return name.replace('left_hand_', 'L ').replace('right_hand_', 'R ').replace('_link', '')


def force_table(cells, keys):
    """Per condition, moment and body: median over the episodes (0 where the body did not touch) and the number of
    episodes in which it touched (median at least TOUCH_N)."""
    out = []
    for name, v in cells.items():
        out += [f'**{name}**（{len(keys)} 个回合；部件每格：碰到的回合数（这些回合的中位数 N），碰到 = 窗口内力的中位数 ≥ {TOUCH_N} N）', '',
                '| 部件 | 合手后 | 抬起过程中 | 抬起后 1 s |', '|---|---|---|---|']
        bodies = sorted({b for k in keys for m in MOMENTS if v[k]['moments'].get(m) for b in v[k]['moments'][m]['bodies']},
                        key=lambda b: (side_of(b), b))
        for b in bodies:
            cells_ = []
            for m in MOMENTS:
                vals = [(v[k]['moments'][m] or {}).get('bodies', {}).get(b, 0.) for k in keys if v[k]['moments'].get(m)]
                hit = [x for x in vals if x >= TOUCH_N]
                cells_.append(f'{len(hit)}（{np.median(hit):.1f}）' if hit else (f'0' if vals else '—'))
            out.append(f'| {part(b)} | ' + ' | '.join(cells_)+' |')
        for side in ('left', 'right'):
            cells_ = []
            for m in MOMENTS:
                got = [v[k]['moments'][m] for k in keys if v[k]['moments'].get(m)]
                if not got:
                    cells_.append('—')
                    continue
                a = np.median([g['sum_of_bodies_n'].get(side, 0.) for g in got])
                b_ = np.nanmedian([g['vector_sum_n'][side] for g in got])
                cells_.append(f'{a:.1f}（向量和 {b_:.1f}）')
            out.append(f"| {'左' if side == 'left' else '右'}手各部件之和 | " + ' | '.join(cells_)+' |')
        cells_ = []
        for m in MOMENTS:
            got = [v[k]['moments'][m] for k in keys if v[k]['moments'].get(m)]
            cells_.append('—' if not got else
                          f"{np.median([g['wrist_gap_m'] for g in got]):.3f} / {np.median([g['target_gap_m'] for g in got if g['target_gap_m']]):.3f}")
        out.append('| 两手腕间距：实测 / 指令（m） | ' + ' | '.join(cells_)+' |')
        out.append('')
    return out


def failure_lines(cells, keys):
    out = ['| 条件 | 回合 | 冻结判定（截断：环、阶段、没过的检查） | 带 6 s | Arena | 拿起 / 进入放置 | 抬起 | 箱子在哪一步没的 | 拒收 |',
           '|'+'---|'*9]
    for name, v in cells.items():
        for k in keys:
            r = v[k]
            if r['cut']['success']:
                continue
            lo = r['lift_outcome']
            lift = {'held_2s': '拿住 2 s', 'slipped_2s': f"抬起后 {lo['hold_end_after_lift_s']:.2f} s 滑出" if lo['hold_end_after_lift_s'] is not None else '滑出',
                    'opened_2s': '2 s 内张手', 'not_carried_up': f"没带起来（最高 {100*(lo['max_rise_during_lift_m'] or 0):.1f} cm）",
                    'no_lift_command': '没到抬起'}[lo['outcome']]
            out.append(f"| {name} | {k} | {r['cut']['link']}、{r['cut']['phase']}、`{r.get('failed_check')}` | "
                       f"{'成' if r['tail']['success'] else '败'} | {'成' if r['cut']['arena_success'] else '败'} | "
                       f"{'是' if r['cut']['lifted'] else '否'} / {'是' if r['cut']['reached_placement'] else '否'} | {lift} | "
                       f"{r.get('loss_class', '—')} | {len(r['refused'])} |")
    return out+['']


def old_check(cells, keys, name='orig'):
    if name not in cells:
        return []
    old = old_times()
    v = cells[name]
    same = [k for k in keys if (v[k]['arena_first_s'] is None and k not in old) or
            (v[k]['arena_first_s'] is not None and k in old and abs(v[k]['arena_first_s']-old[k]) < .051)]
    fails = [k for k in keys if not v[k]['tail']['success']]
    return [f'{name} 对旧记录：Arena 首次判成功的时刻到 0.1 s 相同 {len(same)}/{len(keys)}；不同的：'
            + ('、'.join(f"{k}（{v[k]['arena_first_s']} 对 {old.get(k)}）" for k in keys if k not in same) or '无')
            + f'；带 6 s 读数失败的：{"、".join(fails) or "无"}（旧记录只有 g0r05）。', '']


def touch_table(pattern):
    """README: per layout (episode seed), half the wrists' measured y distance over the last 0.2 s of the squeeze in
    the original condition (the 'closed' moment), where the box held the wrists apart."""
    from kimodo_vla.agent.episode_log import load_episode
    import p3e9_press
    out = {}
    for run in sorted(p for p in RUNS.glob(pattern) if (p/'loop').is_dir() and EPISODE.search(p.name)):
        episode = load_episode(run)
        _, squeeze, _ = grasp_commands(episode)
        if squeeze is None:
            continue
        t = end_time(squeeze)
        rows = window(episode['steps'], t-.2, t)
        out[str(p3e9_press.episode_seed_of(run))] = round(float(np.median(
            [abs(s['wrist_pos'][0][1]-s['wrist_pos'][1][1])/2 for s in rows])), 5)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--cell', nargs=2, action='append', metavar=('NAME', 'PATTERN'))
    p.add_argument('--touch-table', nargs=2, metavar=('ORIG_PATTERN', 'OUT_NAME'),
                   help='Write the touch table (runs folder / OUT_NAME) from the original condition\'s runs')
    p.add_argument('--out', type=Path)
    a = p.parse_args()
    if a.touch_table:
        table = touch_table(a.touch_table[0])
        values = list(table.values())
        target = RUNS/a.touch_table[1]
        if target.exists():
            raise SystemExit(f'{target} exists: a touch table is written once')
        target.write_text(json.dumps({'_about': f'p3e9 touch table from {a.touch_table[0]}', **table}, indent=1))
        print(f'{len(table)} layouts, median {np.median(values):.4f}, range {min(values):.4f}-{max(values):.4f} -> {target}')
        return
    tools = {}
    cells = {name: cell(pattern, tools) for name, pattern in a.cell}
    keys = sorted(set.intersection(*(set(v) for v in cells.values())))
    for name, v in cells.items():
        if set(v) != set(keys):
            print(f'{name}: {len(v)} episodes, {len(keys)} shared; missing elsewhere: {sorted(set(v)-set(keys))}')
    text = (summary_table(cells, keys)+comparison_table(cells, keys)+comparison_table(cells, keys, reading='tail')
            + old_check(cells, keys)+failure_lines(cells, keys)+force_table(cells, keys))
    print('\n'.join(text))
    if a.out:
        a.out.write_text(json.dumps({'keys': keys, 'cells': cells}, indent=1, default=float))


if __name__ == '__main__':
    main()
