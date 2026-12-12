"""Third pilot batch, experiment 9, supplement: do the model's own lifts loosen like the reference's loose conditions?
Rules in experiment9/README.md ("补充：模型自己抬起的回合…", written and committed before this script). Only reads run
folders; the frozen judge and pilot 3 experiment 2's readings (``holding``, ``hold_end``, ``sources``) are called, never
changed.

    # the five conditions (bands) and the model cells on one machine
    python p3e9_model_readings.py --touch p3e9-touch-o1.json --band orig 'p3e9eval-pp_box-p3e9_orig-o1-g*r*' \\
        --band touch '...' --band liftouch '...' --cell program_c 'exp5eval-pp_box-program_c-pgc-g*r*' --out X.json
    # on a machine without the five conditions: give the bands printed by the first call
    python p3e9_model_readings.py --touch ... --bands '<json>' --cell cross_p '...' --out Y.json
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
for _p in (HERE.parents[2], HERE.parents[1]/'scripts', HERE.parents[1]/'pilot_experiments2'/'experiment4',
           HERE.parents[1]/'pilot_experiments2'/'experiment5', HERE.parent/'experiment2', HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from paths import RUNS  # noqa: E402
from p3e9_analysis import EPISODE, executed, end_time, target_gap, window  # noqa: E402

MOMENTS = ('closed', 'mid_lift', 'after_lift_1s')
NAMES = {'closed': '合手后', 'mid_lift': '抬起过程中', 'after_lift_1s': '抬起后 1 s'}
SLIP_S = 2.0
MIN_N = 3
LOOSE = ('touch', 'liftouch')
LOW_DZ_M = .02     # README amendment: a box still 2 cm or more above its start 1 s after holding ended was not dropped
GROUPS = {'held': '拿住', 'dropped': '掉了', 'opened': '张手', 'low': '抬得低'}
RULE = 'written'   # 'written' (README rules as committed in 74c01d7) or 'amended' (README, 12-12 12:10)


def nearest(steps, t):
    return min(steps, key=lambda s: abs(s['time']-t))


def lift_command(episode, t_lift):
    poses = [c for c in episode['commands'] if c['type'] == 'hand_pose' and executed(c) and c['time'] <= t_lift+1e-9]
    return poses[-1] if poses else None


def pose_at(episode, t):
    poses = [c for c in episode['commands'] if c['type'] == 'hand_pose' and executed(c) and c['time'] <= t+1e-9]
    return poses[-1] if poses else None


def safe_gap(c):
    try:
        return target_gap(c)
    except (KeyError, TypeError):
        return None


def reading(episode, span, touch_hw, rest, lifted_m, moment):
    import exp2_funnel as fn
    rows = window(episode['steps'], *span)
    if not rows:
        return None
    mid = (span[0]+span[1])/2
    s_mid = nearest(rows, mid)
    in_hand = (fn.closed(s_mid) if RULE == 'amended' and moment in ('closed', 'mid_lift')
               else fn.holding(s_mid, rest, lifted_m))
    if not in_hand:
        return {'held': False}
    gap = float(np.median([fn.gap(s) for s in rows]))
    tg = safe_gap(pose_at(episode, mid))
    f = {k: float(np.nanmedian([float((s.get('box_contact') or {}).get(k, np.nan)) for s in rows]))
         for k in ('left_n', 'right_n', 'robot_other_n')}
    return {'held': True, 'wrist_gap_m': gap, 'target_gap_m': tg,
            'press_cmd_m': None if tg is None else (gap-tg)/2,
            'press_touch_m': None if touch_hw is None else touch_hw-gap/2,
            'force_left_n': f['left_n'], 'force_right_n': f['right_n'], 'force_n': (f['left_n']+f['right_n'])/2,
            'other_n': f['robot_other_n']}


def episode_row(run, tools, touch, model_only=True):
    from exp5_analysis import judge_run
    from kimodo_vla.agent.episode_log import load_episode
    from kimodo_vla.agent.judge import value
    import exp2_funnel as fn
    import p3e9_press
    run = Path(run)
    judged = judge_run(run, tools)
    episode = load_episode(run)
    steps, t = episode['steps'], tools['thresholds']
    rest, lifted_m = fn.rest_z(episode), value(t, 'lifted_height_m')
    seed = p3e9_press.episode_seed_of(run)
    touch_hw = touch.get(str(seed))
    row = {'run': run.name, 'seed': seed, 'touch_hw_m': touch_hw, 'success_cut': judged['cut']['success'],
           'success_tail': judged['tail']['success']}
    t_lift = next((s['time'] for s in steps if fn.holding(s, rest, lifted_m)), None)
    if RULE == 'amended' and t_lift is not None:
        t_close = next((s['time'] for s in steps if fn.closed(s)), None)
        first = None if t_close is None else next(
            (c for c in episode['commands'] if c['type'] == 'hand_pose' and executed(c) and c['time'] >= t_close-1e-9), None)
        t_lift = None if first is None else next(
            (s['time'] for s in steps if s['time'] >= first['time']-1e-9 and fn.holding(s, rest, lifted_m)), None)
    row['t_lift'] = t_lift
    if t_lift is None:
        row['status'] = 'no_lift'
        return row
    lift = lift_command(episode, t_lift)
    if lift is None:
        row['status'] = 'no_lift_command'
        return row
    src = fn.sources(episode).get(lift['index'], 'model')
    row['lift_index'], row['lift_source'] = lift['index'], src
    closed_at_start = fn.closed(nearest(steps, lift['time']))
    if model_only and src != 'model':
        row['status'] = 'reference_lift'
        return row
    if not closed_at_start:
        row['status'] = 'not_closed_at_lift'
        return row
    hold = fn.hold_end(episode, t, t_lift)
    if not hold['held_to_end'] and hold['after_lift_s'] < SLIP_S:
        row['group'] = 'dropped' if hold['how'] == 'box_low' else 'opened'
        if RULE == 'amended' and row['group'] == 'dropped' and hold['dz_after_1s_m'] >= LOW_DZ_M:
            row['group'] = 'low'
        row['dz_after_1s_m'] = hold['dz_after_1s_m']
    else:
        row['group'] = 'held'
    row['hold_end_after_lift_s'] = None if hold['held_to_end'] else hold['after_lift_s']
    row['status'] = 'read'
    t0, t1 = lift['time'], end_time(lift)
    spans = {'closed': (t0-.2, t0), 'mid_lift': ((t0+t1)/2-.1, (t0+t1)/2+.1), 'after_lift_1s': (t1+.9, t1+1.1)}
    row['lift_cmd'] = [t0, t1]
    row['moments'] = {m: reading(episode, spans[m], touch_hw, rest, lifted_m, m) for m in MOMENTS}
    return row


def cell(pattern, tools, touch, model_only=True):
    out = {}
    for run in sorted(p for p in RUNS.glob(pattern) if (p/'loop').is_dir()):
        m = EPISODE.search(run.name)
        if m:
            out[f'g{m[1]}r{m[2]}'] = episode_row(run, tools, touch, model_only)
    return out


# ---- bands and verdicts ------------------------------------------------------------------------
def held_values(rows, m, q):
    return [r['moments'][m][q] for r in rows if r.get('status') == 'read' and (r['moments'].get(m) or {}).get('held')
            and r['moments'][m].get(q) is not None]


def iqr(vals):
    return [float(np.percentile(vals, 25)), float(np.percentile(vals, 75))] if vals else None


def bands(band_cells):
    out = {}
    for m in MOMENTS:
        out[m] = {}
        for q in ('force_n', 'press_cmd_m'):
            tight = held_values(band_cells['orig'].values(), m, q)
            loose = [x for name in LOOSE for x in held_values(band_cells[name].values(), m, q)]
            out[m][q] = {'tight': iqr(tight), 'loose': iqr(loose), 'n_tight': len(tight), 'n_loose': len(loose)}
    return out


def inside(x, band):
    return band is not None and band[0] <= x <= band[1]


def verdict(group, rows, b):
    """README rule: the moment (after_lift_1s, else mid_lift when fewer than MIN_N still held), then per quantity."""
    if len(rows) < MIN_N:
        return {'moment': None, 'why': f'只有 {len(rows)} 个回合'}
    for m in ('after_lift_1s', 'mid_lift'):
        if len(held_values(rows, m, 'force_n')) >= MIN_N:
            break
    else:
        return {'moment': None, 'why': '抬起后 1 s 和抬起过程中都少于 3 个还拿着'}
    out = {'moment': m}
    for q in ('force_n', 'press_cmd_m'):
        vals = held_values(rows, m, q)
        if len(vals) < MIN_N:
            out[q] = ('说明不了', None, len(vals))
            continue
        med, tight, loose = float(np.median(vals)), b[m][q]['tight'], b[m][q]['loose']
        if group == 'dropped':
            a, c = inside(med, loose), inside(med, tight)
            word = '对得上' if a and not c else '对不上' if c and not a else '说明不了'
        else:
            if tight is not None and med >= tight[0]:
                word = '对得上'
            elif inside(med, loose):
                word = '对不上'
            else:
                word = '说明不了'
        out[q] = (word, med, len(vals))
    return out


# ---- tables ------------------------------------------------------------------------------------
def fmt(vals, scale=1., d=1):
    if not vals:
        return '—'
    return f'{scale*np.median(vals):.{d}f}（{scale*min(vals):.{d}f}–{scale*max(vals):.{d}f}）'


def group_table(name, v):
    rows = list(v.values())
    status = Counter(r['status'] for r in rows)
    groups = Counter(r.get('group') for r in rows if r['status'] == 'read')
    out = [f"**{name}**（{'修订读法' if RULE == 'amended' else '写定读法'}）：{len(rows)} 个回合；截断成功 {sum(r['success_cut'] for r in rows)}；没抬起 {status['no_lift']}；"
           f"抬起指令是参考的 {status['reference_lift']}；抬起指令开始时没两手合着 {status['not_closed_at_lift']}；"
           f"没找到抬起指令 {status['no_lift_command']}；进读数 {status['read']}（拿住 {groups['held']}、"
           f"2 s 内掉了 {groups['dropped']}、2 s 内张手 {groups['opened']}、抬得低 {groups['low']}）", '',
           '| 组 | 时刻 | 还拿着 / 已不在手里 | 每只手的力 N（两手平均） | 左 / 右 N | 对指令的压入 cm | 对贴面的压入 cm | 机器人其他部位 N |',
           '|---|---|---|---|---|---|---|---|']
    for g in GROUPS:
        sel = [r for r in rows if r.get('group') == g]
        if not sel:
            continue
        for m in MOMENTS:
            got = [r['moments'][m] for r in sel if r['moments'].get(m)]
            held = [x for x in got if x.get('held')]
            q = lambda k: [x[k] for x in held if x.get(k) is not None]
            out.append(f"| {GROUPS[g]}（{len(sel)}） | {NAMES[m]} | "
                       f"{len(held)} / {len(got)-len(held)} | {fmt(q('force_n'))} | "
                       f"{fmt(q('force_left_n'))} / {fmt(q('force_right_n'))} | {fmt(q('press_cmd_m'), 100)} | "
                       f"{fmt(q('press_touch_m'), 100)} | {fmt(q('other_n'))} |")
    return out+['']


def episode_table(name, v):
    out = ['| 格 | 回合 | 组 | 截断成功 | “拿着”结束（离抬起 s） | 时刻 | 力 左 / 右 N | 对指令 cm | 对贴面 cm | 其他部位 N |',
           '|---|---|---|---|---|---|---|---|---|---|']
    for k, r in v.items():
        if r['status'] != 'read':
            continue
        for m in MOMENTS:
            x = r['moments'].get(m)
            if x is None:
                cells = '没有这段日志 | | |'
            elif not x['held']:
                cells = '已不在手里 | | |'
            else:
                pc = '—' if x['press_cmd_m'] is None else f"{100*x['press_cmd_m']:.1f}"
                pt = '—' if x['press_touch_m'] is None else f"{100*x['press_touch_m']:.1f}"
                cells = f"{x['force_left_n']:.1f} / {x['force_right_n']:.1f} | {pc} | {pt} | {x['other_n']:.1f}"
            he = '—' if r['hold_end_after_lift_s'] is None else f"{r['hold_end_after_lift_s']:.2f}"
            out.append(f"| {name} | {k} | {GROUPS[r['group']]} | "
                       f"{'成' if r['success_cut'] else '败'} | {he} | {NAMES[m]} | {cells} |")
    return out+['']


def verdict_lines(cells, b):
    out = ['| 格 | 组（回合数） | 看的时刻 | 力：中位数 N（还拿着的回合数）→ 判断 | 对指令的压入：中位数 cm（回合数）→ 判断 |',
           '|---|---|---|---|---|']
    for name, v in cells.items():
        for g in ('held', 'dropped'):
            rows = [r for r in v.values() if r.get('group') == g]
            if not rows:
                continue
            res = verdict(g, rows, b)
            label = dict(held='拿住', dropped='掉了')[g]
            if res['moment'] is None:
                out.append(f"| {name} | {label}（{len(rows)}） | — | 说明不了（{res['why']}） | 说明不了 |")
                continue
            f, p = res['force_n'], res['press_cmd_m']
            fs = f'{f[1]:.1f}（{f[2]}）→ {f[0]}' if f[1] is not None else f'—（{f[2]}）→ {f[0]}'
            ps = f'{100*p[1]:.1f}（{p[2]}）→ {p[0]}' if p[1] is not None else f'—（{p[2]}）→ {p[0]}'
            out.append(f"| {name} | {label}（{len(rows)}） | {NAMES[res['moment']]} | {fs} | {ps} |")
    return out+['']


def band_lines(b):
    out = ['| 时刻 | 力 N：紧（原版） | 力 N：松（贴面 + 抬起退回贴面） | 对指令的压入 cm：紧 | 对指令的压入 cm：松 |', '|---|---|---|---|---|']
    for m in MOMENTS:
        f, p = b[m]['force_n'], b[m]['press_cmd_m']
        r = lambda x, s=1.: '—' if x is None else f'{s*x[0]:.1f}–{s*x[1]:.1f}'
        out.append(f"| {NAMES[m]} | {r(f['tight'])}（{f['n_tight']}） | {r(f['loose'])}（{f['n_loose']}） | "
                   f"{r(p['tight'], 100)}（{p['n_tight']}） | {r(p['loose'], 100)}（{p['n_loose']}） |")
    return out+['']


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--touch', required=True, help='touch table file name in the runs folder')
    p.add_argument('--band', nargs=2, action='append', default=[], metavar=('NAME', 'PATTERN'))
    p.add_argument('--bands', help='bands as printed (json) by a run with --band')
    p.add_argument('--cell', nargs=2, action='append', default=[], metavar=('NAME', 'PATTERN'))
    p.add_argument('--rule', choices=('written', 'amended'), default='written')
    p.add_argument('--out', type=Path)
    a = p.parse_args()
    global RULE
    RULE = a.rule
    touch = json.loads((RUNS/a.touch).read_text())
    tools = {}
    band_cells = {name: cell(pattern, tools, touch, model_only=False) for name, pattern in a.band}  # the reference's own lift
    b = bands(band_cells) if band_cells else json.loads(a.bands)
    cells = {name: cell(pattern, tools, touch) for name, pattern in a.cell}
    text = [f'RULE {RULE}', 'BANDS ' + json.dumps(b), ''] + band_lines(b)
    for name, v in {**band_cells, **cells}.items():
        text += group_table(name, v)
    text += verdict_lines(cells, b)
    for name, v in cells.items():
        text += episode_table(name, v)
    print('\n'.join(text))
    if a.out:
        a.out.write_text(json.dumps({'rule': RULE, 'bands': b, 'band_cells': band_cells, 'cells': cells}, indent=1, default=float))


if __name__ == '__main__':
    main()
