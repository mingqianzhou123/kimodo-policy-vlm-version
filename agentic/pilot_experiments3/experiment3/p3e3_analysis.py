"""Third pilot batch, experiment 3: the readings (rules in experiment3/README.md), with experiment 3's frozen judge on the
whole log; nothing is written into the run folders.

    python agentic/pilot_experiments3/experiment3/p3e3_analysis.py \\
        --cell off0 'p3e3eval-pp_box-p3e3_off0-<tag>-g*r*' --cell off2 'p3e3eval-pp_box-p3e3_off2-<tag>-g*r*' \\
        --cell off5 'p3e3eval-pp_box-p3e3_off5-<tag>-g*r*' --out <json outside the repository>

Per episode: success (frozen judge, whole log; the reading under which the reference alone was 29/30 on these 30),
Arena's verdict, lifted / reached placement (experiment 5's staged readout), the judge's link and phase for a failure,
planner refusals, commands, the first moment Arena judged success, the offset the reference was given, and how far the
box moved horizontally before the hands first closed on it (the first reach). Every cell is compared with ``off0`` on
the episodes they share (exact McNemar; threshold >= 25 percentage points and p < 0.01).
"""
import argparse
import json
import math
from pathlib import Path
import re
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PILOTS2 = HERE.parents[1]/'pilot_experiments2'
for _p in (HERE.parents[1]/'scripts', PILOTS2/'experiment4', PILOTS2/'experiment5', PILOTS2/'experiment3'):
    sys.path.insert(0, str(_p))
from paths import AGENTIC, REPO, RUNS  # noqa: E402
sys.path.insert(0, str(REPO))
from exp4_analysis import mcnemar_exact, pct, usage, wilson  # noqa: E402
from exp5_analysis import staged  # noqa: E402

EPISODE = re.compile(r'-g(\d)r(\d\d)$')
OLD_TABLE = PILOTS2/'experiment3'/'README.md'


def lines(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()] if Path(path).exists() else []


def box_xy(objects):
    b = next((o for o in objects or [] if o['name'] == 'box'), None)
    return None if b is None else np.asarray(b['position'][:2], float)


def first_close_time(commands):
    """Start time of the first command that closes both hands, or None."""
    for c in commands:
        if c.get('kind') == 'start' and (c.get('command') or {}).get('type') == 'hand':
            cmd = c['command']
            if cmd.get('left') == 'close' and cmd.get('right') == 'close':
                return c['time']
    return None


def first_reach_moved(steps, commands):
    """(largest horizontal displacement of the box from the first logged step until the hands first close, closed?)"""
    t = first_close_time(commands)
    start = next((box_xy(s.get('objects')) for s in steps if box_xy(s.get('objects')) is not None), None)
    if start is None:
        return None, t is not None
    moved = [float(np.linalg.norm(box_xy(s['objects'])-start)) for s in steps
             if (t is None or s['time'] <= t+1e-9) and box_xy(s.get('objects')) is not None]
    return (max(moved) if moved else 0.), t is not None


def yaw_deg(quat_wxyz):
    w, x, y, z = quat_wxyz
    return math.degrees(math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z)))


def fold90(deg):
    """Angle between a line at ``deg`` and the nearer of a box's two face directions, in [0, 45]."""
    d = deg % 90.
    return min(d, 90.-d)


def box_vs_heading(steps, commands):
    """How far the box's faces are turned from the robot's heading (deg, 0-45): at the first logged step (the layout),
    and at the start of the first command closing both hands (the grasp; None if the hands never closed). The hands'
    line is square to the heading, so 0 means the palms face two sides of the box and 45 means they meet its edges."""
    def at(s):
        box = next((o for o in s.get('objects') or [] if o['name'] == 'box'), None)
        if box is None or s.get('root_quat') is None:
            return None
        b = box['yaw_deg'] if box.get('yaw_deg') is not None else yaw_deg(box['quat_wxyz'])
        return fold90(b-yaw_deg(s['root_quat']))
    start = next((a for a in map(at, steps) if a is not None), None)
    t = first_close_time(commands)
    before = [s for s in steps if t is not None and s['time'] <= t+1e-9]
    return start, (at(before[-1]) if before else None)


def arena_first(steps, start_time):
    t = next((s['time'] for s in steps if s.get('arena_success')), None)
    return None if t is None else round(t-(start_time or 0.), 3)


def judge_run(run, tools):
    from kimodo_vla.agent.episode_log import load_episode
    from kimodo_vla.agent.judge import judge, value
    if not tools:
        from kimodo_vla.core.types import G1_JOINT_NAMES
        from kimodo_vla.oracle.geometry import XmlFK
        thresholds = json.loads((PILOTS2/'experiment3'/'exp3_thresholds.json').read_text())
        tools.update({'thresholds': thresholds, 'grasp': json.loads((AGENTIC/'configs'/'grasp-loop.json').read_text()),
                      'fk': XmlFK(REPO/'kimodo_vla/skeleton/assets/g1skel34/xml/g1.xml', G1_JOINT_NAMES),
                      'lifted_m': value(thresholds, 'lifted_height_m')})
    run = Path(run)
    episode = load_episode(run)
    v = judge(episode, tools['thresholds'], fk=tools['fk'], grasp_config=tools['grasp'])
    lifted, reached = staged(episode, tools['lifted_m'])
    commands = lines(run/'loop'/'commands.jsonl')
    moved, closed = first_reach_moved(episode['steps'], commands)
    turned_start, turned_close = box_vs_heading(episode['steps'], commands)
    meta = json.loads((run/'loop'/'meta.json').read_text()) if (run/'loop'/'meta.json').exists() else {}
    offset = json.loads((run/'loop'/'p3e3_offset.json').read_text()) if (run/'loop'/'p3e3_offset.json').exists() else None
    refused = [{'index': c['index'], 'type': c['type'], 'time': c['time'], 'error': str(c.get('error', ''))[:200]}
               for c in commands if c['kind'] == 'end' and c.get('status') == 'planner_refused']
    u = usage(run)
    return {'run': run.name, 'success': bool(v['success']), 'arena_success': bool(v.get('arena_success')),
            'lifted': bool(lifted), 'reached_placement': bool(reached),
            'link': 'success' if v['success'] else str(v['link']), 'phase': v.get('phase'), 'reason': v.get('reason'),
            'planner_refused': len(refused), 'refused': refused, 'commands': u['commands'], 'end_reason': u['end_reason'],
            'arena_first_success_s': arena_first(episode['steps'], meta.get('start_time')),
            'arena_first_success_sim_s': next((s['time'] for s in episode['steps'] if s.get('arena_success')), None),
            'first_reach_box_moved_m': moved, 'closed_on_box': closed,
            'box_vs_heading_start_deg': turned_start, 'box_vs_heading_close_deg': turned_close, 'offset': offset}


def judge_cell(pattern):
    tools, out = {}, {}
    for run in sorted(p for p in RUNS.glob(pattern) if (p/'loop').is_dir()):
        m = EPISODE.search(run.name)
        if m:
            out[f'g{m[1]}r{m[2]}'] = judge_run(run, tools)
    return out


def old_times():
    """Experiment 3's second measurement (ev2heft): Arena's first success per episode, from its record's table."""
    out = {}
    for line in OLD_TABLE.read_text().splitlines():
        m = re.match(r'\| (g\dr\d\d) \| [^|]+\| [^|]+\| (\d+\.\d) s（', line)
        if m:
            out[m[1]] = float(m[2])
    return out


def tables(cells, keys):
    n = len(keys)
    rows = ['| 条件 | 成功（冻结判定） | 95% Wilson | Arena | 拿起 | 进入放置 | 规划器拒收（条 / 回合） | 第一次伸手后箱子动 > 1 cm | 指令合计 |',
            '|---|---|---|---|---|---|---|---|---|']
    for name, v in cells.items():
        t = lambda f: sum(bool(v[k][f]) for k in keys)
        lo, hi = wilson(t('success'), n)
        rows.append(f"| {name} | {t('success')}/{n} | {100*lo:.1f}%–{100*hi:.1f}% | {t('arena_success')}/{n} | {t('lifted')}/{n} | "
                    f"{t('reached_placement')}/{n} | {sum(v[k]['planner_refused'] for k in keys)} / "
                    f"{sum(v[k]['planner_refused'] > 0 for k in keys)} | "
                    f"{sum((v[k]['first_reach_box_moved_m'] or 0) > .01 for k in keys)}/{n} | {sum(v[k]['commands'] for k in keys)} |")
    rows += ['', '| 条件 | 对 off0 | 成功率差 | 只在前者成功 | 只在 off0 成功 | 精确 McNemar p（双侧） | 过门槛（≥ 25 个百分点且 p < 0.01） |',
             '|---|---|---|---|---|---|---|']
    if 'off0' in cells:
        for name, v in cells.items():
            if name == 'off0':
                continue
            up = sum(v[k]['success'] and not cells['off0'][k]['success'] for k in keys)
            down = sum(cells['off0'][k]['success'] and not v[k]['success'] for k in keys)
            diff = 100*(up-down)/n
            p = mcnemar_exact(up, down)
            rows.append(f'| {name} | off0 | {diff:+.1f} 个百分点 | {up} | {down} | {p:.3g} | {"是" if abs(diff) >= 25 and p < .01 else "否"} |')
    rows += ['', '| 条件 | 失败归到哪一环（冻结判定，环: 个数） |', '|---|---|']
    for name, v in cells.items():
        links = {}
        for k in keys:
            if not v[k]['success']:
                key = f"{v[k]['link']}（{v[k]['phase']}）"
                links[key] = links.get(key, 0)+1
        rows.append(f"| {name} | {'；'.join(f'{a}: {b}' for a, b in sorted(links.items())) or '无'} |")
    return rows+['']


def per_episode(cells, keys):
    old = old_times()
    names = list(cells)
    head = ('| 回合 | 开局箱子侧面和机器人朝向差 ° | '
            + ' | '.join(f'{n} 成败 / 环 / Arena 首次成功 s / 伸手前箱动 cm / 拒收 / 合手时箱子侧面和朝向差 °' for n in names)
            + ' | 旧记录 Arena 首次成功 s |')
    rows = [head, '|' + '---|'*(len(names)+3)]
    fmt = lambda x, f: '—' if x is None else format(x, f)
    for k in keys:
        cols = []
        for n in names:
            e = cells[n][k]
            # simulator clock (not from the loop's start, 1.45 s later): the clock of experiment 3's per-episode table
            moved, first = e['first_reach_box_moved_m'], e['arena_first_success_sim_s']
            cols.append(f"{'成' if e['success'] else '败'} / {'' if e['success'] else e['link']} / "
                        f"{'—' if first is None else f'{first:.1f}'} / "
                        f"{'—' if moved is None else f'{100*moved:.1f}'} / {e['planner_refused']} / "
                        f"{fmt(e.get('box_vs_heading_close_deg'), '.1f')}")
        start = cells[names[0]][k].get('box_vs_heading_start_deg')
        rows.append(f"| {k} | {fmt(start, '.1f')} | " + ' | '.join(cols) + f" | {old.get(k, '—')} |")
    return rows+['']


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--cell', nargs=2, action='append', metavar=('NAME', 'PATTERN'), required=True)
    p.add_argument('--out', type=Path)
    a = p.parse_args()
    cells = {name: judge_cell(pattern) for name, pattern in a.cell}
    keys = sorted(set.intersection(*(set(v) for v in cells.values())))
    for name, v in cells.items():
        print(f'{name}: {len(v)} episodes' + (f' (only {len(keys)} shared)' if len(v) != len(keys) else ''))
    print('\n'.join(tables(cells, keys)))
    print('\n'.join(per_episode(cells, keys)))
    if a.out:
        a.out.write_text(json.dumps(cells, indent=1))


if __name__ == '__main__':
    main()
