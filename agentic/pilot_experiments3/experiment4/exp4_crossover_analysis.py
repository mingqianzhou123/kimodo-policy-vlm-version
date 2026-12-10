"""Pilot batch 3, experiment 4: the readouts of the two crossover cells (rules in experiment4/README.md, written before
the formal run). No simulator, no model; the frozen judge and experiment 2's funnel are called, never changed.

    python agentic/pilot_experiments3/experiment4/exp4_crossover_analysis.py --cell P <folder> --cell Q <folder> \\
        [--cell 第1级 <l1cx folder> --cell 第2级 <l2cx folder>] --out <json outside the repository>

Each folder holds run folders ending in ``-g<d>r<dd>``. Steps 1 and 2 are compared through their committed per-episode
results (``COMMITTED``, experiment 5's README); when their folders are given, the frozen judge is run on them too and
any episode that differs from the committed table is printed (the tables are not changed), and the hand-over figures
are given for them as well.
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
for _p in (HERE.parents[2], HERE.parents[1]/'scripts', PILOTS2/'experiment4', PILOTS2/'experiment5',
           HERE.parents[0]/'experiment2'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import exp2_funnel as F  # noqa: E402
from exp4_analysis import mcnemar_exact, wilson  # noqa: E402

KEYS = [f'g{g}r{r:02d}' for g in range(3) for r in range(10)]
# Experiment 5's README, "Codex 第 1 级的读数" / "Codex 第 2 级的读数" (T2M-PLUS, code 7b19594, 2026-12-10):
# the episodes the frozen judge passes, cut at done and with the 6 s tail.
_L1_CUT = {'g1r02', 'g2r00', 'g2r04', 'g2r06'}
_L2 = set(KEYS)-{'g0r03', 'g0r05', 'g1r02'}
COMMITTED = {'第1级': {'cut': _L1_CUT, 'tail': _L1_CUT | {'g0r02', 'g1r06', 'g2r07'}},
             '第2级': {'cut': _L2, 'tail': _L2}}
COMPARISONS = [('P', '第1级', '只差靠近路径是谁的'), ('Q', '第1级', '只差接触后是谁的'),
               ('P', '第2级', '只差接触后是谁的'), ('Q', '第2级', '只差靠近路径是谁的'),
               # the added cell Q2 (README "附加格 Q2"; not one of the four main comparisons)
               ('Q2', 'Q', '只差交接时参考重新走位'), ('Q2', '第2级', '只差靠近路径是谁的（箱子被模型推过、参考重新走位）')]
GATE_PP, GATE_P = 25., .01
MOVED_M = .01

# experiment 2's naming of reference commands, extended to the two cells (README: drop timing labels only)
F.OWNED.update({'P': ('stance', 'approach'), 'Q': ('stance', 'hands', 'grip'),
                'Q2': ('stance', 'hands', 'grip', 'regrasp', 'reset')})
F.QUEUE_NAMES['grasp_after_close'] = ['合手', '往里压', '抬起', '往身体收', '后退']
F.QUEUE_NAMES['rewalk'] = ['重新走位']
F.QUEUE_NAMES['reset'] = ['两手复位到开局姿态']
F.QUEUE_NAMES['grasp_after_rewalk'] = ['靠近路径（重新走位后）']*3+['合手', '往里压', '抬起', '往身体收', '后退']


def lines(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def load(run):
    from kimodo_vla.agent.episode_log import load_episode
    episode = load_episode(run)
    episode['ladder'] = lines(Path(run)/'loop'/'ladder.jsonl')
    return episode


def handover_time(episode, name):
    """README "交接那一刻": the start of a command (the commands' clock, the same as the steps').
    P / 第2级: the model's first command (the open hands beside the box, the reference's approach done).
    Q / 第1级: the model's first closing hand command (Q: not executed; 第1级: executed)."""
    src = F.sources(episode)
    model = [c for c in episode['commands'] if src[c['index']] == 'model']
    if name in ('P', '第2级'):
        return model[0]['time'] if model else None
    # Q, Q2, 第1级
    closing = [c for c in model if F.is_hand(c, 'close')]
    return closing[0]['time'] if closing else None


BOX_HALF_M = .105     # P&PBox's box is 0.21 m on each side (the observation's size)
REASON = re.compile(r'"reason":\s*"([A-Za-z_]+)"')


def yaw_of(quat_wxyz):
    w, x, y, z = quat_wxyz
    return float(np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z)))


def wrists_vs_box(step):
    """README (added 2026-12-11 at 总控's request, before running): where each wrist is against the box. Of the box's
    two horizontal face normals, the one closest to the robot's left (from root_quat) is the box's 'left' direction.
    For each wrist: on the left / right of the box centre along it, how far out of that side face (cm; negative =
    inside the face plane), and its offset from the box centre along the robot's forward direction and in height."""
    b = F.box(step)
    if b is None:
        return None
    yaw = yaw_of(step['root_quat'])
    fwd, left = np.array([np.cos(yaw), np.sin(yaw)]), np.array([-np.sin(yaw), np.cos(yaw)])
    by = np.radians(b['yaw_deg'])
    axes = [np.array([np.cos(by), np.sin(by)]), np.array([-np.sin(by), np.cos(by)])]
    a = max(axes, key=lambda v: abs(float(v@left)))
    a = a if a@left > 0 else -a
    c = np.asarray(b['position'])
    out = {}
    for i, k in enumerate(('left', 'right')):
        w = np.asarray(step['wrist_pos'][i])
        d = float((w[:2]-c[:2])@a)
        out[k] = {'side': 'left' if d > 0 else 'right', 'out_of_face_m': abs(d)-BOX_HALF_M,
                  'forward_m': float((w[:2]-c[:2])@fwd), 'up_m': float(w[2]-c[2])}
    out['each_on_its_side'] = out['left']['side'] == 'left' and out['right']['side'] == 'right'
    return out


def refusal_reason(c):
    error = (c.get('end') or {}).get('error') or ''
    m = REASON.search(error)
    return m[1] if m else error[:60]


def reference_after(episode, t):
    """Q: the reference's commands from the hand-over on that the planner refused, and their reasons; and whether
    the ladder logged that the reference stopped."""
    src = F.sources(episode)
    refused = [c for c in episode['commands'] if src[c['index']] == 'reference' and c['time'] >= t-1e-9 and F.refused(c)]
    stopped = any(e.get('event', '').startswith('reference stopped') for e in episode.get('ladder') or [])
    return {'refused': len(refused), 'reasons': [f"{c['type']}:{refusal_reason(c)}" for c in refused],
            'refused_hand_pose': sum(c['type'] == 'hand_pose' for c in refused), 'stopped': stopped}


def model_moves_before_close(episode, t):
    """P: the model's executed hand_pose commands between the hand-over and its first closing hand command, and how
    far the wrists moved in that time (the larger of the two, m). Without a close: up to the end of the log."""
    src = F.sources(episode)
    model = [c for c in episode['commands'] if src[c['index']] == 'model' and c['time'] >= t-1e-9]
    close = next((c for c in model if F.is_hand(c, 'close')), None)
    t1 = close['time'] if close else episode['steps'][-1]['time']
    moves = [c for c in model if c['type'] == 'hand_pose' and c['time'] < t1-1e-9 and not F.refused(c)]
    a, b = F.step_at(episode['steps'], t), F.step_at(episode['steps'], t1)
    moved = max(float(np.linalg.norm(np.subtract(a['wrist_pos'][i], b['wrist_pos'][i]))) for i in (0, 1))
    return {'hand_poses': len(moves), 'wrists_moved_m': moved, 'closed': close is not None}


def handover(run, name):
    episode = load(run)
    t = handover_time(episode, name)
    out = {'time': t, 'never_closed': None, 'ending': F.ending(episode.get('summary'))}
    if name in ('Q', 'Q2'):
        out['never_closed'] = t is None
    if t is None:
        return out
    steps = episode['steps']
    s, s0 = F.step_at(steps, t), steps[0]
    b, b0 = F.box(s), F.box(s0)
    left, right = F.forces(s)
    out.update({'gap_m': F.gap(s), 'left_n': left, 'right_n': right,
                'box_moved_m': float(np.linalg.norm(np.subtract(b['position'], b0['position']))) if b and b0 else None,
                'wrists_vs_box': wrists_vs_box(s)})
    if name in ('Q', 'Q2'):
        out['reference_after'] = reference_after(episode, t)
    if name == 'Q2':
        walks = [e for e in episode.get('ladder') or [] if e.get('event') == 're-walk done']
        out['rewalk_commands'] = walks[0]['walks'] if walks else None
        out['rewalk_pelvis_m'] = walks[0].get('pelvis_moved_m') if walks else None
        # second version (README "Q2 第二版"): the reset of both wrists to their start pose, done or refused
        reset = next((e for e in episode.get('ladder') or [] if e.get('event') in ('reset done', 'reset refused')), None)
        out['reset'] = None if reset is None else {
            'refused': reset['event'] == 'reset refused', 'wrist_off_m': reset.get('wrist_off_m'),
            'reason': (lambda m: m[1] if m else str(reset.get('error') or '')[:60])(REASON.search(str(reset.get('error') or '')))}
    if name == 'P':
        out['before_close'] = model_moves_before_close(episode, t)
    return out


def cell(folder, name, t, tools):
    rows = F.cell(folder, t, tools)
    for run in sorted(p for p in Path(folder).iterdir() if (p/'loop').is_dir()):
        m = F.EPISODE.search(run.name)
        if m:
            rows[f'g{m[1]}r{m[2]}']['handover'] = handover(run, name)
    return rows


def successes(cells, name, reading):
    """Steps 1 and 2: always the committed tables (their folders, when given, are only checked against them)."""
    if name in COMMITTED:
        return COMMITTED[name][reading]
    return {k for k, r in cells[name].items() if r['frozen'][reading]['success']}


def judged(cells, name, reading):
    return {k for k, r in cells[name].items() if r['frozen'][reading]['success']}


def pct(k, n):
    lo, hi = wilson(k, n)
    return f'{k}/{n}（{100*k/n:.1f}%，{100*lo:.1f}%–{100*hi:.1f}%）'


def main_table(cells):
    out = ['| 格 | 靠近路径（接触前） | 合手以后（接触后） | 截在宣布完成处（主读数） | 带 6 s 空跑 | 数据 |', '|---|---|---|---|---|---|']
    who = {'第1级': ('模型', '模型'), 'P': ('参考', '模型'), 'Q': ('模型', '参考'), '第2级': ('参考', '参考'),
           'Q2': ('模型（交接时参考重新走位）', '参考')}
    for name in ('第1级', 'P', 'Q', '第2级', 'Q2'):
        if name in COMMITTED:
            n, data = 30, '实验 5 已提交的逐回合表（12-10，T2M-PLUS）'
        elif name in cells:
            n, data = len(cells[name]), f'这次（{len(cells[name])} 个回合）'
        else:
            continue
        cut, tail = successes(cells, name, 'cut'), successes(cells, name, 'tail')
        out.append(f'| {name} | {who[name][0]} | {who[name][1]} | {pct(len(cut), n)} | {pct(len(tail), n)} | {data} |')
    return out+['']


def compare_table(cells):
    out = ['| 比较 | 差在哪 | 读法 | 成功数 | 差（百分点） | 只前者成功 | 只后者成功 | 精确 McNemar p（双侧） | 过门槛（≥ 25 个百分点且 p < 0.01） |',
           '|---|---|---|---|---|---|---|---|---|']
    result = {}
    for a, b, what in COMPARISONS:
        if a not in cells or (b not in cells and b not in COMMITTED):
            continue
        keys = sorted(cells[a])
        for reading, title in (('cut', '截在宣布完成处（主）'), ('tail', '带 6 s 空跑（并列）')):
            sa = successes(cells, a, reading) & set(keys)
            sb = successes(cells, b, reading) & set(keys)
            only_a, only_b = sorted(sa-sb), sorted(sb-sa)
            p = mcnemar_exact(len(only_a), len(only_b))
            diff = 100*(len(sa)-len(sb))/len(keys)
            passed = abs(diff) >= GATE_PP and p < GATE_P
            result[(a, b, reading)] = {'diff_pp': diff, 'p': p, 'passed': passed, 'only_a': only_a, 'only_b': only_b}
            out.append(f"| {a} 对 {b} | {what} | {title} | {len(sa)} 对 {len(sb)} | {diff:+.1f} | {len(only_a)}"
                       f"{'（'+'、'.join(only_a)+'）' if 0 < len(only_a) <= 6 else ''} | {len(only_b)}"
                       f"{'（'+'、'.join(only_b)+'）' if 0 < len(only_b) <= 6 else ''} | {p:.3g} | {'是' if passed else '否'} |")
    return out+[''], result


def verdict(result, which):
    """README "读法" (written before the run): which segment's hand-over recovers more, from the gate only."""
    g = lambda a, b: result.get((a, b, which), {}).get('passed')
    up = lambda a, b: result.get((a, b, which), {}).get('diff_pp', 0) > 0
    p1, q1 = g('P', '第1级') and up('P', '第1级'), g('Q', '第1级') and up('Q', '第1级')
    p2, q2 = g('P', '第2级') and not up('P', '第2级'), g('Q', '第2级') and not up('Q', '第2级')
    if None in (g('P', '第1级'), g('Q', '第1级'), g('P', '第2级'), g('Q', '第2级')):
        return '两格没齐，不读。'
    if q1 and not p1:
        text = '接触后交给参考的回升过了门槛，接触前交给参考的没过：回升主要在接触后。'
    elif p1 and not q1:
        text = '接触前交给参考的回升过了门槛，接触后交给参考的没过：回升主要在接触前。'
    elif p1 and q1:
        text = '两段交给参考各自都有过门槛的回升：两段都有份（大小只看成功数，不再检验两者谁大）。'
    elif p2 and q2:
        text = '两段单独交给参考都没测出回升，而两格都比第 2 级低且过门槛：单独哪一段都不够，要两段都交给参考才回升。'
    else:
        text = '说明不了：单独交出哪一段都没测出过门槛的回升，也不是两格都比第 2 级低。'
    rest = []
    for a in ('P', 'Q'):
        if (a == 'P' and p1) or (a == 'Q' and q1):
            rest.append(f"{a} 对第 2 级{'也过了门槛（还差一截）' if g(a, '第2级') else '没测出差别（不写“和第 2 级一样”）'}")
    return text.rstrip('。')+('；'+'；'.join(rest) if rest else '')+'。'


def verdict_q2(result, which):
    """README "附加格 Q2" (written before running): Q2 against Q and against step 2, from the gate only."""
    a, b = result.get(('Q2', 'Q', which)), result.get(('Q2', '第2级', which))
    if a is None or b is None:
        return 'Q 或 Q2 没跑齐，不读。'
    first = ('重新走位补回了过门槛的一截（Q2 高于 Q）' if a['passed'] and a['diff_pp'] > 0 else
             'Q2 低于 Q 且过门槛（重新走位反而更差）' if a['passed'] else 'Q2 和 Q 之间没测出差别（说明不了重新走位有没有用）')
    second = ('Q2 仍比第 2 级低且过门槛：箱子被模型推过以后，重新走位也补不回全部' if b['passed'] and b['diff_pp'] < 0 else
              'Q2 和第 2 级之间没测出差别（不写“一样”）' if not b['passed'] else 'Q2 高于第 2 级且过门槛')
    return f'{first}；{second}。'


def fmt(x, d):
    return '—' if x is None else f'{x:.{d}f}'


def handover_table(cells):
    out = ['| 格 | 有交接的回合 | 两手腕间距 m，中位（范围） | 左手力 N，中位（范围） | 右手力 N，中位（范围） '
           '| 箱子离开局位置 cm，中位（范围） | 箱子已被碰动 > 1 cm | 模型一直没合手 |', '|---|---|---|---|---|---|---|---|']
    for name, rows in cells.items():
        hs = [r['handover'] for r in rows.values() if r['handover'].get('gap_m') is not None]
        med = lambda key, s=1.: '—' if not hs else (f"{s*np.median([h[key] for h in hs]):.{3 if s == 1. and key == 'gap_m' else 1}f}"
                                                   f"（{s*min(h[key] for h in hs):.{3 if s == 1. and key == 'gap_m' else 1}f}–"
                                                   f"{s*max(h[key] for h in hs):.{3 if s == 1. and key == 'gap_m' else 1}f}）")
        moved = sum(1 for h in hs if (h['box_moved_m'] or 0) > MOVED_M)
        never = [k for k, r in rows.items() if r['handover'].get('never_closed')]
        never_text = '—' if name not in ('Q', 'Q2') else f"{len(never)}" + (f"（{'、'.join(never)}）" if never else '')
        out.append(f"| {name} | {len(hs)}/{len(rows)} | {med('gap_m')} | {med('left_n')} | {med('right_n')} "
                   f"| {med('box_moved_m', 100.)} | {moved} | {never_text} |")
    return out+['']


def wrist_table(cells):
    """Where the wrists are against the box at the hand-over (README, added before running)."""
    out = ['| 格 | 两只手各在箱子自己那一侧 | 左手腕出侧面 cm，中位（范围） | 右手腕出侧面 cm，中位（范围） '
           '| 左 / 右手腕在箱子中心前方 cm，中位 | 左 / 右手腕比箱子中心高 cm，中位 |', '|---|---|---|---|---|---|']
    for name, rows in cells.items():
        ws = [r['handover']['wrists_vs_box'] for r in rows.values() if (r['handover'] or {}).get('wrists_vs_box')]
        if not ws:
            continue
        rng = lambda v: f"{100*np.median(v):.1f}（{100*min(v):.1f}–{100*max(v):.1f}）"
        med = lambda key: ' / '.join(f"{100*np.median([w[k][key] for w in ws]):.1f}" for k in ('left', 'right'))
        out.append(f"| {name} | {sum(w['each_on_its_side'] for w in ws)}/{len(ws)} "
                   f"| {rng([w['left']['out_of_face_m'] for w in ws])} | {rng([w['right']['out_of_face_m'] for w in ws])} "
                   f"| {med('forward_m')} | {med('up_m')} |")
    return out+['']


def q_after_table(cells, name='Q'):
    """Q (and Q2): the reference's refused commands after the hand-over, apart from 'closed but not held' (README)."""
    rows = cells.get(name)
    if not rows:
        return []
    closed = {k: r for k, r in rows.items() if not r['handover'].get('never_closed') and r['handover'].get('reference_after')}
    refused = {k: r for k, r in closed.items() if r['handover']['reference_after']['refused_hand_pose']}
    clean = {k: r for k, r in closed.items() if k not in refused}
    not_held = [k for k, r in clean.items() if r['cumulative']['closed'] is True and r['cumulative']['held_2s'] is not True]
    reasons = Counter(x for r in closed.values() for x in r['handover']['reference_after']['reasons'])
    stopped = [k for k, r in closed.items() if r['handover']['reference_after']['stopped']]
    # the refusal that stopped the reference (its first refused hand_pose), split as 总控 asked: the hand cannot reach
    # (HAND_REACH_LIMIT) or the arm cannot hold the pose (HAND_POSE_UNREACHABLE), others apart
    first = {k: next((x.split(':', 1)[1] for x in closed[k]['handover']['reference_after']['reasons']
                      if x.startswith('hand_pose:')), None) for k in stopped}
    split = Counter('够不着' if v == 'HAND_REACH_LIMIT' else '姿态保持不住' if v == 'HAND_POSE_UNREACHABLE'
                    else f'其他（{v}）' for v in first.values())
    out = [f"- 模型合过手（交接了）的回合：{len(closed)}/{len(rows)}；没合手：{len(rows)-len(closed)}。",
           f"- 交接以后参考的伸手被规划器拒收过的回合：{len(refused)}（{'、'.join(sorted(refused)) or '无'}）；参考因此停下的回合：{len(stopped)}。",
           f"- 拒收理由（指令类型:理由，次数）：{'；'.join(f'{k} ×{v}' for k, v in reasons.most_common()) or '无'}。",
           f"- 参考停下的回合按停下那一条伸手的理由：手够不着（HAND_REACH_LIMIT）{split['够不着']}、"
           f"姿态保持不住（HAND_POSE_UNREACHABLE）{split['姿态保持不住']}"
           + ''.join(f"、{k} {v}" for k, v in split.items() if k.startswith('其他')) + "。",
           f"- 没有拒收、两手合上了、却没拿住 2 s 的回合（“夹上了但没拿住”）：{len(not_held)}（{'、'.join(not_held) or '无'}）。", '']
    return out


def p_before_table(cells):
    """P: did the model move the hands the reference had placed before its first close (README)."""
    rows = cells.get('P')
    if not rows:
        return []
    bs = {k: r['handover']['before_close'] for k, r in rows.items() if (r['handover'] or {}).get('before_close')}
    moved = {k: b for k, b in bs.items() if b['hand_poses']}
    w = [b['wrists_moved_m'] for b in bs.values()]
    names = '、'.join(f"{k} {b['hand_poses']} 条" for k, b in sorted(moved.items())) or '无'
    never = sum(not b['closed'] for b in bs.values())
    return [f"- 交接以后、第一条合手之前模型发过伸手（执行了的）的回合：{len(moved)}/{len(bs)}（{names}）；从没合手的：{never}。",
            f"- 这段时间两只手腕里挪得多的那只挪了多少 cm：中位 {100*np.median(w):.1f}（{100*min(w):.1f}–{100*max(w):.1f}）；"
            f"超过 5 cm 的回合 {sum(x > .05 for x in w)}。" if w else '- 没有交接的回合。', '']


def episode_table(cells):
    names = [n for n in ('第1级', 'P', 'Q', 'Q2', '第2级') if n in cells or n in COMMITTED]
    head = ' | '.join(f'{n} 截断 / 空跑' for n in names)
    out = [f'| 回合 | {head} | P 交接：间距 m / 左 N / 右 N / 箱子移动 cm | Q 交接：同左 |', '|---'*(len(names)+3)+'|']
    for k in KEYS:
        cols = []
        for n in names:
            if n in cells and k not in cells[n]:
                cols.append('—')
                continue
            c, t = k in successes(cells, n, 'cut'), k in successes(cells, n, 'tail')
            cols.append(f"{'成' if c else '·'} / {'成' if t else '·'}")
        hv = []
        for n in ('P', 'Q'):
            h = (cells.get(n, {}).get(k) or {}).get('handover') or {}
            hv.append('没合手' if h.get('never_closed') else '—' if h.get('gap_m') is None else
                      f"{h['gap_m']:.3f} / {h['left_n']:.1f} / {h['right_n']:.1f} / {100*h['box_moved_m']:.1f}")
        out.append(f"| {k} | {' | '.join(cols)} | {hv[0]} | {hv[1]} |")
    return out+['']


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--cell', nargs=2, action='append', metavar=('NAME', 'FOLDER'), required=True)
    p.add_argument('--drops', action='append', default=[])
    p.add_argument('--out', type=Path)
    a = p.parse_args()
    t, tools = F.thresholds(), {}
    cells = {name: cell(folder, name, t, tools) for name, folder in a.cell}
    text = []
    for name in ('第1级', '第2级'):
        if name in cells:
            for reading in ('cut', 'tail'):
                got = judged(cells, name, reading)
                if got != COMMITTED[name][reading]:
                    text.append(f'**{name} {reading} 重判和已提交的表不一致**：只重判成功 {sorted(got-COMMITTED[name][reading])}，'
                                f'只表里成功 {sorted(COMMITTED[name][reading]-got)}（比较用已提交的表）')
    text += ['### 2×2 成功（冻结的判定程序）', ''] + main_table(cells)
    cmp_cells = {k: v for k, v in cells.items() if k in ('P', 'Q', 'Q2')}
    table, result = compare_table(cmp_cells)
    text += ['### 四条配对比较（30 个配对回合）', ''] + table
    text += ['### 读法（按开跑前写定的规则机械生成）', '', f"- 截在宣布完成处（主）：{verdict(result, 'cut')}",
             f"- 带 6 s 空跑（并列）：{verdict(result, 'tail')}",
             f"- 附加格 Q2，截在宣布完成处：{verdict_q2(result, 'cut')}",
             f"- 附加格 Q2，带 6 s 空跑：{verdict_q2(result, 'tail')}", '']
    text += ['### 交接那一刻', ''] + handover_table(cells)
    text += ['### 交接那一刻：两手腕相对箱子', ''] + wrist_table(cells)
    text += ['### Q：参考接手以后被拒收的指令', ''] + q_after_table(cells)
    if 'Q2' in cells:
        handed = {k: r['handover'] for k, r in cells['Q2'].items() if r['handover'].get('time') is not None}
        walked = {k: h.get('rewalk_commands') for k, h in handed.items()}
        moved = {k: h.get('rewalk_pelvis_m') or 0. for k, h in handed.items()}
        listed = '、'.join(f"{k} {v} 条 / {100*moved[k]:.0f} cm" for k, v in sorted(walked.items()) if v) or '无'
        text += ['### Q2：重新走位和参考接手以后被拒收的指令', '',
                 f"- 交接以后参考重新走了位（发过走或转）的回合：{sum(bool(v) for v in walked.values())}/{len(walked)}；"
                 f"站位在容差内、没走的：{sum(v == 0 for v in walked.values())}；"
                 f"走了位的回合（走/转指令条数 / 骨盆移动）：{listed}。"]
        resets = {k: h.get('reset') for k, h in handed.items()}
        refused = sorted(k for k, v in resets.items() if v and v['refused'])
        offs = [max(v['wrist_off_m'].values()) for v in resets.values() if v and not v['refused'] and v.get('wrist_off_m')]
        why = '、'.join(f"{k} {resets[k]['reason']}" for k in refused) or '无'
        text += [f"- 两手复位（第二版）：执行了 {sum(1 for v in resets.values() if v and not v['refused'])}、"
                 f"被拒 {len(refused)}（{why}）、"
                 f"没有复位记录 {sum(v is None for v in resets.values())}；复位后两手腕里离开局位姿较远的那只：中位 "
                 f"{fmt(100*float(np.median(offs)), 1) if offs else '—'} cm（{len(offs)} 个回合）。"] + q_after_table(cells, 'Q2')
    text += ['### P：模型合手之前有没有挪开参考摆好的手', ''] + p_before_table(cells)
    text += ['### 漏斗（累积通过数）', ''] + F.funnel_table(cells)
    text += ['### 结束方式和观察时间', ''] + F.ending_table(cells)
    for name in a.drops:
        text += [f'### 掉落时机：{name}', ''] + F.drop_table(cells, name)
    text += ['### 每回合一行', ''] + episode_table(cells)
    text += ['### 每回合停在哪一关', ''] + F.episode_table(cells)
    print('\n'.join(text))
    if a.out:
        a.out.write_text(json.dumps({'cells': cells, 'comparisons': {' '.join(k): v for k, v in result.items()}},
                                    indent=1, default=str, ensure_ascii=False))


if __name__ == '__main__':
    main()
