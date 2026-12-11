"""Experiment 5's tables (rules in experiment5/README.md), judged with experiment 3's frozen judge; nothing is written
into the run folders.

    python agentic/pilot_experiments2/experiment5/exp5_analysis.py \\
        --cell step0 'exp3eval-pp_box-qwen38_27b-e1q27-g*r*' --cell step1 'exp4eval-pp_box-ladder1_q27-f1-*' \\
        --cell step2 'exp4eval-pp_box-ladder2_q27-f2-*' --cell step2rep 'exp5eval-pp_box-ladder2_q27-<tag>-*' \\
        --cell tool1 'exp5eval-pp_box-tool_q27-<tag1>-*' --cell tool2 'exp5eval-pp_box-tool_q27-<tag2>-*' \\
        --cell reverse 'exp5eval-pp_box-reverse_q27-<tag>-*' --cell step5 'exp3eval-pp_box-scripted_hitch_main2-ev2heft-g*r*' \\
        --out <json outside the repository>
    python agentic/pilot_experiments2/experiment5/exp5_analysis.py --tool-check 'exp5dev-pp_box-tool_check-<tag>-*'

Every cell is read on the episodes all cells share (the fixed 30). Two readings of success per episode:
``cut`` (the log up to the moment the model said done, as an episode without the 6 s tail would have it; Arena's flag
from the steps up to then) and ``tail`` (the whole log). Old cells end at done, so for them both are the same. The main
comparisons use ``cut`` (README); ``tail`` is printed beside them. Staged readouts per episode: lifted (both hands
closed and the box lifted_height_m above where it started), reached placement (since such a lift, hands not opened,
the box centre over the target layer's region), success (the judge).
"""
import argparse
from collections import Counter
import copy
import json
from pathlib import Path
import re
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]/'scripts'))
sys.path.insert(0, str(HERE.parent/'experiment4'))
from paths import AGENTIC, REPO, RUNS  # noqa: E402
sys.path.insert(0, str(REPO))
from exp4_analysis import mcnemar_exact, pct, threshold, usage, wilson  # noqa: E402,F401
sys.path.insert(0, str(HERE))
from exp5_tool import over_board  # noqa: E402

EPISODE = re.compile(r'-g(\d)r(\d\d)$')
MAIN = [('①', 'tool1', 'step1'), ('①', 'tool2', 'step1'), ('②', 'tool1', 'step2'), ('②', 'tool2', 'step2'),
        ('③', 'reverse', 'step0')]
SECONDARY = [('次要', 'reverse', 'step2')]


def obj(objects, name):
    return next((o for o in objects or [] if o['name'] == name), None)


def done_time(run, episode):
    path = Path(run)/'loop'/'done.json'
    if path.exists():
        return json.loads(path.read_text())['done_time']
    return (episode.get('summary') or {}).get('done_time')


def cut_at(episode, t):
    """The episode as it would have been logged had it ended at ``t`` (the model's done)."""
    out = copy.copy(episode)
    out['steps'] = [s for s in episode['steps'] if s['time'] <= t+1e-9]
    out['commands'] = [c for c in episode['commands'] if c['time'] <= t+1e-9]
    out['episode'] = None          # Arena's flag from the steps up to t (judge.success_of)
    return out


def staged(episode, lifted_m):
    """(lifted, reached placement) from the steps log."""
    box0 = obj((episode.get('scene') or {}).get('objects'), 'box') or obj(episode['steps'][0]['objects'], 'box')
    layer = obj((episode.get('scene') or {}).get('objects'), 'shelf_target_layer')
    rest = box0['position'][2]
    lifted = reached = since = False
    for s in episode['steps']:
        closed = s.get('hands_closed') or [False, False]
        box = obj(s.get('objects'), 'box')
        if box is None:
            continue
        if not all(closed):
            since = False
        elif box['position'][2]-rest >= lifted_m:
            since = lifted = True
        if since and layer is not None and over_board(box['position'], layer):
            reached = True
    return lifted, reached


def lines(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()] if Path(path).exists() else []


def tool_blocks(run):
    """The tool block shown at each model call: from the call record (geometry_tool), else from loop/ladder.jsonl's
    'tool block' event at the same observation time."""
    events = {round(e['time'], 6): e['block'] for e in lines(Path(run)/'loop'/'ladder.jsonl')
              if e.get('event') == 'tool block' and e.get('time') is not None}
    out = {}
    for call in lines(Path(run)/'loop'/'vlm.jsonl'):
        block = call.get('geometry_tool') or ((call.get('observation') or {}).get('geometry_tool'))
        if block is None and (call.get('ladder') or {}).get('source') == 'model':
            block = events.get(round((call.get('observation') or {}).get('time_s', -1), 6))
        out[call['call']] = block
    return out


def arm_details(run):
    """Tool arm: the planner's answers in the tool blocks, and how far the model's reaches were from the tool's poses.
    Reverse arm: triggers by phase, not executed, segments dropped, reference commands refused."""
    loop = Path(run)/'loop'
    events = lines(loop/'ladder.jsonl')
    out = {}
    blocks = [e['block'] for e in events if e.get('event') == 'tool block']
    if blocks:
        answers = Counter()
        for b in blocks:
            g = (b.get('grasp') or {}).get('planner_would_accept') or {}
            for part in ('contact', 'approach'):
                a = g.get(part)
                if a is not None:
                    answers[f"{part} {'accepted' if a.get('accepted') else 'refused'}"] += 1
        out['tool_answers'] = dict(answers)
        gaps = []
        shown = tool_blocks(run)
        for call in lines(loop/'vlm.jsonl'):
            block, command = shown.get(call['call']), call.get('command')
            if not block or 'grasp' not in block or not command or command.get('type') != 'hand_pose':
                continue
            g = block['grasp']
            for side, t in command['hands'].items():
                d = min(np.linalg.norm(np.subtract(t['position'], g[k][side]['position'])) for k in ('contact', 'approach'))
                gaps.append(float(d))
        out['reach_to_tool_pose_m'] = gaps
    triggers = [e for e in events if e.get('event') in ('trigger', 'trigger not executed')]
    if triggers:
        out['triggers'] = dict(Counter(e['phase'] for e in triggers if e['event'] == 'trigger'))
        out['triggers_not_executed'] = dict(Counter(e['phase'] for e in triggers if e['event'] == 'trigger not executed'))
        out['segments_dropped'] = sum(e.get('event') == 'segment dropped: refused by the planner' for e in events)
        commands = lines(loop/'commands.jsonl')
        refused = []
        # the trigger's own command is the model's (counted); a refusal of it or of a segment command is the reference's
        calls = lines(loop/'vlm.jsonl')
        trigger_index = {}
        for c in commands:
            if c['kind'] == 'start':
                call = next((v for v in calls if v.get('call') == c.get('source_call')), None)
                if call and (call.get('ladder') or {}).get('trigger') or c.get('budget_exempt'):
                    trigger_index[c['index']] = c
        for c in commands:
            if c['kind'] == 'end' and c.get('status') == 'planner_refused' and c['index'] in trigger_index \
                    and not str(c.get('error', '')).startswith('not executed'):
                m = c['measured']
                refused.append({'time': c['time'], 'root': m['root'], 'yaw_deg': m['yaw_deg']})
        out['reference_refused'] = refused
    return out


def judge_run(run, tools=None):
    """One run folder judged both ways (cut at done, whole log) with staged readouts. ``tools`` (a dict, filled on
    first use) keeps the judge's inputs across runs."""
    from kimodo_vla.agent.episode_log import load_episode
    from kimodo_vla.agent.judge import judge, value
    tools = {} if tools is None else tools
    if not tools:
        from kimodo_vla.core.types import G1_JOINT_NAMES
        from kimodo_vla.oracle.geometry import XmlFK
        thresholds = json.loads((HERE.parent/'experiment3'/'exp3_thresholds.json').read_text())
        tools.update({'thresholds': thresholds, 'grasp': json.loads((AGENTIC/'configs'/'grasp-loop.json').read_text()),
                      'fk': XmlFK(REPO/'kimodo_vla/skeleton/assets/g1skel34/xml/g1.xml', G1_JOINT_NAMES),
                      'lifted_m': value(thresholds, 'lifted_height_m')})
    thresholds, grasp, fk, lifted_m = tools['thresholds'], tools['grasp'], tools['fk'], tools['lifted_m']
    run = Path(run)
    episode = load_episode(run)
    t = done_time(run, episode)
    full = judge(episode, thresholds, fk=fk, grasp_config=grasp)
    cut_episode = cut_at(episode, t) if t is not None else episode
    cut = judge(cut_episode, thresholds, fk=fk, grasp_config=grasp) if t is not None else full
    lifted, reached = staged(cut_episode, lifted_m)
    lifted_t, reached_t = staged(episode, lifted_m)
    return {
        'run': run.name, 'done_time': t,
        'cut': {'success': bool(cut['success']), 'arena_success': bool(cut.get('arena_success')), 'lifted': lifted,
                'reached_placement': reached, 'link': 'success' if cut['success'] else str(cut['link']), 'phase': cut.get('phase')},
        'tail': {'success': bool(full['success']), 'arena_success': bool(full.get('arena_success')), 'lifted': lifted_t,
                 'reached_placement': reached_t, 'link': 'success' if full['success'] else str(full['link']), 'phase': full.get('phase')},
        **usage(run), **arm_details(run)}


def judge_cell(pattern):
    tools, out = {}, {}
    for run in sorted(p for p in RUNS.glob(pattern) if (p/'loop').is_dir()):
        match = EPISODE.search(run.name)
        if not match:
            continue
        out[f'g{match[1]}r{match[2]}'] = judge_run(run, tools)
    return out


def success_table(cells, keys, reading):
    n = len(keys)
    out = [f'| 格 | 成功（{reading}） | Arena 自己的判定 | 拿起 | 进入放置 |', '|---|---|---|---|---|']
    for name, v in cells.items():
        t = lambda f: sum(v[k][reading][f] for k in keys)
        out.append(f"| {name} | {pct(t('success'), n)} | {pct(t('arena_success'), n)} | {t('lifted')}/{n} | {t('reached_placement')}/{n} |")
    return out+['']


def comparisons(cells, keys, reading, pairs):
    out = ['| | 比较 | 成功率差 | 只在前者成功 | 只在后者成功 | 精确 McNemar p（双侧） | 过门槛（≥ 25 个百分点且 p < 0.01） |',
           '|---|---|---|---|---|---|---|']
    n = len(keys)
    for label, a, b in pairs:
        if a not in cells or b not in cells:
            continue
        sa, sb = (sum(cells[c][k][reading]['success'] for k in keys) for c in (a, b))
        up = sum(cells[a][k][reading]['success'] and not cells[b][k][reading]['success'] for k in keys)
        down = sum(cells[b][k][reading]['success'] and not cells[a][k][reading]['success'] for k in keys)
        p = mcnemar_exact(up, down)
        diff = 100*(sa-sb)/n
        out.append(f'| {label} | {a} 对 {b} | {diff:+.1f} 个百分点 | {up} | {down} | {p:.3g} | {"是" if abs(diff) >= 25 and p < .01 else "否"} |')
    return out+['']


def agreement(cells, keys, a, b, reading='cut'):
    if a not in cells or b not in cells:
        return []
    same = [k for k in keys if cells[a][k][reading]['success'] == cells[b][k][reading]['success']]
    differ = [k for k in keys if k not in same]
    return [f'{a} 和 {b}：{len(keys)} 个回合里结果相同 {len(same)} 个；不同的：{"、".join(differ) or "无"}。', '']


def tool_check(pattern):
    """The pre-freeze check (development layouts, the ToolFollower stand-in): for each reach the stand-in sent to the
    tool's approach or contact poses, did the planner accept it when executed, and did the tool's answer in the same
    call say so?"""
    rows = []
    for run in sorted(p for p in RUNS.glob(pattern) if (p/'loop').is_dir()):
        calls = {c['call']: c for c in lines(run/'loop'/'vlm.jsonl')}
        shown = tool_blocks(run)
        ends = {c['index']: c for c in lines(run/'loop'/'commands.jsonl') if c['kind'] == 'end'}
        starts = [c for c in lines(run/'loop'/'commands.jsonl') if c['kind'] == 'start' and c['type'] == 'hand_pose']
        for c in starts:
            call = calls.get(c.get('source_call'))
            block = shown.get(c.get('source_call')) or {}
            if (call or {}).get('ladder', {}).get('source') != 'model' or 'grasp' not in block:
                continue
            g = block['grasp']
            part = next((k for k in ('approach', 'contact') if all(
                np.allclose(c['command']['hands'][s]['position'], g[k][s]['position']) for s in ('left', 'right'))), None)
            if part is None:
                continue
            said = (g.get('planner_would_accept') or {}).get(part) or {}
            done = ends.get(c['index'], {}).get('status')
            rows.append({'run': run.name, 'part': part, 'tool_said': said.get('accepted'), 'executed': done == 'completed',
                         'status': done, 'error': ends.get(c['index'], {}).get('error')})
    print('| 运行 | 位姿 | 工具说接 | 实际执行 | 状态 |')
    print('|---|---|---|---|---|')
    for r in rows:
        print(f"| {r['run']} | {r['part']} | {r['tool_said']} | {r['executed']} | {r['status']} {r['error'] or ''} |")
    agree = sum(r['tool_said'] == r['executed'] for r in rows)
    print(f"\n{len(rows)} 次伸手，工具的回答和实际一致 {agree} 次，实际被接 {sum(r['executed'] for r in rows)} 次。")
    return rows


def main():
    if len(sys.argv) == 3 and sys.argv[1] == '--tool-check':
        tool_check(sys.argv[2])
        return
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--cell', nargs=2, action='append', metavar=('NAME', 'PATTERN'), required=True)
    p.add_argument('--out', type=Path)
    a = p.parse_args()
    cells = {name: judge_cell(pattern) for name, pattern in a.cell}
    for (name, pattern), v in zip(a.cell, cells.values()):
        print(f'<!-- {name}: {len(v)} episodes from {pattern} -->')
    keys = sorted(set.intersection(*(set(v) for v in cells.values())))
    text = [f'各格共有的 {len(keys)} 个回合。', '']
    for reading in ('cut', 'tail'):
        text += [f'读数：{reading}', ''] + success_table(cells, keys, reading)
        text += comparisons(cells, keys, reading, MAIN+SECONDARY)
    for alpha in (.01, .05):
        text.append(f'{len(keys)} 个配对回合上 p < {alpha}：' + '，'.join(
            f'另一方向 {c} 个时这一方向至少 {b} 个' for c, b in threshold(len(keys), alpha).items() if b is not None) + '。')
    text.append('')
    text += agreement(cells, keys, 'tool1', 'tool2') + agreement(cells, keys, 'step2', 'step2rep')
    text += ['| 回合 | '+' | '.join(cells)+' |', '|---'*(len(cells)+1)+'|']
    for k in keys:
        row = []
        for name in cells:
            e = cells[name][k]['cut']
            row.append('成功' if e['success'] else f"{e['link']}" + (f"（{e['phase']}）" if e['phase'] else '')
                       + ('，拿起' if e['lifted'] else '') + ('，进入放置' if e['reached_placement'] else ''))
        text.append(f'| {k} | '+' | '.join(row)+' |')
    print('\n'.join(text))
    if a.out:
        a.out.write_text(json.dumps(cells, indent=1, default=str))


if __name__ == '__main__':
    main()
