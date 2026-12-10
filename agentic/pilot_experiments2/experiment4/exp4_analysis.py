"""Experiment 4's tables, judged with experiment 3's frozen judge (nothing is written into the run folders). Steps 0, 1
and 5 have the 60 official episodes, steps 2-4 the fixed 30 of them (repeats 0-9; the user's decision of 2026-11-29).
Every comparison between steps is made on the episodes all steps share (the fixed 30); the steps with 60 are also shown
on their 60.

    python agentic/pilot_experiments2/experiment4/exp4_analysis.py --step 1 'exp4eval-pp_box-ladder1_q27-f1-*' \\
        --step 2 'exp4eval-pp_box-ladder2_q27-f2-*' ... --out <json outside the repository>
    # Gemini (steps 1 and 2 only; its step 0 is experiment 3's Gemini run):
    python agentic/pilot_experiments2/experiment4/exp4_analysis.py --step 0 'exp3eval-pp_box-gemini-e1gem-g*r*' \\
        --step 1 'exp4eval-pp_box-ladder1_gem-f1-*' --step 2 'exp4eval-pp_box-ladder2_gem-f2-*' --shared-only

Steps 0 and 5 default to experiment 3's runs (27B formal run e1q27, the reference policy's second measurement
ev2heft). Prints markdown: on the shared episodes success with 95% Wilson intervals and Arena's flag, adjacent
differences with the two-sided exact McNemar test (both discordant counts) and the discordant counts it takes to reach
p < 0.01 and p < 0.05, the five-link distribution and the model's usage per step; then the same success and link tables
for the steps that have all 60; then one row per episode.
"""
import argparse
from collections import Counter
import json
from math import comb, sqrt
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]/'scripts'))
from paths import AGENTIC, REPO, RUNS  # noqa: E402
sys.path.insert(0, str(REPO))

DEFAULTS = {0: 'exp3eval-pp_box-qwen38_27b-e1q27-g*r*', 5: 'exp3eval-pp_box-scripted_hitch_main2-ev2heft-g*r*'}
EPISODE = re.compile(r'-g(\d)r(\d\d)$')


def wilson(k, n, z=1.959964):
    if n == 0:
        return (float('nan'), float('nan'))
    p = k/n
    centre, half = (p+z*z/(2*n))/(1+z*z/n), z*sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return max(0., centre-half), min(1., centre+half)


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p for b and c discordant pairs (binomial, p = 0.5)."""
    n = b+c
    if n == 0:
        return 1.
    return min(1., 2*sum(comb(n, i) for i in range(min(b, c)+1))/2**n)


def lines(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def usage(run):
    """The model's part of one episode: calls, counted commands, not executed, planner refusals, invalid replies."""
    loop = run/'loop'
    calls, commands = lines(loop/'vlm.jsonl'), [c for c in lines(loop/'commands.jsonl') if c['kind'] == 'end']
    starts = {c['index']: c for c in lines(loop/'commands.jsonl') if c['kind'] == 'start'}
    model = [c for c in calls if (c.get('ladder') or {}).get('source', 'model') == 'model']
    mine = [c for c in commands if not starts.get(c['index'], {}).get('budget_exempt')]
    refused = [c for c in mine if c.get('status') == 'planner_refused']
    attach = lines(loop/'attach.jsonl')
    feedback = lines(loop/'wrist-feedback.jsonl')
    summary = json.loads((loop/'summary.json').read_text()) if (loop/'summary.json').exists() else {}
    return {'calls': len(model), 'invalid': sum(c.get('error') is not None for c in model), 'commands': len(mine),
            'not_executed': sum(str(c.get('error', '')).startswith('not executed') for c in refused),
            'planner_refused': sum(not str(c.get('error', '')).startswith('not executed') for c in refused),
            'reference_commands': sum(1 for c in starts.values() if c.get('budget_exempt')),
            'attached': sum(a['event'] == 'attached' for a in attach),
            'closed_outside': sum(a['event'] == 'closed outside the region' for a in attach),
            'wrist_corrections': len(feedback), 'end_reason': summary.get('end_reason'),
            'input_tokens': sum(c.get('input_tokens') or 0 for c in model),
            'output_tokens': sum(c.get('output_tokens') or 0 for c in model),
            'cost_usd': sum(c.get('cost_usd') or 0. for c in model)}


def judge_all(pattern):
    from kimodo_vla.agent.episode_log import load_episode
    from kimodo_vla.agent.judge import judge
    from kimodo_vla.core.types import G1_JOINT_NAMES
    from kimodo_vla.oracle.geometry import XmlFK
    thresholds = json.loads((HERE.parent/'experiment3'/'exp3_thresholds.json').read_text())
    grasp = json.loads((AGENTIC/'configs'/'grasp-loop.json').read_text())
    fk = XmlFK(REPO/'kimodo_vla/skeleton/assets/g1skel34/xml/g1.xml', G1_JOINT_NAMES)
    out = {}
    for run in sorted(p for p in RUNS.glob(pattern) if (p/'loop').is_dir()):
        match = EPISODE.search(run.name)
        if not match:
            continue
        v = judge(load_episode(run), thresholds, fk=fk, grasp_config=grasp)
        openings = v.get('openings') or []
        out[f'g{match[1]}r{match[2]}'] = {
            'run': run.name, 'success': bool(v['success']), 'arena_success': bool(v.get('arena_success')),
            'link': 'success' if v['success'] else str(v['link']), 'phase': v.get('phase'), 'reason': v.get('reason'),
            'unreadable_openings': sum(o['kept'] is None for o in openings), **usage(run)}
    return out


def pct(k, n):
    lo, hi = wilson(k, n)
    return f'{k}/{n}（{100*k/n:.1f}%，{100*lo:.1f}%–{100*hi:.1f}%）'


def threshold(n_max, alpha):
    """For c discordant pairs one way, the fewest b the other way with exact McNemar p < alpha (c = 0..3)."""
    return {c: next((b for b in range(c, n_max+1) if mcnemar_exact(b, c) < alpha), None) for c in range(4)}


def tables(steps, keys, pairs=True):
    n, out = len(keys), []
    out.append('| 台阶 | 成功（松手 5 s 后在层板上、两手已离开） | Arena 自己的判定 |')
    out.append('|---|---|---|')
    for s, v in sorted(steps.items()):
        out.append(f"| {s} | {pct(sum(v[k]['success'] for k in keys), n)} | {pct(sum(v[k]['arena_success'] for k in keys), n)} |")
    out.append('')
    if not pairs:
        return out
    out.append('| 相邻两级 | 成功率差 | 只在后一级成功 | 只在前一级成功 | 精确 McNemar p（双侧） |')
    out.append('|---|---|---|---|---|')
    order = sorted(steps)
    for a, b in zip(order, order[1:]):
        up = sum(steps[b][k]['success'] and not steps[a][k]['success'] for k in keys)
        down = sum(steps[a][k]['success'] and not steps[b][k]['success'] for k in keys)
        diff = 100*(sum(steps[b][k]['success'] for k in keys)-sum(steps[a][k]['success'] for k in keys))/n
        out.append(f'| {a} → {b} | {diff:+.1f} 个百分点 | {up} | {down} | {mcnemar_exact(up, down):.3g} |')
    out.append('')
    for alpha in (.01, .05):
        need = threshold(n, alpha)
        out.append(f'{n} 个配对回合上，精确 McNemar p < {alpha}：' + '，'.join(
            f'另一方向 {c} 个时这一方向至少 {b} 个' for c, b in need.items() if b is not None) + '。')
    out.append('')
    return out


def links(steps, keys):
    out = ['| 台阶 | 成功 | 第 1 环 | 第 2 环 | 第 3 环 | 第 4 环 | 第 5 环 | 未归类 |', '|---|---|---|---|---|---|---|---|']
    for s, v in sorted(steps.items()):
        c = Counter(v[k]['link'] for k in keys)
        phases = {l: Counter(v[k]['phase'] for k in keys if v[k]['link'] == l) for l in '12345'}
        cell = lambda l: f"{c.get(l, 0)}" + (f"（{'、'.join(f'{p} {m}' for p, m in sorted(phases[l].items(), key=str))}）" if c.get(l) else '')
        out.append(f"| {s} | {c.get('success', 0)} | {cell('1')} | {cell('2')} | {cell('3')} | {cell('4')} | {cell('5')} | {c.get('unclassified', 0)} |")
    return out+['']


def model_usage(steps, keys):
    out = ['| 台阶 | VLM 调用 | 其中不合法 | VLM 指令（占名额） | 其中不执行（不归它） | 其中规划器拒收 | 参考替它发的指令 | 读不到 5 s 的张手 | 固连 / 合手不在区域 | 手腕补规划 | 怎么结束 |',
           '|---|---|---|---|---|---|---|---|---|---|---|']
    for s, v in sorted(steps.items()):
        t = lambda f: sum(v[k][f] for k in keys)
        ends = Counter(v[k]['end_reason'] for k in keys)
        if s == 5:   # the reference alone: no model, its records carry no ladder source
            out.append(f"| 5 | 无 VLM（参考策略单独跑，指令 {t('commands')} 条） | | | | | | {t('unreadable_openings')} | | | "
                       f"{'，'.join(f'{e} {m}' for e, m in ends.most_common())} |")
            continue
        out.append(f"| {s} | {t('calls')} | {t('invalid')} | {t('commands')} | {t('not_executed')} | {t('planner_refused')} | "
                   f"{t('reference_commands')} | {t('unreadable_openings')} | {t('attached')} / {t('closed_outside')} | "
                   f"{t('wrist_corrections')} | {'，'.join(f'{e} {m}' for e, m in ends.most_common())} |")
    return out+['']


def costs(steps, keys):
    """Token use and spend of the hosted model's calls (cost_usd of each call, from the prices in the configuration)."""
    out = ['| 台阶 | VLM 调用 | 输入 token | 输出 token（含思考） | 花费（美元） |', '|---|---|---|---|---|']
    for s, v in sorted(steps.items()):
        t = lambda f: sum(v[k][f] for k in keys)
        if t('cost_usd'):
            out.append(f"| {s} | {t('calls')} | {t('input_tokens'):,} | {t('output_tokens'):,} | {t('cost_usd'):.2f} |")
    return out+[''] if len(out) > 2 else []


def per_episode(steps):
    order = sorted(steps)
    keys = sorted(set.union(*(set(v) for v in steps.values())))
    out = ['| 回合 | '+' | '.join(f'台阶 {s}' for s in order)+' |', '|---'*(len(order)+1)+'|']
    for k in keys:
        cells = []
        for s in order:
            e = steps[s].get(k)
            if e is None:
                cells.append('—')
                continue
            cells.append('成功' if e['success'] else f"{e['link']}" + (f"（{e['phase']}）" if e['phase'] else '')
                         + ('，Arena 判成' if e['arena_success'] else ''))
        out.append(f'| {k} | '+' | '.join(cells)+' |')
    return out+['']


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--step', nargs=2, action='append', metavar=('STEP', 'PATTERN'), default=[])
    p.add_argument('--out', type=Path)
    p.add_argument('--shared-only', action='store_true', help='Leave out the table of the steps with more episodes')
    a = p.parse_args()
    patterns = {**DEFAULTS, **{int(s): pattern for s, pattern in a.step}}
    steps = {s: judge_all(pattern) for s, pattern in sorted(patterns.items())}
    for s, v in steps.items():
        print(f'<!-- step {s}: {len(v)} episodes from {patterns[s]} -->')
    keys = sorted(set.intersection(*(set(v) for v in steps.values())))
    text = [f'各级共有的 {len(keys)} 个回合：', '']
    text += tables(steps, keys)+links(steps, keys)+model_usage(steps, keys)+costs(steps, keys)
    full = {} if a.shared_only else {s: v for s, v in steps.items() if len(v) > len(keys)}
    if full:
        all_keys = sorted(set.intersection(*(set(v) for v in full.values())))
        text += [f"台阶 {'、'.join(map(str, sorted(full)))} 各自的 {len(all_keys)} 个回合（不做相邻比较）：", '']
        text += tables(full, all_keys, pairs=False)+links(full, all_keys)+model_usage(full, all_keys)
    text += per_episode(steps)
    print('\n'.join(text))
    if a.out:
        a.out.write_text(json.dumps(steps, indent=1))


if __name__ == '__main__':
    main()
