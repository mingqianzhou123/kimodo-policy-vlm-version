"""Batch 3, experiment 14's tables (rules in README.md here), judged exactly as experiment 5's cells are
(``exp5_analysis.judge_run``: experiment 3's frozen judge, cut at done and with the 6 s tail, staged readouts). Nothing
is written into any run folder.

    python agentic/pilot_experiments3/experiment14/p3e14_analysis.py \\
        --cell b 'exp5eval-pp_box-program_b-<tag>-*' --cell l2 'p3e14eval-pp_box-program_l2-<tag>-*' \\
        --cell dim 'p3e14eval-pp_box-program_dim-<tag>-*' [--cell probe ... --cell l2r ... --cell ctl ...] \\
        [--cell d 'exp5eval-pp_box-program_d-<tag>-*' --cell d2 ...] \\
        --committed b cut '' --committed b tail '' --out <json outside the repository>

``--committed NAME READING LIST``: the comma-separated successes experiment 5's record lists for that cell and reading
(empty for none); the script stops if its own judging of the same run folders gives a different list.

README '读法修订' (2026-12-14) adds: ``--same A B`` (two cells' per-episode results side by side: today's rerun of D's
final program against experiment 5's record), ``--undo BASE NO1 NO2 NO3`` (each undo variant paired with today's
baseline, the three description readouts, the verdict line; '-' for a variant that could not be made) and
``--blind NAME DRAFT`` (the blind-revision cell paired with D's draft, its verdict line).

Every new cell is paired with ``b`` and read by the README's line: at least 25 points better with exact two-sided
McNemar p < 0.01 -> 'useful' band; at most 3 successes -> 'low' band; otherwise 'cannot tell'. ``l2`` is also paired
with ``ctl``; ``d``, ``d2`` and ``l2r`` against ``l2`` are description only.
"""
import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
EXP5 = HERE.parents[1]/'pilot_experiments2'/'experiment5'
sys.path.insert(0, str(EXP5))
from exp5_analysis import (EPISODE, RUNS, comparisons, cut_at, done_time, judge_cell, mcnemar_exact, obj,  # noqa: E402
                           over_board, success_table, threshold)

NEW = ('l2', 'dim', 'probe', 'l2r', 'ctl')
MAIN = [('主', c, 'b') for c in NEW]+[('主', 'l2', 'ctl')]
DESCRIBE = [('描述', 'l2', 'l2r'), ('描述', 'l2', 'd'), ('描述', 'l2', 'd2'), ('描述', 'l2', 'dim'), ('描述', 'l2', 'probe')]


def band(successes, base_successes, up, down, n):
    """The README's reading against B: 'useful', 'low' or 'cannot tell'."""
    if 100*(successes-base_successes)/n >= 25 and mcnemar_exact(up, down) < .01:
        return '有用'
    if successes <= 3:
        return '≤ 3 个'
    return '说明不了'


def bands(cells, keys, reading):
    out = ['| 格 | 成功 | 对 B 的档 |', '|---|---|---|']
    for c in NEW:
        if c not in cells or 'b' not in cells:
            continue
        s, sb = (sum(cells[x][k][reading]['success'] for k in keys) for x in (c, 'b'))
        up = sum(cells[c][k][reading]['success'] and not cells['b'][k][reading]['success'] for k in keys)
        down = sum(cells['b'][k][reading]['success'] and not cells[c][k][reading]['success'] for k in keys)
        out.append(f'| {c} | {s}/{len(keys)} | {band(s, sb, up, down, len(keys))} |')
    return out+['']


def stage_readouts(episode, t, lifted_m):
    """README '读法修订' part 1, cut at done: lifted (experiment 5's reading: both hands closed and the box at least
    ``lifted_m`` above where it started); still held the same way when the first walk or turn after the first lifted
    moment starts; and at the cut, the box centre over the target board, 0-20 cm above its top, hands not both closed."""
    if t is not None:
        episode = cut_at(episode, t)
    scene = (episode.get('scene') or {}).get('objects')
    steps = episode['steps']
    box0 = obj(scene, 'box') or obj(steps[0]['objects'], 'box')
    layer = obj(scene, 'shelf_target_layer')
    rest = box0['position'][2]

    def held(step):
        box = obj(step.get('objects'), 'box')
        return bool(box and all(step.get('hands_closed') or [False, False]) and box['position'][2]-rest >= lifted_m)
    first = next((x['time'] for x in steps if held(x)), None)
    carried = False
    if first is not None:
        move = next((c['time'] for c in episode['commands'] if c['time'] >= first and c.get('type') in ('walk', 'turn')), None)
        at = None if move is None else next((x for x in steps if x['time'] >= move), None)
        carried = bool(at and held(at))
    last = steps[-1]
    box = obj(last.get('objects'), 'box')
    on_board = bool(box and layer and over_board(box['position'], layer) and 0 <= box['position'][2]-layer['max'][2] <= .20
                    and not all(last.get('hands_closed') or [False, False]))
    return {'lifted': first is not None, 'held_at_carry_start': carried, 'on_board': on_board}


def stage_cell(pattern):
    """``stage_readouts`` for every run folder of a cell, keyed as ``judge_cell`` keys them."""
    from kimodo_vla.agent.episode_log import load_episode
    from kimodo_vla.agent.judge import value
    thresholds = json.loads((EXP5.parent/'experiment3'/'exp3_thresholds.json').read_text())
    lifted_m, out = value(thresholds, 'lifted_height_m'), {}
    for run in sorted(q for q in RUNS.glob(pattern) if (q/'loop').is_dir()):
        match = EPISODE.search(run.name)
        if match:
            episode = load_episode(run)
            out[f'g{match[1]}r{match[2]}'] = stage_readouts(episode, done_time(run, episode), lifted_m)
    return out


def paired(cells, keys, a, b, reading='cut'):
    """(successes of a, of b, only a, only b, exact two-sided McNemar p)."""
    ok = lambda c, k: bool(cells[c][k][reading]['success'])
    up = sum(ok(a, k) and not ok(b, k) for k in keys)
    down = sum(ok(b, k) and not ok(a, k) for k in keys)
    return sum(ok(a, k) for k in keys), sum(ok(b, k) for k in keys), up, down, mcnemar_exact(up, down)


def undo_verdict(base, variants, n):
    """README '读法修订' part 1, point 5. ``variants``: {1: (successes, p) or None, 2: ..., 3: ...}."""
    if variants.get(2) is None:
        return '说明不了（撤销第二层退不了）'
    s2, p2 = variants[2]
    others = [v[0] for layer, v in variants.items() if layer != 2 and v is not None]
    if 100*(base-s2)/n >= 25 and p2 < .01 and all(s2 < o for o in others):
        return '支持' + ('' if len(others) == 2 else f'（另外两个变体只做出 {len(others)} 个）')
    if base-s2 <= 3:
        return '不成立'
    return '说明不了'


def blind_verdict(successes):
    """README '读法修订' part 2, point 2."""
    if successes >= 11:
        return '不成立：不给执行反馈也能到练过的水平'
    if successes <= 3:
        return '支持：同样的修改机会，没有执行反馈上不来'
    return '说明不了'


def same_text(cells, keys, a, b):
    out = []
    for reading in ('cut', 'tail'):
        sa, sb, up, down, _ = paired(cells, keys, a, b, reading)
        differ = [k for k in keys if cells[a][k][reading]['success'] != cells[b][k][reading]['success']]
        out.append(f'{a} 对 {b}（{reading}）：{sa}/{len(keys)} 对 {sb}/{len(keys)}；成败不同的回合 {len(differ)} 个'
                   + (f'：{"、".join(differ)}（只在 {a} 成功 {up}，只在 {b} 成功 {down}）' if differ else '') + '。')
    return out+['']


def undo_text(cells, stages, keys, base, names):
    n = len(keys)
    out = ['| 程序 | 成功（截在宣布完成处） | 对基准 | 只在基准成功 | 只在变体成功 | 精确 McNemar p（双侧） | 拿起 | 开始搬运时还拿着 | 放到层板上 |',
           '|---|---|---|---|---|---|---|---|---|']
    count = lambda c, f: sum(stages[c][k][f] for k in keys)
    row = lambda c: f"{count(c, 'lifted')}/{n} | {count(c, 'held_at_carry_start')}/{n} | {count(c, 'on_board')}/{n}"
    sb = sum(bool(cells[base][k]['cut']['success']) for k in keys)
    out.append(f'| {base}（今天的基准） | {sb}/{n} | | | | | {row(base)} |')
    variants = {}
    for layer, name in zip((1, 2, 3), names):
        if name == '-':
            variants[layer] = None
            out.append(f'| 撤销第 {layer} 层 | 退不了 | | | | | | | |')
            continue
        sv, _, up, down, p = paired(cells, keys, name, base)
        variants[layer] = (sv, p)
        out.append(f'| 撤销第 {layer} 层（{name}） | {sv}/{n} | {100*(sv-sb)/n:+.1f} 个百分点 | {down} | {up} | {p:.3g} | {row(name)} |')
    tails = '，'.join(f"{c} {sum(bool(cells[c][k]['tail']['success']) for k in keys)}/{n}" for c in [base]+[x for x in names if x != '-'])
    return out+['', f'带 6 秒空跑的读数：{tails}。', f'判定（读法修订第一部分第 5 点）：**{undo_verdict(sb, variants, n)}**', '']


def blind_text(cells, keys, name, draft):
    n = len(keys)
    s, sd, up, down, p = paired(cells, keys, name, draft)
    st, sdt, _, _, _ = paired(cells, keys, name, draft, 'tail')
    return [f'{name} 对 {draft}（截在宣布完成处）：{s}/{n} 对 {sd}/{n}，{100*(s-sd)/n:+.1f} 个百分点；只在 {name} 成功 {up}，只在 {draft} 成功 {down}；'
            f'精确 McNemar p = {p:.3g}。带 6 秒空跑：{st}/{n} 对 {sdt}/{n}。', f'判定（读法修订第二部分第 2 点）：**{blind_verdict(s)}**', '']


def parse_committed(text):
    return {x.strip() for x in text.split(',') if x.strip()}


def ends(cell, keys):
    out = {}
    for k in keys:
        reason = cell[k].get('end_reason') or 'unknown'
        out[reason] = out.get(reason, 0)+1
    return '，'.join(f'{k} {v}' for k, v in sorted(out.items()))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--cell', nargs=2, action='append', metavar=('NAME', 'PATTERN'), required=True)
    p.add_argument('--committed', nargs=3, action='append', default=[], metavar=('NAME', 'READING', 'LIST'))
    p.add_argument('--same', nargs=2, action='append', default=[], metavar=('A', 'B'))
    p.add_argument('--undo', nargs=4, metavar=('BASE', 'NO1', 'NO2', 'NO3'))
    p.add_argument('--blind', nargs=2, action='append', default=[], metavar=('NAME', 'DRAFT'))
    p.add_argument('--out', type=Path)
    a = p.parse_args()
    cells = {name: judge_cell(pattern) for name, pattern in a.cell}
    for (name, pattern), v in zip(a.cell, cells.values()):
        print(f'<!-- {name}: {len(v)} episodes from {pattern} -->')
    keys = sorted(set.intersection(*(set(v) for v in cells.values())))
    mismatch = []
    for name, reading, listed in a.committed:
        ours = {k for k in keys if cells[name][k][reading]['success']}
        if ours != parse_committed(listed):
            mismatch.append(f'{name} {reading}: 这里判 {sorted(ours)}，实验 5 记录 {sorted(parse_committed(listed))}')
    if mismatch:
        print('和实验 5 提交的逐回合表对不上，停下：\n'+'\n'.join(mismatch))
        sys.exit(2)
    text = [f'各格共有的 {len(keys)} 个回合。', '']
    for x, y in a.same:
        text += same_text(cells, keys, x, y)
    if a.undo:
        patterns = dict(a.cell)
        stages = {c: stage_cell(patterns[c]) for c in a.undo if c != '-'}
        text += undo_text(cells, stages, keys, a.undo[0], a.undo[1:])
    for name, draft in a.blind:
        text += blind_text(cells, keys, name, draft)
    for reading in ('cut', 'tail'):
        text += [f'读数：{reading}', ''] + success_table(cells, keys, reading)
        text += ['对 B 的档（README 的线）：', ''] + bands(cells, keys, reading)
        text += ['配对比较（按门槛读）：', ''] + comparisons(cells, keys, reading, MAIN)
        text += ['只作描述（门槛一列不作结论）：', ''] + comparisons(cells, keys, reading, DESCRIBE)
    for alpha in (.01, .05):
        text.append(f'{len(keys)} 个配对回合上 p < {alpha}：' + '，'.join(
            f'另一方向 {c} 个时这一方向至少 {b} 个' for c, b in threshold(len(keys), alpha).items() if b is not None) + '。')
    text.append('')
    for name in cells:
        lifted = sum(bool(cells[name][k]['cut']['lifted']) for k in keys)
        placed = sum(bool(cells[name][k]['cut']['reached_placement']) for k in keys)
        text.append(f'{name}：拿起 {lifted}，进入放置 {placed}；怎么结束的：{ends(cells[name], keys)}')
    text += ['', '| 回合 | '+' | '.join(cells)+' |', '|---'*(len(cells)+1)+'|']
    for k in keys:
        row = []
        for name in cells:
            e, t = cells[name][k]['cut'], cells[name][k]['tail']
            row.append(('成功' if e['success'] else f"{e['link']}" + (f"（{e['phase']}）" if e['phase'] else '')
                        + ('，拿起' if e['lifted'] else '') + ('，进入放置' if e['reached_placement'] else ''))
                       + ('；空跑后成功' if t['success'] and not e['success'] else ''))
        text.append(f'| {k} | '+' | '.join(row)+' |')
    print('\n'.join(text))
    if a.out:
        a.out.write_text(json.dumps(cells, indent=1, default=str))


if __name__ == '__main__':
    main()
