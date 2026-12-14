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
from exp5_analysis import comparisons, judge_cell, mcnemar_exact, success_table, threshold  # noqa: E402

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
