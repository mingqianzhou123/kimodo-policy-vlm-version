"""Batch 3, experiment 1's tables (rules in README.md here), judged exactly as experiment 5's cells are
(``exp5_analysis.judge_run``: experiment 3's frozen judge, cut at done and with the 6 s tail, staged readouts). Nothing
is written into any run folder.

    python agentic/pilot_experiments3/experiment1/p3e1_analysis.py \\
        --cell c_v0 'p3e1eval-pp_box-program_c_v0-<tag>-*' --cell d_v0 'p3e1eval-pp_box-program_d_v0-<tag>-*' \\
        --cell c_v8 'exp5eval-pp_box-program_c-<tag>-*' --cell d_v8 'exp5eval-pp_box-program_d-<tag>-*' \\
        --cell a 'exp5eval-pp_box-program_a-<tag>-*' --cell b 'exp5eval-pp_box-program_b-<tag>-*' \\
        --committed c_v8 cut '<episodes experiment 5 committed as successes>' ... \\
        --out <json outside the repository>

``--committed NAME READING LIST``: the comma-separated successes experiment 5's record lists for that cell and reading;
the script stops if its own judging of the same run folders gives a different list (the pairing then uses experiment
5's committed table, and the mismatch goes to the coordinator).
"""
import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
EXP5 = HERE.parents[1]/'pilot_experiments2'/'experiment5'
sys.path.insert(0, str(EXP5))
from exp5_analysis import comparisons, judge_cell, success_table, threshold  # noqa: E402

# (label, after, before): the paired comparisons the README fixes before the run, practised program against its own draft
MAIN = [('主', 'c_v8', 'c_v0'), ('主', 'd_v8', 'd_v0')]
# two independent drafts from the same first prompt (A and C got the same prompt, B and D the same): description only
DESCRIBE = [('描述', 'c_v0', 'a'), ('描述', 'd_v0', 'b')]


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
        text += ['主比较（配对，按门槛读）：', ''] + comparisons(cells, keys, reading, MAIN)
        text += ['只作描述（同一提示的两份独立初稿；门槛一列不作结论）：', ''] + comparisons(cells, keys, reading, DESCRIBE)
    for alpha in (.01, .05):
        text.append(f'{len(keys)} 个配对回合上 p < {alpha}：' + '，'.join(
            f'另一方向 {c} 个时这一方向至少 {b} 个' for c, b in threshold(len(keys), alpha).items() if b is not None) + '。')
    text.append('')
    for name in cells:
        text.append(f'{name} 怎么结束的：{ends(cells[name], keys)}')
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
