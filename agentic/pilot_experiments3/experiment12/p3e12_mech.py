"""Pilot batch 3, experiment 12: the mechanism readings (README "读法" 3), for this cell and the control, read-only.

- widening (second cell, principle 1): see ``widening``;
- closes: every executed ``hand`` command that closes a hand that was open (``hands_closed_before``), per hand: the
  force the model was shown for that hand at that call (``hand_force_shown`` in vlm.jsonl; this cell only) and that
  hand's force on the box at the command's start (``steps.jsonl`` ``box_contact``, nearest row; both cells);
- the model's next command after the first contact, two ways: 'shown' (this cell: the first model call whose shown
  force is > 0 on either hand) and 'box' (both cells: the first model call at or after the first step where either
  hand presses the box >= 1 N). The first valid command from that call on is classed as close / reach forward / reach
  back / reach about still (the commanded wrists' midpoint vs the current one, distance to the box centre - the logged
  truth, used for this reading only - changed by more than 1 cm) / other / none;
- use: Codex calls (vision.jsonl: commands and measure requests), failed calls, non-message items, tokens, latency;
  endings; planner refusals by reason.

Usage: p3e12_mech.py --cell 本格 <prefix> --cell 对照 <prefix> [--runs R] [--out F]
  e.g. --cell 本格 p3e12eval-pp_box-vision_force_codex-fcx- --cell 对照 exp5eval-pp_box-vision_codex-vscx-
"""
import argparse
import bisect
import collections
import glob
import json
import re
from pathlib import Path

import sys

import numpy as np

_SCRIPTS = Path(__file__).resolve().parents[2]/'scripts'
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))
from paths import RUNS  # noqa: E402   (KVLA_AGENTIC_RUNS, else <repo>/agentic/runs)

TOUCH_BOX_N = 1.0
ZERO_BOX_N = .05
STILL_M = .01
SIDES = ('left', 'right')


def lines(path):
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


class Steps:
    def __init__(self, rows):
        self.rows = rows
        self.t = [r['time'] for r in rows]

    def at(self, t):
        i = bisect.bisect_left(self.t, t)
        if i >= len(self.t):
            return self.rows[-1]
        if i > 0 and t-self.t[i-1] < self.t[i]-t:
            i -= 1
        return self.rows[i]


def box_center(row):
    box = next((o for o in row.get('objects') or [] if o.get('name') == 'box'), None)
    return None if box is None else np.asarray(box['position'], float)


def classify(command, step):
    if command is None:
        return 'none'
    kind = command.get('type')
    if kind == 'hand':
        return 'close' if 'close' in (command.get('left'), command.get('right')) else 'other'
    if kind != 'hand_pose':
        return 'other'
    box = box_center(step)
    if box is None:
        return 'reach (no box)'
    wrists = {s: np.asarray(p, float) for s, p in zip(SIDES, step['wrist_pos'])}
    given = [s for s in SIDES if s in (command.get('hands') or {})]
    now = np.mean([wrists[s] for s in given], axis=0)
    target = np.mean([np.asarray(command['hands'][s]['position'], float) for s in given], axis=0)
    delta = np.linalg.norm(target-box)-np.linalg.norm(now-box)
    return 'reach forward' if delta < -STILL_M else 'reach back' if delta > STILL_M else 'reach still'


def widening(commands, ends, steps):
    """Principle 1 (README, second cell): after both hands close on something (the end of a completed ``hand`` command
    that leaves both closed), every completed ``hand_pose`` giving both hands until either hand opens again: its
    commanded wrist gap minus the measured wrist gap at that close. Returns the list of differences in metres."""
    out, gap0 = [], None
    for c in commands:
        if c['kind'] != 'start' or (ends.get(c['index']) or {}).get('status') != 'completed':
            continue
        if c['type'] == 'hand':
            after = (c.get('target') or {}).get('hands_closed')
            if after and all(after):
                if gap0 is None:
                    row = steps.at(ends[c['index']]['time'])
                    gap0 = float(np.linalg.norm(np.subtract(row['wrist_pos'][0], row['wrist_pos'][1])))
            elif after is not None:
                gap0 = None
        elif c['type'] == 'hand_pose' and gap0 is not None:
            hands = c['command'].get('hands') or {}
            if all(s in hands for s in SIDES):
                gap = float(np.linalg.norm(np.subtract(hands['left']['position'], hands['right']['position'])))
                out.append(round(gap-gap0, 4))
    return out


def first_command_from(vlm, k):
    """The first valid command in calls k, k+1, ... (model calls only) and the call's time."""
    for row in vlm[k:]:
        if row.get('command') is not None:
            return row['command'], row['time']
    return None, None


def episode(run):
    loop = Path(run)/'loop'
    steps = Steps(lines(loop/'steps.jsonl'))
    vlm = [r for r in lines(loop/'vlm.jsonl') if r.get('source') == 'codex']
    by_call = {r['call']: r for r in vlm}
    commands = lines(loop/'commands.jsonl')
    ends = {c['index']: c for c in commands if c['kind'] == 'end'}
    out = {'run': Path(run).name, 'closes': [], 'next_shown': None, 'next_box': None}
    for c in commands:
        if c['kind'] != 'start' or c['type'] != 'hand' or (ends.get(c['index']) or {}).get('status') != 'completed':
            continue
        before = c.get('hands_closed_before') or [False, False]
        row = steps.at(c['time'])
        shown = (by_call.get(c.get('source_call')) or {}).get('hand_force_shown')
        for i, s in enumerate(SIDES):
            if c['command'].get(s) == 'close' and not before[i]:
                out['closes'].append({'side': s, 'time': round(c['time'], 2), 'shown_n': None if shown is None else shown[s],
                                      'box_n': round(float((row.get('box_contact') or {}).get(f'{s}_n', 0.)), 2)})
    out['widen'] = widening(commands, ends, steps)
    first = next((k for k, r in enumerate(vlm) if r.get('hand_force_shown') and max(r['hand_force_shown'].values()) > 0), None)
    if first is not None:
        command, t = first_command_from(vlm, first)
        out['next_shown'] = {'call': vlm[first]['call'], 'time': round(vlm[first]['time'], 2),
                             'shown': vlm[first]['hand_force_shown'],
                             'class': classify(command, steps.at(t)) if command else 'none', 'command': command}
    touch = next((r['time'] for r in steps.rows if max((r.get('box_contact') or {}).get(f'{s}_n', 0.) for s in SIDES) >= TOUCH_BOX_N), None)
    if touch is None:
        out['next_box'] = {'class': 'never touched'}
    else:
        k = next((k for k, r in enumerate(vlm) if r['time'] >= touch-1e-9), None)
        command, t = (None, None) if k is None else first_command_from(vlm, k)
        out['next_box'] = {'touch_time': round(touch, 2), 'call': None if k is None else vlm[k]['call'],
                           'class': classify(command, steps.at(t)) if command else 'none', 'command': command}
    # use
    vision = lines(loop/'vision.jsonl')
    summary = json.loads((loop/'summary.json').read_text()) if (loop/'summary.json').exists() else {}
    refused = collections.Counter()
    for c in commands:
        if c['kind'] == 'end' and c.get('status') == 'planner_refused':
            m = re.search(r'"reason": "([A-Z_]+)"', str(c.get('error')))
            refused[m[1] if m else str(c.get('error'))[:40]] += 1
    out['use'] = {'calls': len(vision), 'failed': sum(bool(v.get('infra_failure') or v.get('error_summary')) for v in vision),
                  'non_message_items': sum(len(r.get('non_message_items') or []) for r in vlm),
                  'input_tokens': sum(v.get('input_tokens') or 0 for v in vision),
                  'output_tokens': sum(v.get('output_tokens') or 0 for v in vision),
                  'latency_s': [v['latency_s'] for v in vision if v.get('latency_s') is not None],
                  'measures': sum(v.get('kind') == 'measure' for v in vision),
                  'end_reason': summary.get('end_reason'), 'refused': dict(refused)}
    return out


def cell(prefix, runs):
    return [episode(r) for r in sorted(glob.glob(f'{runs}/{prefix}g?r??')) if (Path(r)/'loop').is_dir()]


def report(name, rows):
    closes = [c for r in rows for c in r['closes']]
    shown = [c for c in closes if c['shown_n'] is not None]
    print(f'## {name}: {len(rows)} 个回合')
    print(f'- 合手（把张着的手合上，执行了的，按手数）：{len(closes)}；那一刻这只手对箱子的力 < {ZERO_BOX_N} N：'
          f'{sum(c["box_n"] < ZERO_BOX_N for c in closes)}' +
          (f'；给模型看的这只手的力是 0.0：{sum(c["shown_n"] == 0 for c in shown)}/{len(shown)}' if shown else '（没有给模型看的力）'))
    for key, label in (('next_shown', '第一次看到力 > 0 以后'), ('next_box', f'第一次某只手对箱子 ≥ {TOUCH_BOX_N} N 以后')):
        got = [r[key] for r in rows if r[key] is not None]
        if not got:
            continue
        tally = collections.Counter(g['class'] for g in got)
        never = len(rows)-len(got) if key == 'next_shown' else 0
        print(f'- {label}模型的下一条指令：' + '、'.join(f'{k} {v}' for k, v in tally.most_common()) +
              (f'；从没看到过力 > 0 的回合 {never}' if never else ''))
    widen = [d for r in rows for d in r['widen']]
    print(f'- 两手合上以后（到下次张手前）给了两只手位置的 hand_pose：{len(widen)} 条；目标两腕间距比合手时宽 > 0：'
          f'{sum(d > 0 for d in widen)}，宽 > 1 cm：{sum(d > .01 for d in widen)}'
          f'（涉及 {sum(any(d > .01 for d in r["widen"]) for r in rows)} 个回合）')
    use = [r['use'] for r in rows]
    lat = sorted(x for u in use for x in u['latency_s'])
    refused = collections.Counter()
    for u in use:
        refused.update(u['refused'])
    print(f"- 用量：Codex 调用 {sum(u['calls'] for u in use)}（测距 {sum(u['measures'] for u in use)}），失败 "
          f"{sum(u['failed'] for u in use)}，助手回复以外的条目 {sum(u['non_message_items'] for u in use)}，输入 "
          f"{sum(u['input_tokens'] for u in use):,} / 输出 {sum(u['output_tokens'] for u in use):,} token，每次耗时中位 "
          f"{round(lat[len(lat)//2], 1) if lat else None} s（{round(lat[0], 1) if lat else None}–{round(lat[-1], 1) if lat else None}）")
    print('- 结束方式：' + '、'.join(f'{k} {v}' for k, v in collections.Counter(u['end_reason'] for u in use).most_common()))
    print(f"- 规划器拒收 {sum(refused.values())}：" + '、'.join(f'{k} {v}' for k, v in refused.most_common()))
    print()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cell', nargs=2, action='append', metavar=('NAME', 'PREFIX'), required=True)
    p.add_argument('--runs', default=str(RUNS))
    p.add_argument('--out')
    a = p.parse_args()
    cells = {name: cell(prefix, a.runs) for name, prefix in a.cell}
    for name, rows in cells.items():
        report(name, rows)
    if a.out:
        Path(a.out).write_text(json.dumps(cells, indent=1, default=str, ensure_ascii=False))


if __name__ == '__main__':
    main()
