"""Experiment 11, step 2: what happened after the box went on the shelf, one row per episode, read straight from
the run folders (steps.jsonl, commands.jsonl, scene.json, grip-hold.jsonl, contact-guard.jsonl), not through the
six-class re-read. Read-only.

    python p3e11_shelf.py --funnel p3e11-s2-funnel.json --cell s2cx --prefix p3e11eval-pp_box-vision_codex-s2cx- \
        [--xtask p3e11-s2-xtask.txt] --out p3e11-s2-shelf.json
"""
import argparse
import json
from pathlib import Path
import re
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from kimodo_vla.agent.judge import kept_after  # noqa: E402

OFF_N = 1.0          # judge's place_hands_off_n
HOLD_S = 5.0         # judge's place_hold_s


def lines(p):
    p = Path(p)
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def obj(objs, name):
    return next((o for o in objs or [] if o['name'] == name), None)


def tilt_deg(q):
    w, x, y, z = q
    zz = 1-2*(x*x+y*y)          # world-z component of the box's own z axis
    return float(np.degrees(np.arccos(np.clip(zz, -1, 1))))


def board_frame(xy, layer):
    o = layer['oriented']
    yaw = np.radians(o['yaw_deg'])
    d = np.asarray(xy[:2], float)-np.asarray(o['center'][:2], float)
    return float(np.cos(yaw)*d[0]+np.sin(yaw)*d[1]), float(-np.sin(yaw)*d[0]+np.cos(yaw)*d[1])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--funnel', required=True)
    p.add_argument('--cell', required=True)
    p.add_argument('--prefix', required=True)
    p.add_argument('--xtask')
    p.add_argument('--out', required=True)
    a = p.parse_args()
    fun = json.load(open(a.funnel))[a.cell]
    six = {}
    if a.xtask:
        txt = open(a.xtask).read().split(f'### {a.cell} 逐回合')[1]
        for ln in txt.splitlines():
            m = re.match(r'\| (g\dr\d\d) \|', ln)
            if m:
                six[m.group(1)] = [c.strip() for c in ln.split('|')][-3]
    th = {'place_hold_s': {'value': HOLD_S}, 'place_window_steps': {'value': 10}, 'place_hands_off_n': {'value': OFF_N}}
    out = []
    for k in sorted(fun):
        f = fun[k]
        if not (f['stages']['on_board'] or f['cumulative']['on_board']):
            continue
        run = Path(a.prefix+k)
        loop = run/'loop'
        steps = lines(loop/'steps.jsonl')
        cmds = lines(loop/'commands.jsonl')
        starts = [c for c in cmds if c['kind'] == 'start']
        ends = {c['index']: c for c in cmds if c['kind'] == 'end'}
        scene = json.load(open(loop/'scene.json'))
        layer = obj(scene['objects'], 'shelf_target_layer')
        top = layer['max'][2]
        half = np.asarray(layer['oriented']['size'][:2], float)/2
        bsize = (obj(scene['objects'], 'box') or {}).get('size', [0.21]*3)
        T = np.array([s['time'] for s in steps])

        def at(t):
            return steps[min(int(np.searchsorted(T, t-1e-9)), len(steps)-1)]

        def cmd_at(t):
            c = None
            for s in starts:
                if s['time'] <= t+1e-9:
                    c = s
            if c is None:
                return None
            e = ends.get(c['index'])
            running = e is None or e['time'] >= t-1e-9
            return c, running

        def label(c):
            if c is None:
                return '—'
            cc, running = c
            d = cc.get('command') or {}
            if cc['type'] == 'hand':
                s = f"#{cc['index']} hand {d.get('left')}/{d.get('right')}"
            else:
                s = f"#{cc['index']} {cc['type']}"
            if cc.get('status') == 'refused' or (ends.get(cc['index']) or {}).get('status') == 'refused':
                s += ' (refused)'
            return s+('' if running else ' (ended; idle)')

        t_board = next((s['time'] for s in steps if s.get('arena_success')), None)
        sb = at(t_board)
        b = obj(sb['objects'], 'box')
        along, across = board_frame(b['position'], layer)
        robot_across = board_frame(sb['root_pos'], layer)[1]
        front = np.sign(robot_across) or 1.0
        depth_in = float(half[1]-front*across)          # from the front edge, inwards
        edge = float(min(half[0]-abs(along), half[1]-abs(across)))
        row = {'ep': k, 'cum_on_board': bool(f['cumulative']['on_board']), 't_board': round(t_board, 2),
               'board_in_cm': round(100*depth_in, 1), 'board_edge_cm': round(100*edge, 1),
               'board_along_cm': round(100*along, 1), 'board_depth_cm': round(200*half[1], 1),
               'bottom_minus_top_cm': round(100*(b['position'][2]-bsize[2]/2-top), 1),
               'tilt_deg': round(tilt_deg(b['quat_wxyz']), 1), 'closed_at_board': sb['hands_closed'],
               'force_at_board': [round(x, 1) for x in (sb.get('hand_force_n') or [sb['box_contact']['left_n'], sb['box_contact']['right_n']])],
               'cmd_at_board': label(cmd_at(t_board))}
        # first moment after t_board with both hands under OFF_N on the box for 0.5 s
        t_off = None
        for i, s in enumerate(steps):
            if s['time'] < t_board:
                continue
            c = s['box_contact']
            if c['left_n'] < OFF_N and c['right_n'] < OFF_N:
                j = int(np.searchsorted(T, s['time']+0.5))
                if j < len(steps) and all(x['box_contact']['left_n'] < OFF_N and x['box_contact']['right_n'] < OFF_N
                                          for x in steps[i:j+1]):
                    t_off = s['time']
                    break
        row['t_hands_off'] = None if t_off is None else round(t_off, 2)
        if t_off is not None:
            s0, s1 = at(t_off-0.05), at(t_off+0.05)
            p0, p1 = obj(s0['objects'], 'box')['position'], obj(s1['objects'], 'box')['position']
            row['box_speed_at_off_cm_s'] = round(100*float(np.linalg.norm(np.subtract(p1, p0)))/max(s1['time']-s0['time'], 1e-6), 1)
            row['cmd_at_off'] = label(cmd_at(t_off))
            row['closed_at_off'] = at(t_off)['hands_closed']
            # after hands off: first logged arena_success False
            fall = next((s for s in steps if s['time'] > t_off and s.get('arena_success') is False), None)
            if fall is None:
                row['after_off'] = 'stayed on board to the end of the log'
            else:
                pf = obj(fall['objects'], 'box')['position']
                po = obj(at(t_off)['objects'], 'box')['position']
                later = at(fall['time']+0.5)
                pl = obj(later['objects'], 'box')['position']
                da, dc = np.subtract(board_frame(pl, layer), board_frame(po, layer))
                c = fall['box_contact']
                cprev = [x['box_contact'] for x in steps if t_off < x['time'] <= fall['time']]
                row['after_off'] = {
                    'left_board_after_s': round(fall['time']-t_off, 2),
                    'moved_0.5s_after_cm': {'to_front': round(100*front*dc, 1), 'sideways': round(100*da, 1),
                                            'down': round(100*(po[2]-pl[2]), 1)},
                    'tilt_then_deg': round(tilt_deg(obj(fall['objects'], 'box')['quat_wxyz']), 1),
                    'contact_then_n': {'left': round(c['left_n'], 1), 'right': round(c['right_n'], 1),
                                       'robot_other': round(c['robot_other_n'], 1)},
                    'max_contact_between_n': {'left': round(max([x['left_n'] for x in cprev] or [0]), 1),
                                              'right': round(max([x['right_n'] for x in cprev] or [0]), 1),
                                              'robot_other': round(max([x['robot_other_n'] for x in cprev] or [0]), 1)},
                    'cmd_then': label(cmd_at(fall['time']))}
        last = steps[-1]
        pe = obj(last['objects'], 'box')['position']
        on_last = next((s.get('arena_success') for s in reversed(steps) if s.get('arena_success') is not None), None)
        row['end_box'] = ('on board' if on_last else
                          'in hands' if all(last['hands_closed']) and max(last['box_contact']['left_n'], last['box_contact']['right_n']) >= OFF_N else
                          'floor' if pe[2] < 0.2 else f'elsewhere z={pe[2]:.2f}')
        row['end_contact_n'] = [round(last['box_contact']['left_n'], 1), round(last['box_contact']['right_n'], 1),
                                round(last['box_contact']['robot_other_n'], 1)]
        # openings and the judge's check, with why it failed
        first_close = next((c['time'] for c in starts if c['type'] == 'hand' and 'close' in (c['command'].get('left'), c['command'].get('right'))), None)
        ops = []
        for c in starts:
            d = c.get('command') or {}
            if c['type'] == 'hand' and 'open' in (d.get('left'), d.get('right')) and first_close is not None and c['time'] > first_close:
                if (ends.get(c['index']) or {}).get('status') == 'refused':
                    continue
                kept = kept_after(steps, c['time'], th)
                j = int(np.searchsorted(T, c['time']+HOLD_S))
                why = None
                if kept is False:
                    s5 = steps[j]
                    win = [s for s in steps[max(0, j-10):j+10] if s.get('arena_success') is not None]
                    why = {'on_board_window': bool(win and all(s['arena_success'] for s in win)),
                           'hand_n_at_5s': [round(s5['box_contact']['left_n'], 1), round(s5['box_contact']['right_n'], 1)]}
                ops.append({'t': round(c['time'], 2), 'cmd': f"#{c['index']} {d.get('left')}/{d.get('right')}",
                            'after_board_s': round(c['time']-t_board, 2), 'kept_5s': kept, 'why_not': why})
        row['openings'] = ops
        # switches in the placement part: from the first moment over the board while held (else t_board - 3 s)
        t_place = t_board-3.0
        for s in steps:
            bb = obj(s['objects'], 'box')
            if all(s['hands_closed']) and bb and abs(board_frame(bb['position'], layer)[0]) <= half[0] and abs(board_frame(bb['position'], layer)[1]) <= half[1] and s['time'] <= t_board:
                t_place = s['time']
                break
        row['t_place_from'] = round(t_place, 2)
        gh = lines(loop/'grip-hold.jsonl')
        cg = [e for e in lines(loop/'contact-guard.jsonl') if e['event'] == 'stop']
        idx = {c['index']: c for c in starts}

        def cl(i):
            c = idx.get(i)
            return label((c, True)) if c else f'#{i}'
        first_open = next((o['t'] for o in ops if o['after_board_s'] > -1.0), None)
        w1 = (first_open if first_open is not None else steps[-1]['time'])+1.0
        row['release_window'] = [round(t_place, 2), round(w1, 2)]
        row['release_translated'] = [(round(e['time'], 2), bool(e.get('rewritten')), cl(e['command'])) for e in gh
                                     if e['event'] == 'translate' and t_place <= e['time'] <= w1]
        row['release_stops'] = [(round(e['time'], 2), e['side'], cl(e['command'])) for e in cg if t_place <= e['time'] <= w1]
        row['release_squeeze'] = [(round(e['time'], 2), e['applied'], cl(e['command'])) for e in gh
                                  if e['event'] == 'squeeze' and t_place <= e['time'] <= w1]
        row['place_squeeze'] = [(round(e['time'], 2), e['applied'], cl(e['command'])) for e in gh if e['event'] == 'squeeze' and e['time'] >= t_place]
        row['place_rewritten'] = [(round(e['time'], 2), cl(e['command'])) for e in gh if e['event'] == 'translate' and e.get('rewritten') and e['time'] >= t_place]
        row['place_stops'] = [(round(e['time'], 2), e['side'], cl(e['command'])) for e in cg if e['time'] >= t_place]
        done = json.load(open(loop/'done.json')) if (loop/'done.json').exists() else {}
        dt = done.get('done_time', f.get('done_time'))
        row['end_reason'] = f.get('end_reason')
        row['done_time'] = None if dt is None else round(dt, 2)
        row['closed_at_done'] = None if dt is None else at(dt)['hands_closed']
        row['hand_n_at_done'] = None if dt is None else [round(x, 1) for x in (at(dt)['box_contact']['left_n'], at(dt)['box_contact']['right_n'])]
        fr = f['frozen']
        row['judge_cut'] = {'success': fr['cut']['success'], 'link': fr['cut']['link'], 'check': fr['cut']['check'], 'reason': fr['cut']['reason']}
        row['judge_tail'] = {'success': fr['tail']['success'], 'link': fr['tail']['link'], 'check': fr['tail']['check']}
        row['settled'] = f['stages']['settled']
        row['six_class'] = six.get(k)
        out.append(row)
        print(json.dumps(row, ensure_ascii=False))
    json.dump(out, open(a.out, 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
