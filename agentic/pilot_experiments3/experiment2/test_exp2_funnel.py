"""Pilot batch 3, experiment 2, offline: every stage of the funnel, the observation-time rule and the drop timing on
toy episodes (no simulator, no model, no run folders).

    python -m pytest agentic/pilot_experiments3/experiment2/test_exp2_funnel.py
"""
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
for _p in (HERE.parents[2], HERE.parents[1]/'scripts', HERE.parents[1]/'pilot_experiments2'/'experiment5',
           HERE.parents[1]/'pilot_experiments2'/'experiment4', HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import exp2_funnel as f  # noqa: E402

T = f.thresholds()
DT = .02
REST = .85
LAYER = {'name': 'shelf_target_layer', 'min': [1.8, -.3, .6], 'max': [2.2, .3, .62],
         'oriented': {'center': [2., 0., .62], 'yaw_deg': 0., 'size': [.4, .6]}}


def step(t, closed=(False, False), z=REST, x=0., gap=.45, left=0., right=0., arena=None):
    s = {'time': t, 'hands_closed': list(closed), 'wrist_pos': [[x-.1, gap/2, z], [x-.1, -gap/2, z]],
         'root_quat': [1., 0., 0., 0.], 'objects': [{'name': 'box', 'position': [x, 0., z], 'yaw_deg': 0.}],
         'box_contact': {'left_n': left, 'right_n': right}}
    if arena is not None:
        s['arena_success'] = arena
    return s


def command(i, kind, t0, t1, src, **cmd):
    c = {'index': i, 'type': kind, 'time': t0, 'command': {'type': kind, **cmd}, 'source_call': i,
         'end': {'time': t1, 'status': 'completed'}}
    if kind == 'hand_pose':
        c['target'] = {'wrists': {'left': {'position': [0, 0, cmd.get('z', REST)]}, 'right': {'position': [0, 0, cmd.get('z', REST)]}}}
        c['measured'] = {'wrists': {'left': {'position': [0, 0, cmd.get('z0', REST)]}, 'right': {'position': [0, 0, cmd.get('z0', REST)]}}}
    return c, {'call': i, 'ladder': {'step': 1, 'source': src}}


GRASP = {'event': 'reference plan', 'stage': 'grasp', 'items': ['hands', 'hands', 'hands', 'hand', 'hands', 'hands', 'stance', 'stance']}
CARRY = {'event': 'reference plan', 'stage': 'carry', 'items': ['stance']}
PLACE = {'event': 'reference plan', 'stage': 'place',
         'items': ['stance', 'stance', 'stance', 'hands', 'hands', 'hand', 'hands', 'stance', 'hand', 'hand']}
APPROACH = {'event': 'reference plan', 'stage': 'approach', 'items': ['stance']}


def episode(timeline, commands, summary=None, ladder=()):
    """timeline: list of (t0, t1, kwargs for step) segments, sampled every DT."""
    steps = []
    for t0, t1, kw in timeline:
        t = t0
        while t < t1-1e-9:
            steps.append(step(round(t, 4), **(kw(t) if callable(kw) else kw)))
            t += DT
    cmds, calls = zip(*commands) if commands else ((), ())
    return {'steps': steps, 'commands': list(cmds), 'vlm': list(calls),
            'scene': {'objects': [{'name': 'box', 'position': [0., 0., REST], 'size': [.21]*3}, LAYER]},
            'summary': summary, 'ladder': list(ladder)}


CLOSED = (True, True)


def success_episode(done=30.):
    """Reach, close, lift, carry into the board region, put down on it, open, done."""
    tl = [(0., 2., {}),                                                     # reach
          (2., 3., dict(closed=CLOSED, gap=.33, left=15., right=15.)),      # closed, pressing
          (3., 6., dict(closed=CLOSED, z=REST+.15, gap=.33, left=18., right=18.)),   # lifted
          (6., 10., lambda t: dict(closed=CLOSED, z=REST+.15, x=2.*(t-6.)/4., gap=.33, left=18., right=18.)),  # carry
          (10., 12., dict(closed=CLOSED, z=.73, x=2., gap=.33, left=10., right=10., arena=True)),   # on the board
          (12., done+6., dict(z=.73, x=2., gap=.5, arena=True))]                                 # opened, kept
    cmds = [command(0, 'hand_pose', 0., 2., 'model', z=REST, z0=REST), command(1, 'hand', 2., 2.6, 'model', left='close', right='close'),
            command(2, 'hand_pose', 2.7, 3.2, 'model', z=REST+.15, z0=REST), command(3, 'hand_pose', 3.3, 4.5, 'reference'),
            command(4, 'walk', 4.6, 5.5, 'reference'), command(5, 'walk', 5.6, 10., 'reference'),
            command(6, 'hand', 12., 12.6, 'model', left='open', right='open')]
    return episode(tl, cmds, {'end_reason': 'commander_done'})


def test_success_passes_every_stage():
    e = success_episode()
    r = f.funnel(e, T, done_time=30., end_reason='commander_done')
    assert all(r['cumulative'][k] for k, _ in f.STAGES), r['cumulative']
    assert r['t_lift'] == pytest.approx(3.)
    assert r['carry_start'] == pytest.approx(4.6)
    assert r['settled_opening'] == pytest.approx(12.)


def test_done_before_five_seconds_still_counts_as_correctly_said():
    """The README's point: the model said done 1 s after opening; the whole log shows the box kept."""
    r = f.funnel(success_episode(), T, done_time=13., end_reason='commander_done')
    assert r['cumulative']['settled'] is True and r['cumulative']['said_done'] is True
    o = f.observation_time(success_episode(), T, 13.)
    assert not o['cut_enough'] and o['full_enough']


def test_observation_not_enough_is_neither():
    e = success_episode()
    e['steps'] = [s for s in e['steps'] if s['time'] <= 14.]          # log ends 2 s after the opening
    r = f.funnel(e, T, done_time=None, end_reason='command_budget')
    assert r['cumulative']['hands_off'] is True
    assert r['cumulative']['settled'] is None and r['cumulative']['said_done'] is None
    assert '观察时间不够 1' in f.count([r], 'settled')


def test_budget_end_never_said_done():
    r = f.funnel(success_episode(), T, done_time=None, end_reason='command_budget')
    assert r['cumulative']['settled'] is True and r['cumulative']['said_done'] is False


def test_done_before_the_release_is_not_correct():
    r = f.funnel(success_episode(), T, done_time=11., end_reason='commander_done')
    assert r['cumulative']['said_done'] is False


def test_popped_box_is_lifted_but_not_held_two_seconds():
    """Closing launches the box 15 cm for 0.3 s and it falls back onto the table (g0r00-like)."""
    tl = [(0., 2., {}), (2., 2.3, dict(closed=CLOSED, z=REST+.15)), (2.3, 8., dict(closed=CLOSED, z=REST+.002))]
    cmds = [command(0, 'hand_pose', 0., 2., 'model'), command(1, 'hand', 2., 2.6, 'model', left='close', right='close'),
            command(2, 'hand_pose', 2.7, 4., 'reference'), command(3, 'walk', 4.1, 8., 'reference')]
    r = f.funnel(episode(tl, cmds), T)
    c = r['cumulative']
    assert c['closed'] and c['lifted'] and not c['held_2s'] and not c['held_at_carry'] and not c['reached']


def test_dropped_during_carry_fails_stage_five_not_four():
    tl = [(0., 2., {}), (2., 3., dict(closed=CLOSED, gap=.33)), (3., 6., dict(closed=CLOSED, z=REST+.15, gap=.33, left=9., right=9.)),
          (6., 7., lambda t: dict(closed=CLOSED, z=REST+.15, x=(t-6.)*.3, gap=.33, left=1.5, right=1.5)),
          (7., 12., dict(closed=CLOSED, z=REST+.002, x=.3, gap=.3))]
    cmds = [command(0, 'hand_pose', 0., 2., 'model'), command(1, 'hand', 2., 2.6, 'model', left='close', right='close'),
            command(2, 'hand_pose', 2.7, 3.2, 'model', z=REST+.15, z0=REST), command(3, 'hand_pose', 3.3, 4.5, 'reference'),
            command(4, 'walk', 4.6, 5.5, 'reference'), command(5, 'walk', 5.6, 12., 'reference')]
    e = episode(tl, cmds, ladder=[GRASP, CARRY])
    c = f.funnel(e, T)['cumulative']
    assert c['held_2s'] and c['held_at_carry'] and not c['reached']
    d = f.drop_timing(e, T, {'failed_check': {'value': {'dropped_at': 7.0, 'fell_at': None}}})
    assert d['t_lift'] == pytest.approx(3.)
    assert d['force_lost_at'] == pytest.approx(7.)
    assert d['table_at'] == pytest.approx(7.)
    assert d['judge_dropped_command'].startswith('参考：搬运行走')
    assert d['grip_at'] == pytest.approx(2.98)
    assert d['grip']['gap_m'] == pytest.approx(.33) and d['grip']['left_n'] == pytest.approx(0.)
    assert d['at_lift']['left_n'] == pytest.approx(9.)
    assert d['before_lost']['left_n'] == pytest.approx(1.5)
    assert d['force_lost_05_at'] == pytest.approx(7.)
    assert d['reference_refused_before_drop'] == 0


def test_sustained_loss_ignores_a_flicker():
    steps = [step(i*DT, closed=CLOSED, left=0. if 10 <= i < 12 or i >= 40 else 5., right=0.)
             for i in range(80)]
    assert f.sustained_loss(steps, 1., .5) == pytest.approx(40*DT)


def test_labels_follow_the_reference_queue():
    cmds = [command(0, 'walk', 0., 1., 'reference'), command(1, 'hand_pose', 1., 2., 'model', z=REST, z0=REST),
            command(2, 'hand', 2., 2.5, 'model', left='close', right='close'),
            command(3, 'hand_pose', 2.6, 3., 'model', z=REST+.1, z0=REST), command(4, 'hand_pose', 3.1, 4., 'reference'),
            command(5, 'walk', 4.1, 5., 'reference'), command(6, 'turn', 5.1, 6., 'reference'),
            command(7, 'walk', 6.1, 7., 'reference'), command(8, 'hand_pose', 7.1, 8., 'reference'),
            command(9, 'walk', 8.1, 9., 'reference'), command(10, 'hand_pose', 9.1, 10., 'model', z=REST-.1, z0=REST),
            command(11, 'hand', 10.1, 10.5, 'model', left='open', right='open')]
    e = episode([(0., 11., {})], cmds, ladder=[APPROACH, GRASP, CARRY, CARRY, PLACE])
    names = [f.label(e, c) for c in e['commands']]
    # command 8 is the insert; the insert check returned nothing, so the walk after it is the walk in
    assert names == ['参考：走近', '模型：伸手（平移）', '模型：合手', '模型：伸手（抬起）', '参考：往身体收', '参考：后退',
                     '参考：搬运行走', '参考：搬运行走', '参考：调高度（insert）', '参考：走进货架', '模型：伸手（放低）', '模型：张手']
    e['commands'][7]['type'] = 'hand_pose'           # a carry item that lowers the box under the board above
    assert f.label(e, e['commands'][7]) == '参考：搬运中放低到层板下（carry height）'
    c, between = f.active(e, 4.05)
    assert c['index'] == 4 and between


def test_first_reach_moved():
    tl = [(0., 1., {}), (1., 3., dict(x=.02))]
    e = episode(tl, [command(0, 'hand_pose', 0., 1., 'model'), command(1, 'hand', 1.1, 1.6, 'model', left='close')])
    moved, yaw = f.first_reach_moved(e)
    assert moved == pytest.approx(.02) and yaw == pytest.approx(0.)


def test_endings():
    assert f.ending({'end_reason': 'commander_done'}) == '模型宣布完成'
    assert f.ending({'end_reason': 'command_budget'}) == '名额用完'
    assert f.ending(None) == 'Arena 结束'
    assert f.ending({'end_reason': 'arena_ended'}) == 'Arena 结束'


def test_cell_without_a_reference():
    """vision_codex / program_a: no ladder; stage 4 takes the first walk or turn after the lift, whoever sent it."""
    tl = [(0., 2., {}), (2., 3., dict(closed=CLOSED, gap=.33)), (3., 8., dict(closed=CLOSED, z=REST+.15, gap=.33, left=9., right=9.))]
    cmds = [command(0, 'hand_pose', 0., 2., 'model'), command(1, 'hand', 2., 2.6, 'model', left='close', right='close'),
            command(2, 'hand_pose', 2.7, 3.2, 'model', z=REST+.15, z0=REST), command(3, 'walk', 4., 6., 'model'),
            command(4, 'torso_pitch', 6.1, 7., 'model')]
    e = episode(tl, cmds)
    for call in e['vlm']:
        call['ladder'] = None
        call['source'] = 'program'
    r = f.funnel(e, T)
    assert r['carry_start'] == pytest.approx(4.) and r['cumulative']['held_at_carry']
    assert [f.label(e, c, r['t_lift']) for c in e['commands']] == [
        '程序：伸手（平移）', '程序：合手', '程序：伸手（抬起）', '程序：走路（拿着以后）', '程序：躯干前倾']


def test_hold_end_hands_open_vs_box_low():
    """Program B extras: holding ends by the hands opening, or by the box sinking under 5 cm with hands closed."""
    base = [(0., 2., {}), (2., 3., dict(closed=CLOSED, gap=.33)), (3., 6., dict(closed=CLOSED, z=REST+.15, gap=.33))]
    cmds = [command(0, 'hand_pose', 0., 2., 'model'), command(1, 'hand', 2., 2.6, 'model', left='close', right='close'),
            command(2, 'hand_pose', 2.7, 3.2, 'model', z=REST+.15, z0=REST), command(3, 'walk', 5., 9., 'model')]
    opened_ = episode(base+[(6., 9., dict(z=REST))], cmds)
    h = f.hold_end(opened_, T, 3.)
    assert h['at'] == pytest.approx(6.) and h['how'] == 'hands_open' and h['after_lift_s'] == pytest.approx(3.)
    assert h['command'].startswith('模型：走路（拿着以后）') and h['dz_after_1s_m'] == pytest.approx(0.)
    low = episode(base+[(6., 6.2, dict(closed=CLOSED, z=REST+.03)), (6.2, 6.4, dict(closed=CLOSED, z=REST+.15)),
                        (6.4, 9., dict(closed=CLOSED, z=REST+.01))], cmds)
    h = f.hold_end(low, T, 3.)
    assert h['at'] == pytest.approx(6.4) and h['how'] == 'box_low'     # the 0.2 s dip is not 0.5 s
    held = episode(base+[(6., 6.3, dict(z=REST))], cmds)                # under 0.5 s before the log ends
    assert f.hold_end(held, T, 3.) == {'held_to_end': True}
    assert f.hold_end(held, T, None) is None


def test_walk_split():
    tl = [(0., 2., {}), (2., 3., dict(closed=CLOSED, gap=.33)), (3., 6., dict(closed=CLOSED, z=REST+.15, gap=.33)),
          (6., 10., dict(z=REST))]
    cmds = [command(0, 'walk', 0., 1., 'model'), command(1, 'hand', 2., 2.6, 'model', left='close', right='close'),
            command(2, 'hand_pose', 2.7, 3.2, 'model', z=REST+.15, z0=REST), command(3, 'walk', 3.5, 4., 'model'),
            command(4, 'turn', 4.2, 5., 'model'), command(5, 'walk', 7., 8., 'model'), command(6, 'walk', 8.5, 8.6, 'model')]
    e = episode(tl, cmds)
    e['commands'][6]['end'] = {'time': 8.6, 'status': 'planner_refused'}
    w = f.walk_split(e, T, 3.)
    assert w == {'commands': 7, 'walk': 4, 'turn': 1, 'refused': 1, 'before': 1, 'holding': 2, 'after': 1,
                 'holding_walk': 1, 'holding_turn': 1, 'refused_before': 0, 'refused_holding': 0, 'refused_after': 1}
    assert f.walk_split(e, T, None)['before'] == 4


def _pose(i, t0, t1, target_x, now_x, root=(0., 0., .78)):
    c, call = command(i, 'hand_pose', t0, t1, 'model')
    c['target'] = {'wrists': {k: {'position': [target_x, y, 1.]} for k, y in (('left', .15), ('right', -.15))}}
    c['measured'] = {'root': list(root), 'wrists': {k: {'position': [now_x, y, 1.]} for k, y in (('left', .15), ('right', -.15))}}
    return c, call


def test_tucked_needs_five_cm_closer_before_the_first_walk():
    cmds = [_pose(0, 3.5, 4., .40, .42), _pose(1, 4.1, 5., .30, .40), command(2, 'walk', 5.1, 6., 'model')]
    e = episode([(0., 1., {})], cmds)
    assert f.tucked(e, 3.) is True
    e = episode([(0., 1., {})], [_pose(0, 3.5, 4., .40, .42), command(1, 'walk', 4.1, 5., 'model'), _pose(2, 5.1, 6., .30, .40)])
    assert f.tucked(e, 3.) is False             # the tuck comes after the first walk
    assert f.tucked(e, None) is None
    e = episode([(0., 1., {})], [_pose(0, 2., 2.5, .30, .40)])
    assert f.tucked(e, 3.) is False             # before the lift


def test_stance_required_counts_end_records(tmp_path):
    import json
    (tmp_path/'loop').mkdir()
    lines = [{'kind': 'start', 'index': 0, 'note': 'STANCE_REQUIRED'},
             {'kind': 'end', 'index': 0, 'status': 'planner_refused', 'error': 'HITCH refused: STANCE_REQUIRED: crouch'},
             {'kind': 'end', 'index': 1, 'status': 'completed'}]
    (tmp_path/'loop'/'commands.jsonl').write_text('\n'.join(json.dumps(x) for x in lines)+'\n')
    assert f.stance_required(tmp_path) == 1


def test_loss_class_order():
    walks = {'refused_holding': 0}
    held = {'held_to_end': False, 'at': 3.5}
    e = episode([(0., 1., {})], [command(0, 'walk', 4., 5., 'model')])
    assert f.loss_class(e, T, None, None, walks, False) == 1
    assert f.loss_class(e, T, 3., held, {'refused_holding': 2}, True) == 2
    assert f.loss_class(e, T, 3., held, {'refused_holding': 2}, False) == 3      # not held 2 s: not class 2
    assert f.loss_class(e, T, 3., {'held_to_end': True}, walks, True) == 6
    assert f.loss_class(e, T, 3., {'held_to_end': False, 'at': 4.5}, walks, True) == 4
    assert f.loss_class(e, T, 3., {'held_to_end': False, 'at': 5.2}, walks, True) == 4   # gap after the walk
    e = episode([(0., 1., {})], [command(0, 'walk', 4., 5., 'model'), command(1, 'pelvis_height', 5.5, 6., 'model')])
    assert f.loss_class(e, T, 3., {'held_to_end': False, 'at': 5.7}, walks, True) == 5
    e['commands'][0]['end'] = {'time': 5., 'status': 'planner_refused'}
    assert f.loss_class(e, T, 3., {'held_to_end': False, 'at': 5.7}, walks, True) == 3   # no executed walk


def test_fold45_and_layout():
    assert f.fold45(0.) == 0. and f.fold45(-38.7) == pytest.approx(38.7) and f.fold45(60.) == pytest.approx(30.)
    assert f.fold45(135.) == pytest.approx(45.)
    e = {'scene': {'objects': [{'name': 'box', 'position': [0., 0.9, .85], 'yaw_deg': 45., 'size': [.21]*3},
                               {'name': 'table', 'min': [-.4, -1., 0.], 'max': [.4, 1., .745]}]}}
    lay = f.layout(e)
    assert lay['edge'] == 'y+' and lay['edge_m'] == pytest.approx(.1)
    assert lay['margin_m'] == pytest.approx(.1-.105*2**.5)


def test_hand_position_in_pelvis_frame():
    tl = [(0., 2., {}), (2., 3., dict(closed=CLOSED, gap=.33)), (3., 6., dict(closed=CLOSED, z=REST+.15, gap=.33))]
    cmds = [_pose(0, 0., 1.9, .1, .2), command(1, 'hand', 2., 2.6, 'model', left='close', right='close')]
    h = f.hand_position(episode(tl, cmds), 3.)
    assert h['gap_m'] == pytest.approx(.33) and h['forward_m'] == pytest.approx(-.1) and h['left_m'] == pytest.approx(0.)
    assert h['face_deg'] == pytest.approx(0.) and h['target_gap_m'] == pytest.approx(.30)
    assert f.hand_position(episode(tl, cmds), None) is None
