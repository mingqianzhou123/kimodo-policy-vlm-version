"""Pilot batch 3, experiment 5: placed start at the reference's stance, same grasp segment, readings."""
import copy
import json
from pathlib import Path
import sys

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
AGENTIC = HERE.parents[1]
for p in (AGENTIC.parent, AGENTIC, AGENTIC/'scripts', AGENTIC/'pilot_experiments2'/'experiment3', HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from kimodo_vla.agent.commander import load_config  # noqa: E402
from kimodo_vla.agent.commands import validate  # noqa: E402

CONFIG = HERE/'p3e5_harness.json'
BOX = {'name': 'box', 'position': [-.5, -4.8, .85], 'quat_wxyz': [1, 0, 0, 0], 'yaw_deg': 0., 'size': [.21]*3}
TABLE = {'name': 'table', 'min': [-.641, -6.24, 0.], 'max': [.12, -3.76, .745]}


def observation(pelvis):
    return {'robot': {'pelvis': list(pelvis), 'heading_deg': 0.}, 'objects': [copy.deepcopy(BOX), copy.deepcopy(TABLE)]}


def test_config_adds_one_commander_with_the_hold_options():
    config = load_config(CONFIG)
    base = load_config(AGENTIC/'pilot_experiments2'/'experiment3'/'exp3_harness.json')
    spec = config['commanders']['placed_hold']
    assert spec['options'] == base['commanders']['scripted_hitch_hold']['options']
    assert spec['planner'] == {'name': 'hitch'}
    assert Path(spec['_dir']) == HERE and (HERE/spec['file']).is_file()
    # everything else is experiment 3's
    for key in ('tasks', 'budgets', 'limits', 'planner'):
        assert config[key] == base[key]
    assert set(config['commanders']) == set(base['commanders']) | {'placed_hold'}


def test_hold_segment_is_the_main_lines_up_to_the_tuck():
    base = load_config(AGENTIC/'pilot_experiments2'/'experiment3'/'exp3_harness.json')['commanders']
    hold, main = base['scripted_hitch_hold']['options'], base['scripted_hitch_main2']['options']
    for key in ('stance_closer_m', 'min_clearance', 'tuck_m'):
        assert hold[key] == main[key]


def test_placed_script_issues_the_references_grasp_without_moving():
    from exp3_scripted import TaskScript
    from p3e5_placed import PlacedHoldScript
    options = load_config(CONFIG)['commanders']['placed_hold']['options']
    placed = PlacedHoldScript('pp_box', **options)
    stance = placed.start_stance({'objects': [BOX, TABLE]})
    reference = TaskScript('pp_box', **options)
    assert stance == pytest.approx(reference.final_stance(observation([0, 0, .78]), BOX))
    # standing exactly at the stance, the reference itself would not move either: same commands
    at = observation([stance[0], stance[1], .78])
    ours = [placed.next(copy.deepcopy(at)) for _ in range(9)]
    theirs = [reference.next(copy.deepcopy(at)) for _ in range(9)]
    assert ours == theirs
    types = [c['type'] for c in ours[:8]]
    assert types == ['hand_pose']*3+['hand']+['hand_pose']*4 and ours[8] is None
    assert ours[3] == {'type': 'hand', 'left': 'close', 'right': 'close'} and ours[7]['duration_s'] == 2.0
    for c in ours[:8]:
        validate(c, pelvis=at['robot']['pelvis'])
    # settled a few cm off the stance: the reference would walk (or step back), the placed start never does
    off = observation([stance[0]+.05, stance[1]+.07, .78])
    assert reference.__class__('pp_box', **options).next(copy.deepcopy(off))['type'] == 'walk'
    moved = [PlacedHoldScript('pp_box', **options).next(copy.deepcopy(off))['type']]
    assert moved == ['hand_pose']


def test_simulator_hook_loads_the_same_rule():
    from arena.stance_start import load_script, stance_observation
    script = load_script({'config': str(CONFIG), 'commander': 'placed_hold'}, 'pp_box')
    xy = script.start_stance(stance_observation(BOX['position'], TABLE))
    # the first batch's stance moved back 5 cm and 5 cm left, 8 cm closer, but no closer than 0.17 + 0.02 m to the edge
    assert np.allclose(xy, [-.641-.12-.05-.02, -4.8+.05], atol=1e-9)


def test_mcnemar_and_threshold():
    from p3e5_readings import mcnemar_exact, paired
    assert mcnemar_exact(0, 0) == 1.
    assert mcnemar_exact(10, 0) == pytest.approx(2/1024)
    assert mcnemar_exact(3, 3) == 1.
    a = {f'g0r{i:02d}': {'held_after_hold': i < 20} for i in range(30)}
    b = {f'g0r{i:02d}': {'held_after_hold': i < 5} for i in range(30)}
    r = paired(a, b, 'held_after_hold')
    assert (r['n'], r['a_yes'], r['b_yes'], r['only_a'], r['only_b']) == (30, 20, 5, 15, 0)
    assert r['diff_pp'] == pytest.approx(50.) and r['past_threshold']
    b2 = {k: {'held_after_hold': v['held_after_hold'] or k in ('g0r20', 'g0r21')} for k, v in a.items()}
    assert not paired(a, b2, 'held_after_hold')['past_threshold']


def write_episode(run, lifted=True, drop=False, refuse_pre=False):
    loop = run/'loop'
    loop.mkdir(parents=True)
    (run/'episode.json').write_text(json.dumps({'success': False, 'failure_reason': None}))
    (run/'start-at-stance.json').write_text(json.dumps({'stance_xy': [-.83, -4.75]}))
    (loop/'scene.json').write_text(json.dumps({'objects': [{'name': 'box', 'position': [-.5, -4.8, .85], 'size': [.21]*3}]}))
    names = ['hand_pose']*3+['hand']+['hand_pose']*4
    commands, t = [], 1.
    for i, kind in enumerate(names):
        command = {'type': 'hand', 'left': 'close', 'right': 'close'} if kind == 'hand' else {'type': 'hand_pose'}
        start = {'kind': 'start', 'index': i, 'type': kind, 'time': t, 'command': command,
                 'measured': {'root': [-.82, -4.75, .78], 'yaw_deg': 0.}, 'target': {}}
        status = 'planner_refused' if refuse_pre and i == 2 else 'completed'
        err = {'left_wrist_m': .02, 'right_wrist_m': .03} if i == 2 else {}
        commands += [start, {'kind': 'end', 'index': i, 'type': kind, 'time': t+1., 'status': status, 'measured_error': err}]
        t += 1.
        if refuse_pre and i == 2:
            break
    with (loop/'commands.jsonl').open('w') as f:
        for c in commands:
            f.write(json.dumps(c)+'\n')
    with (loop/'steps.jsonl').open('w') as f:
        for k in range(0, 100):
            tm = k*.1
            root = [-.82-(.03 if 1.5 <= tm <= 3.5 else 0.), -4.75, .78]
            z = .85+(.10 if tm >= 6. and lifted else 0.)
            x = -.5+(.02 if 2. <= tm < 4. else 0.)
            wrists = [[-.6, -4.65, z], [-.6, -4.95, z]]
            if drop and tm >= 8.:
                z = .85
            f.write(json.dumps({'time': tm, 'root_pos': root, 'root_quat': [1, 0, 0, 0], 'wrist_pos': wrists, 'fallen': False,
                                'objects': [{'name': 'box', 'position': [x, -4.8, z]}],
                                'box_contact': {'left_n': 10., 'right_n': 12.}})+'\n')


def test_readings_on_a_synthetic_episode(tmp_path):
    from p3e5_readings import readings
    run = tmp_path/'p3e5dev-pp_box-placed_hold-x-s90000'
    write_episode(run)
    r = readings(run)
    assert r['played'] and r['planner_took_all'] and r['segment_complete'] and r['walk_or_turn_commands'] == 0
    assert r['start_off_stance_m'] == pytest.approx(.01)
    assert r['wrist_max_m'] == pytest.approx(.03) and r['wrists_arrived']
    assert r['root_back_m'] == pytest.approx(.03)
    assert r['box_moved_before_close_m'] == pytest.approx(.02) and r['box_disturbed']
    assert r['lifted'] and r['held_after_hold']
    dropped = tmp_path/'p3e5dev-pp_box-placed_hold-x-s90001'
    write_episode(dropped, drop=True)
    r = readings(dropped)
    assert r['lifted'] and not r['held_after_hold']
    refused = tmp_path/'p3e5dev-pp_box-placed_hold-x-s90002'
    write_episode(refused, refuse_pre=True)
    r = readings(refused)
    assert not r['planner_took_all'] and not r['segment_complete'] and not r['wrists_arrived']
    assert not r['lifted'] and not r['held_after_hold']
    assert readings(tmp_path/'missing') == {'run': 'missing', 'played': False}
