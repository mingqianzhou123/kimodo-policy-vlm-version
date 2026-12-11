"""Experiment 6 (DoubleDesk) without the simulator: seeds, configuration, the reference's commands, the readings."""
import json
from pathlib import Path

import numpy as np
import pytest

from exp6_check import bar_readings, readings, summarize, wilson
from exp6_eval_episodes import FORMAL_REPEATS, official_episodes
from exp6_scripted import DeskScript, LookScript, facing_yaw, near_edge
from kimodo_vla.agent.commander import ScriptedCommander, load_config, load_prompt
from kimodo_vla.agent.commands import validate

HERE = Path(__file__).resolve().parent
HARNESS = HERE/'exp6_harness.json'


def region(name, low, high, **extra):
    low, high = np.asarray(low, float), np.asarray(high, float)
    return {'name': name, 'kind': 'region', 'min': low.tolist(), 'max': high.tolist(), 'center': ((low+high)/2).tolist(),
            'size': (high-low).tolist(), **extra}


def quat_yaw(deg):
    r = np.radians(deg)/2
    return [float(np.cos(r)), 0., 0., float(np.sin(r))]


def observation(pelvis=(-3.7, -2.2), heading=0., hammer=(-2.9, -3.08, .7605), hammer_yaw=-90., wrist=None, last=None):
    objects = [{'name': 'hammer', 'kind': 'object', 'position': list(hammer), 'link_position': list(hammer),
                'quat_wxyz': quat_yaw(hammer_yaw), 'yaw_deg': hammer_yaw, 'size': [.128, .322, .026]},
               region('hammer_table', [-3.80, -3.69, 0.], [-1.33, -2.93, .7455]),
               region('basket_table', [-3.80, -.60, 0.], [-1.33, .20, .745]),
               region('basket', [-3.10, -.35, .745], [-2.50, .05, .915]),
               region('basket_goal', [-3.10, -.35, .745], [-2.50, .05, .915])]
    wrist = wrist or [pelvis[0]+.25, pelvis[1]-.2, .9]
    w = {'position': list(wrist), 'palm': [0., 0., -1.], 'fingers': [1., 0., 0.]}
    return {'robot': {'pelvis': [pelvis[0], pelvis[1], .78], 'heading_deg': heading, 'wrists': {'left': w, 'right': w}},
            'objects': objects, 'last_command': last}


def test_development_seeds_are_not_evaluation_episodes():
    task = load_config(HARNESS)['tasks']['dd_basket']
    seeds = set(task['dev_seeds'])|set(task['check_seeds'])
    assert not set(task['dev_seeds'])&set(task['check_seeds'])
    every = official_episodes()
    assert len(every) == 60
    assert not seeds & {e['group_seed'] for e in every}
    assert not seeds & {e['episode_seed'] for e in every}


def test_formal_episodes_fixed_by_rule():
    chosen = official_episodes(FORMAL_REPEATS)
    assert len(chosen) == 30
    assert {(e['group_seed'], e['repeat_idx']) for e in chosen} == {(g, r) for g in (0, 1, 2) for r in range(10)}
    assert all(e['task'] == 'dd_basket' for e in chosen)


def test_harness_extends_experiment_3_without_changing_it():
    config = load_config(HARNESS)
    base = load_config(HERE.parents[1]/'pilot_experiments2'/'experiment3'/'exp3_harness.json')
    assert set(base['tasks']) < set(config['tasks'])
    for name, spec in base['commanders'].items():
        assert {k: v for k, v in config['commanders'][name].items() if k != '_dir'} == {k: v for k, v in spec.items() if k != '_dir'}
    assert config['budgets'] == base['budgets'] and config['limits'] == base['limits'] and config['planner'] == base['planner']
    for name in ('look_dd', 'scripted_dd', 'scripted_dd_lift'):
        spec = config['commanders'][name]
        assert spec['close_amount'] == {'right': 0.6} and spec['planner'] == {'name': 'hitch'}
        commander = ScriptedCommander.from_file(Path(spec['_dir'])/spec['file'], spec['name'],
                                                {**spec.get('options', {}), 'task': 'dd_basket'}, config['limits'])
        assert commander.script is not None
    for name, height in (('scripted_dd_s12', .12), ('scripted_dd_s16', .16)):
        spec = config['commanders'][name]
        assert spec['planner'] == {'name': 'hitch', 'walk_swing_height_m': height}
        assert {k: v for k, v in spec.items() if k not in ('planner', '_about')} == \
            {k: v for k, v in config['commanders']['scripted_dd'].items() if k not in ('planner', '_about')}
    codex = config['commanders']['codex_dd']
    exp5 = load_config(HERE.parents[1]/'pilot_experiments2'/'experiment5'/'exp5_harness.json')['commanders']['codex_gpt']
    same = ('kind', 'limits', 'planner', 'backend', 'max_tokens', 'api')
    bare = lambda spec: {k: ({i: j for i, j in v.items() if i != '_about'} if isinstance(v, dict) else v)
                         for k, v in spec.items() if k in same}
    assert bare(codex) == bare(exp5)
    assert (Path(codex['_dir'])/codex['page']).resolve() == (Path(exp5['_dir'])/exp5['page']).resolve()
    assert codex['close_amount'] == {'left': 0.6, 'right': 0.6}
    # the second Codex cell: codex_dd item for item except the page, whose prompt differs from the frozen one in one sentence
    p2 = config['commanders']['codex_dd_p2']
    assert bare(p2) == bare(codex) and p2['close_amount'] == codex['close_amount']
    frozen = load_prompt(Path(codex['_dir'])/codex['page'])
    new = load_prompt(Path(p2['_dir'])/p2['page'])
    old_line = 'To hold an object between two hands, put the palms against opposite faces of it and close both hands.'
    new_line = 'An object can be held with one hand or with both hands, by closing the hand or hands on it.'
    assert frozen.count(old_line) == 1 and old_line not in new
    assert new == frozen.replace(old_line, new_line)


def test_faces_the_hammer_table_then_walks_to_the_first_batch_stance():
    script = DeskScript()
    obs = observation()
    assert facing_yaw(obs['objects'][1], obs['robot']['pelvis'][:2]) == pytest.approx(-90.)
    first = script.next(obs)
    assert first == {'type': 'turn', 'left_deg': pytest.approx(-90.)}
    obs = observation(heading=-90.)
    walk = script.next(obs)
    assert walk['type'] == 'walk'
    stance = script.stance(obs, -90.)
    # facing -y: the near edge at y -2.93; the first batch's rule: the grasping wrist 0.25 m ahead of the pelvis, the
    # pelvis never nearer the edge than 0.19 m, then 0.05 m back
    assert near_edge(obs['objects'][1], -90.) == pytest.approx(2.93)
    wrist_ahead = -script.grasp(obs, -90.)['grip'][1]-2.93
    assert stance[1] == pytest.approx(-2.93-min(wrist_ahead-.25, -.19)+.05, abs=1e-6)
    assert stance[1]-(-2.93) >= .24-1e-9
    # the grip point 0.20 m to the robot's right (robot's left is +x when facing -y)
    grip = script.grasp(obs, -90.)['grip_point']
    assert grip[0]-stance[0] == pytest.approx(-.20, abs=1e-6)


def test_grasp_route_is_right_hand_only_and_valid():
    script = DeskScript()
    script.next(observation())
    stance = script.stance(observation(heading=-90.), -90.)
    obs = observation(pelvis=stance, heading=-90.)
    commands = []
    for _ in range(8):
        c = script.next(obs)
        if c is None:
            break
        commands.append(c)
    kinds = [c['type'] for c in commands]
    assert kinds == ['hand', 'hand_pose', 'hand_pose', 'hand_pose', 'hand', 'hand_pose', 'hand_pose', 'walk']
    assert commands[0] == {'type': 'hand', 'right': 'open'} and commands[4] == {'type': 'hand', 'right': 'close'}
    for c in commands:
        if c['type'] == 'hand_pose':
            assert set(c['hands']) == {'right'}
        validate(c, load_config(HARNESS)['limits'], pelvis=obs['robot']['pelvis'])
    via, pre, grip, lift = (np.asarray(commands[i]['hands']['right']['position']) for i in (1, 2, 3, 6))
    assert pre[2]-grip[2] == pytest.approx(.08) and lift[2]-grip[2] == pytest.approx(.20)
    assert -via[1] <= 2.93+1e-6        # over the table's near edge (facing -y), not past it
    assert commands[-1] == {'type': 'walk', 'forward_m': -.3, 'left_m': 0.}


def test_lift_stage_stops_and_refused_reach_stops():
    script = DeskScript(stop_after='lift')
    script.next(observation())
    stance = script.stance(observation(heading=-90.), -90.)
    obs = observation(pelvis=stance, heading=-90.)
    commands = [script.next(obs) for _ in range(9)]
    assert commands[7]['type'] == 'hand_pose' and commands[7]['duration_s'] == 2.0 and commands[8] is None
    refused = DeskScript()
    assert refused.next(observation(last={'status': 'planner_refused', 'command': {'type': 'hand_pose'}})) is None


def test_carry_turns_in_steps_then_stands_the_hammer_over_the_basket():
    script = DeskScript()
    script.stage = 'lifted'
    obs = observation(pelvis=(-2.9, -2.4), heading=-90., hammer=(-2.9, -2.75, .96))
    turn = script.next(obs)
    assert turn['type'] == 'turn' and abs(turn['left_deg']) == pytest.approx(45.)   # 180 degrees, 45 at a time
    obs = observation(pelvis=(-2.8, -2.4), heading=90., hammer=(-2.8, -2.05, .96))
    walk = script.next(obs)
    # hammer 0.35 m ahead of the pelvis; the basket centre at y -0.15 would want the pelvis at -0.50, but the pelvis
    # stays 0.19 m short of the table's edge (y -0.60): -0.79; capped at 0.9 m per walk
    assert walk['type'] == 'walk' and walk['forward_m'] == pytest.approx(.9) and abs(walk['left_m']) < 1e-6
    obs = observation(pelvis=(-2.8, -.79), heading=90., hammer=(-2.8, -.44, .96), wrist=[-2.8, -.40, 1.])
    place = script.next(obs)
    assert place['type'] == 'hand_pose' and set(place['hands']) == {'right'}
    # the wrist moves by the hammer's offset to (basket centre, rim + 0.06)
    assert np.allclose(np.asarray(place['hands']['right']['position'])-[-2.8, -.40, 1.], [0., -.15+.44, .915+.06-.96])
    obs = observation(pelvis=(-2.8, -.79), heading=90., hammer=(-2.8, -.15, .975), wrist=[-2.8, -.11, 1.])
    assert script.next(obs) == {'type': 'hand', 'right': 'open'}                     # over the centre: no extra step
    rest = [script.next(obs) for _ in range(12)]
    assert rest[0]['type'] == 'hand_pose'                                            # hand off
    assert rest[1:11] == [{'type': 'hand', 'right': 'open'}]*10                      # 6 s standing after release
    assert rest[11]['type'] == 'walk' and script.next(obs) is None


def test_hammer_raised_clear_of_the_basket_before_carrying():
    script = DeskScript()
    # lying flat (size z 0.026): lowest point 0.013 below its centre; basket top 0.915 + 0.05 clearance
    low = observation(pelvis=(-2.9, -2.4), heading=-90., hammer=(-2.9, -2.75, .96), wrist=[-2.9, -2.7, 1.])
    up = script.raise_for_carry(low)
    assert up['hands']['right']['position'][2] == pytest.approx(1.+.915+.05-(.96-.013))
    high = observation(pelvis=(-2.9, -2.4), heading=-90., hammer=(-2.9, -2.75, 1.05), wrist=[-2.9, -2.7, 1.1])
    assert script.raise_for_carry(high) is None
    # never more than carry_raise_max_m
    floor = observation(pelvis=(-2.9, -2.4), heading=-90., hammer=(-2.9, -2.75, .5), wrist=[-2.9, -2.7, .6])
    assert script.raise_for_carry(floor)['hands']['right']['position'][2] == pytest.approx(.9)


def test_drop_point_is_inside_the_turned_basket_nearest_the_hammer():
    script = DeskScript()
    obs = observation(pelvis=(-2.8, -.79), heading=90., hammer=(-2.8, -.44, .96))
    basket = next(o for o in obs['objects'] if o['name'] == 'basket')
    basket['oriented'] = {'center': [-2.8, -.15, .83], 'yaw_deg': 30., 'size': [.6, .4, .15]}
    point = script.drop_point(obs)
    yaw = np.radians(30.)
    local = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])@(point-[-2.8, -.15])
    assert np.all(np.abs(local) <= [.18+1e-9, .08+1e-9])           # 12 cm in from every wall
    assert np.isclose(np.abs(local[1]), .08)                          # on the near (shrunk) edge, toward the hammer
    assert np.linalg.norm(point-[-2.8, -.44]) < np.linalg.norm(np.array([-2.8, -.15])-[-2.8, -.44])
    basket['oriented'] = {'center': [-2.8, -.15, .83], 'yaw_deg': 0., 'size': [.6, .4, .15]}
    inside = {**obs, 'objects': [{**o, 'position': [-2.75, -.12, .96]} if o['name'] == 'hammer' else o for o in obs['objects']]}
    assert np.allclose(script.drop_point(inside), [-2.75, -.12])      # already over the inner area: stays


def test_steps_closer_once_when_the_hammer_is_not_inside_the_basket():
    script = DeskScript()
    # basket y -0.35..0.05 (axis-aligned), table edge y -0.60; the hammer stopped 1 cm short of the near wall (93009)
    obs = observation(pelvis=(-2.8, -.90), heading=90., hammer=(-2.8, -.36, .975), wrist=[-2.8, -.32, 1.])
    walk = script.step_closer(obs)
    # the drop point is the basket's centre (no turned box): 0.21 m ahead, but the pelvis stays 0.12 m off the edge
    assert walk == {'type': 'walk', 'forward_m': pytest.approx(.18), 'left_m': pytest.approx(0., abs=1e-9)}
    again = script.over_basket_again(obs)
    assert again['type'] == 'hand_pose'
    assert script.step_closer(obs) is None                          # once only
    # far enough inside: nothing
    fresh = DeskScript()
    assert fresh.step_closer(observation(pelvis=(-2.8, -.79), heading=90., hammer=(-2.8, -.20, .975))) is None
    assert fresh.over_basket_again(observation()) is None
    # a short shortfall still asks for the planner's smallest walk (0.08 m)
    near = observation(pelvis=(-2.8, -.80), heading=90., hammer=(-2.8, -.16, .975))
    basket = next(o for o in near['objects'] if o['name'] == 'basket')
    basket['oriented'] = {'center': [-2.8, -.15, .83], 'yaw_deg': 0., 'size': [.6, .4, .15]}
    near['objects'] = [{**o, 'position': [-2.8, -.31, .975]} if o['name'] == 'hammer' else o for o in near['objects']]
    step = DeskScript().step_closer(near)                            # 4 cm inside; drop point 8 cm in from the wall
    assert step['forward_m'] == pytest.approx(.08) and abs(step['left_m']) < 1e-9
    # already at the table edge limit: no walk
    tight = observation(pelvis=(-2.8, -.72), heading=90., hammer=(-2.8, -.36, .975))
    assert DeskScript().step_closer(tight) is None


def test_look_script_closes_and_opens_the_right_hand():
    script, obs = LookScript(), observation()
    kinds = [script.next(obs) for _ in range(6)]
    assert [k and k['type'] for k in kinds] == ['walk', 'turn', 'turn', 'hand', 'hand', None]


def write_run(tmp, steps, commands, success=True):
    run = tmp/'p3e6dev-dd_basket-scripted_dd-t-s93000'
    (run/'loop').mkdir(parents=True)
    (run/'loop'/'steps.jsonl').write_text(''.join(json.dumps(s)+'\n' for s in steps))
    (run/'loop'/'commands.jsonl').write_text(''.join(json.dumps(c)+'\n' for c in commands))
    (run/'loop'/'scene.json').write_text(json.dumps({'objects': [region('basket_goal', [-3.1, -.35, .745], [-2.5, .05, .915])]}))
    (run/'episode.json').write_text(json.dumps({'success': success, 'failure_reason': 'success' if success else 'timeout'}))
    return run


def test_readings_kept_and_stage(tmp_path):
    steps = []
    for i in range(1000):
        t = i*.02
        closed = 4. <= t < 10.
        z = .76 if t < 5 else .96 if t < 10 else .80
        xy = (-2.9, -3.0) if t < 7 else (-2.8, -.15)
        steps.append({'time': t, 'hands_closed': [False, closed], 'objects': [{'name': 'hammer', 'position': [*xy, z]}],
                      'hammer_contact': {'left_n': 0., 'right_n': 5. if closed else 0.}, 'fallen': False,
                      **({'arena_success': t >= 9.} if i % 5 == 0 else {})})
    commands = [{'kind': 'start', 'index': 0, 'type': 'hand', 'time': 4., 'command': {'type': 'hand', 'right': 'close'}},
                {'kind': 'start', 'index': 1, 'type': 'hand', 'time': 10., 'command': {'type': 'hand', 'right': 'open'}}]
    r = readings(write_run(tmp_path, steps, commands))
    assert r['stage'] == 'kept' and r['kept'] is True
    assert r['arena']['first_s'] == pytest.approx(9.) and r['arena']['held_then'] is True
    assert r['lift_m'] == pytest.approx(.2)
    assert summarize([r])['kept'][0] == 1


def test_readings_dropped_on_the_way(tmp_path):
    steps = [{'time': i*.02, 'hands_closed': [False, i*.02 >= 4.], 'fallen': False,
              'objects': [{'name': 'hammer', 'position': [-2.9, -3.0, .96 if 5 <= i*.02 < 6 else .1 if i*.02 >= 6 else .76]}],
              'hammer_contact': {'left_n': 0., 'right_n': 0.}, **({'arena_success': False} if i % 5 == 0 else {})}
             for i in range(500)]
    commands = [{'kind': 'start', 'index': 0, 'type': 'hand', 'time': 4., 'command': {'type': 'hand', 'right': 'close'}}]
    r = readings(write_run(tmp_path, steps, commands, success=False))
    assert r['stage'] == 'lifted' and r['kept'] is None and r['opened_s'] is None


def test_bar_readings():
    t = json.loads((HERE/'exp6_thresholds.json').read_text())
    steps = [{'time': i*.1, 'root_pos': [-3., y, .78], 'tilt_deg': 30. if abs(y+1.52) < .1 else 3., 'fallen': False}
             for i, y in enumerate(np.linspace(-2.6, -.8, 19))]
    steps[8]['bar_contact'] = {'left_ankle_roll_link': 40.}
    r = bar_readings(steps, {}, t)
    assert r['cross_max_tilt_deg'] == 30. and r['tripped'] is True and r['contact_bodies'] == ['left_ankle_roll_link']
    assert r['fell_at_bar'] is None
    steps[-1]['fallen'] = True   # fell at the basket table, outside the bar's zone
    assert bar_readings(steps, {}, t)['fell_at_bar'] is False
    old = [{k: v for k, v in s.items() if k != 'bar_contact'} for s in steps]   # runs before the sensor
    assert bar_readings(old, {}, t)['contact_max_n'] is None


def test_wilson():
    assert wilson(27, 30) == pytest.approx([.744, .965], abs=1e-3)
    assert wilson(0, 0) is None


def test_readings_follow_the_hand_that_closed_and_cut_at_done(tmp_path):
    steps = []
    for i in range(1000):
        t = i*.02
        closed = 4. <= t < 10.
        z = .76 if t < 5 else .96 if t < 10 else .80
        xy = (-2.9, -3.0) if t < 7 else (-2.8, -.15)
        steps.append({'time': t, 'hands_closed': [closed, False], 'objects': [{'name': 'hammer', 'position': [*xy, z]}],
                      'hammer_contact': {'left_n': 5. if closed else 0., 'right_n': 0.}, 'fallen': False,
                      **({'arena_success': t >= 9.} if i % 5 == 0 else {})})
    commands = [{'kind': 'start', 'index': 0, 'type': 'hand', 'time': 4., 'command': {'type': 'hand', 'left': 'close'}},
                {'kind': 'start', 'index': 1, 'type': 'hand', 'time': 6., 'command': {'type': 'hand', 'right': 'open'}},
                {'kind': 'start', 'index': 2, 'type': 'hand', 'time': 10., 'command': {'type': 'hand', 'left': 'open'}},
                {'kind': 'start', 'index': 3, 'type': 'done', 'time': 11., 'command': {'type': 'done'}}]
    run = write_run(tmp_path, steps, commands)
    (run/'loop'/'done.json').write_text(json.dumps({'done_time': 11., 'done_tail_s': 6.}))
    whole, cut = readings(run), readings(run, cut=True)
    assert whole['hand'] == 'left' and whole['opened_s'] == pytest.approx(10.)
    assert whole['kept'] is True and whole['stage'] == 'kept' and whole['done_s'] == pytest.approx(11.)
    assert cut['kept'] is None and cut['stage'] == 'released' and cut['arena']['success'] is True
