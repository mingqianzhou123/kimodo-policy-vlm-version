"""Offline tests of experiment 7 (no simulator): the squat probe's command sequence, the step-1 table, the low-box
geometry and the launcher option."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
AGENTIC = HERE.parents[1]
sys.path.insert(0, str(AGENTIC))
sys.path.insert(0, str(AGENTIC/'scripts'))


def load(name):
    spec = importlib.util.spec_from_file_location(f'exp7_{name}', HERE/f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


scripted, table = load('exp7_scripted'), load('exp7_squat_table')
from kimodo_vla.agent.commands import validate, wrist_rotation  # noqa: E402


class FakeBody:
    """Carries out the probe's commands: the pelvis goes where it is told; a reach for a box centre at or above
    ``reach_floor(height, pitch)`` arrives exactly, 0.08 m above it lands 10 cm short, lower still is refused."""

    def __init__(self, reach_floor, fall_at=None):
        self.reach_floor, self.fall_at = reach_floor, fall_at
        self.t, self.height, self.pitch = 0., .78, 0.
        self.pelvis = [-1.6, -5.0]
        rest = wrist_rotation('left', [0, -1, 0], [1, 0, 0])
        self.wrists = {s: {'position': [-1.5, -4.8 if s == 'left' else -5.2, .75], 'rotation': rest if s == 'left' else
                           wrist_rotation('right', [0, 1, 0], [1, 0, 0])} for s in ('left', 'right')}
        self.commands, self.steps, self.last, self.index = [], [], None, 0

    def observation(self):
        wrists = {}
        for s, w in self.wrists.items():
            r = np.asarray(w['rotation'])
            wrists[s] = {'position': list(w['position']), 'palm': (-r[:, 1] if s == 'left' else r[:, 1]).tolist(), 'fingers': r[:, 0].tolist()}
        return {'time_s': self.t, 'robot': {'pelvis': self.pelvis+[self.height], 'heading_deg': 0., 'torso_pitch_deg': self.pitch,
                                            'wrists': wrists}, 'objects': [], 'last_command': self.last}

    def state(self):
        return {'root': self.pelvis+[self.height], 'pelvis_height_m': self.height, 'torso_pitch_deg': self.pitch,
                'wrists': {s: {'position': list(w['position']), 'rotation': np.asarray(w['rotation']).tolist()} for s, w in self.wrists.items()}}

    def step(self, seconds):
        for _ in range(int(round(seconds/.1))):
            self.t += .1
            fallen = self.fall_at is not None and self.t >= self.fall_at
            self.steps.append({'time': self.t, 'root_pos': self.pelvis+[self.height], 'tilt_deg': 2.+self.pitch/10,
                               'fallen': fallen, 'other_contacts_n': {},
                               'feet_pos': [[-1.6, -4.9, .03], [-1.6, -5.1, .03]]})

    def run(self, command):
        command = validate(command)
        i, self.index = self.index, self.index+1
        start = {'kind': 'start', 'index': i, 'type': command['type'], 'time': self.t, 'command': command, 'target': {},
                 'measured': self.state(), 'reference': self.state()}
        status, error = 'completed', None
        if command['type'] == 'pelvis_height':
            self.height = command['height_m']
            seconds = 1.5
        elif command['type'] == 'torso_pitch':
            self.pitch = command['pitch_deg']
            seconds = 1.5
        elif command['type'] == 'hand_pose':
            goals = {s: {'position': h['position'], 'rotation': wrist_rotation(s, h['palm'], h['fingers']).tolist()}
                     for s, h in command['hands'].items()}
            start['target'] = {'wrists': goals}
            z = np.mean([g['position'][2] for g in goals.values()])-table.WRIST_ABOVE_CENTRE
            floor = self.reach_floor(self.height, self.pitch)
            if z < floor-.08-1e-9:
                status, error, seconds = 'planner_refused', 'HITCH refused: out of reach', 0.
            else:
                short = 0. if z >= floor-1e-9 else .10
                for s, g in goals.items():
                    self.wrists[s] = {'position': (np.asarray(g['position'])+[0, 0, short]).tolist(), 'rotation': g['rotation']}
                seconds = 1.5
        else:
            seconds = .6
        self.commands.append(start)
        self.step(seconds)
        self.commands.append({'kind': 'end', 'index': i, 'type': command['type'], 'time': self.t, 'status': status,
                              'error': error, 'measured': self.state(), 'reference': self.state()})
        self.last = {'command': command, 'status': status}

    def play(self, probe, limit=200):
        for _ in range(limit):
            command = probe.next(self.observation())
            if command is None:
                return
            self.run(command)
        raise AssertionError('the probe did not end')

    def write(self, folder):
        (folder/'loop').mkdir(parents=True)
        (folder/'loop'/'commands.jsonl').write_text('\n'.join(json.dumps(c) for c in self.commands))
        (folder/'loop'/'steps.jsonl').write_text('\n'.join(json.dumps(s) for s in self.steps))


def floor_rule(height, pitch):
    """Lower pelvis and more lean reach lower (a made-up body for the test)."""
    return round(.45-(.78-height)*.5-pitch/45*.2, 3)


def test_probe_ladder_and_table(tmp_path):
    body = FakeBody(floor_rule)
    probe = scripted.SquatProbe(height_m=.50)
    body.play(probe)
    kinds = [c['type'] for c in body.commands if c['kind'] == 'start']
    assert kinds[:2] == ['walk', 'pelvis_height'] and kinds[-1] == 'pelvis_height' and kinds.count('torso_pitch') == 4   # 15, 30, 45, back to 0
    assert body.commands[0]['command'] == {'type': 'walk', 'forward_m': .05, 'left_m': 0.}   # collects the stance first
    body.write(tmp_path/'run')
    rows = table.cells(tmp_path/'run')
    assert [r['pitch_commanded'] for r in rows] == [0., 0., 15., 15., 30., 30., 45., 45.]
    assert [r['ahead_m'] for r in rows] == pytest.approx([.30, .45]*4)
    assert all(r['rest'] == 'completed' for r in rows)
    for r in rows:
        floor = floor_rule(.50, r['pitch_commanded'])
        expect = min((z for z in scripted.PROBE_BOX_Z if z >= floor-1e-9), default=None)
        assert r['lowest_box_z_arrived'] == pytest.approx(expect, abs=2e-3)
        assert r['height']['commanded'] == .50 and not r['fallen'] and r['stepped'] is False
        if r['first_not_arrived'] is not None:
            assert r['first_not_arrived']['why'] in ('planner_refused', 'not arrived')
    text = table.table(rows)
    assert text.count('\n') == 2+len(rows)-1


def test_probe_stops_a_ladder_at_the_first_failure_and_rests_hands_after_each():
    body = FakeBody(lambda h, p: .40)
    body.play(scripted.SquatProbe(height_m=.70, pitches_deg=(0, 15)))
    sequence = []
    for c in body.commands:
        if c['kind'] != 'start' or c['type'] not in ('hand_pose', 'torso_pitch'):
            continue
        if c['type'] == 'torso_pitch':
            sequence.append(('lean', c['command']['pitch_deg']))
            continue
        z, ahead = table.box_z_of(c['target']), table.box_ahead_of(c['target'], -1.6)
        sequence.append((z, ahead) if table.is_rung(z, ahead) else 'rest')
    # each ladder: 0.555, 0.405 arrive; 0.33 lands short (ladder stops); then the hands rest; near box first, then far
    ladder = lambda d: [(.555, d), (.405, d), (.33, d), 'rest']
    assert sequence == ladder(.30)+ladder(.45)+[('lean', 15.)]+ladder(.30)+ladder(.45)+[('lean', 0.)]


def test_table_reads_a_refused_first_rung(tmp_path):
    body = FakeBody(lambda h, p: .80)   # everything out of reach: every ladder is refused at its first rung
    body.play(scripted.SquatProbe(height_m=.70, pitches_deg=(0,)))
    folder = tmp_path/'run'
    body.write(folder)
    rows = table.cells(folder)
    assert len(rows) == 2 and all(r['first_not_arrived']['why'] == 'planner_refused' for r in rows)
    assert all(r['first_not_arrived']['box_z'] == pytest.approx(.555) for r in rows)
    assert '0.555：规划器拒收，原因没记' in table.table(rows)


def test_probe_needs_the_start_facing_x():
    body = FakeBody(floor_rule)
    obs = body.observation()
    obs['robot']['heading_deg'] = 30.
    with pytest.raises(ValueError):
        scripted.SquatProbe().next(obs)


def test_stand_still_holds_then_ends():
    s = scripted.StandStill(hold_s=1.0)
    assert s.next({'time_s': 3.0}) == scripted.HOLD
    assert s.next({'time_s': 3.6}) == scripted.HOLD
    assert s.next({'time_s': 4.1}) is None


def test_low_box_geometry():
    from arena.low_box import check_spec, ground_gap, moved_origin, stand_bounds, stand_pose
    spec = check_spec({'stand_top_m': .30, 'shift_m': .45})
    origin = moved_origin([-.50, -4.6, .745], spec)
    assert origin == pytest.approx([-.95, -4.6, .302])
    centre = stand_pose(origin, spec)
    low, high = stand_bounds(centre, spec)
    assert low == pytest.approx([-1.10, -4.75, 0.]) and high == pytest.approx([-.80, -4.45, .30])
    assert stand_pose(moved_origin([-.5, -4.6, .745], check_spec({'stand_top_m': 0., 'shift_m': .45})),
                      check_spec({'stand_top_m': 0., 'shift_m': .45})) is None
    assert ground_gap([0, 0, 0], [1, 1, 1], [2, 0, 0], [3, 1, 1]) == pytest.approx(1.)
    assert ground_gap([0, 0, 0], [1, 1, 1], [.5, .5, 0], [3, 1, 1]) == 0.
    column = check_spec({'stand_top_m': .30, 'shift_m': .45, 'stand_side_m': .10})   # second round: 0.10 m column
    low, high = stand_bounds(stand_pose(origin, column), column)
    assert low == pytest.approx([-1.0, -4.65, 0.]) and high == pytest.approx([-.90, -4.55, .30])
    for bad in ({'stand_top_m': -.1, 'shift_m': .45}, {'stand_top_m': .3, 'shift_m': 1.5},
                {'stand_top_m': .3, 'shift_m': .45, 'stand_side_m': .04}):
        with pytest.raises(ValueError):
            check_spec(bad)


def test_launcher_low_box_option(tmp_path):
    from run_oracle import parse_args
    config = tmp_path/'c.json'
    config.write_text('{}')
    base = ['--run-id', 'x', '--command-loop', str(config), '--commander', 'c', '--task', 'pp_box']
    assert parse_args(base).low_box is None
    assert parse_args(base+['--low-box', '.3', '.45']).low_box == [.3, .45]
    # off by default: without --low-box-side the stand spec handed to the simulator is byte-for-byte the first round's
    from run_oracle import low_box_spec
    first = parse_args(base+['--low-box', '.3', '.45'])
    assert first.low_box_side is None and not first.log_knees
    assert json.dumps(low_box_spec(first)) == json.dumps({'stand_top_m': .3, 'shift_m': .45})
    second = parse_args(base+['--low-box', '.3', '.45', '--low-box-side', '.10', '--log-knees'])
    assert low_box_spec(second) == {'stand_top_m': .3, 'shift_m': .45, 'stand_side_m': .10} and second.log_knees
    with pytest.raises(ValueError):
        parse_args(base+['--low-box-side', '.10'])
    with pytest.raises(ValueError):
        parse_args(base+['--low-box', '.3', '.45', '--low-box-side', '.02'])
    with pytest.raises(ValueError):
        parse_args(base+['--low-box', '.9', '.45'])
    with pytest.raises(ValueError):
        parse_args(['--run-id', 'x', '--command-loop', str(config), '--commander', 'c', '--task', 'sit_sofa', '--low-box', '.3', '.45'])


def test_harness_loads():
    from kimodo_vla.agent.commander import load_config
    probe = load_config(HERE/'exp7_probe_harness.json')
    assert probe['budgets']['max_commands'] == 140
    assert {'squat_h070', 'squat_h060', 'squat_h050', 'squat_h045', 'squat_h040', 'stand_still', 'scripted_hitch_main2',
            'codex_gpt'} <= set(probe['commanders'])
    main = load_config(HERE/'exp7_harness.json')
    assert main['budgets']['max_commands'] == 40   # the probe's wider budget stays in the probe's file


def low_observation(pelvis, box_z=.405):
    rest = wrist_rotation('left', [0, -1, 0], [1, 0, 0])
    wrists = {s: {'position': [pelvis[0]+.3, pelvis[1]+(.15 if s == 'left' else -.15), .45], 'palm': [0, -1 if s == 'left' else 1, 0],
                  'fingers': [1, 0, 0]} for s in ('left', 'right')}
    return {'time_s': 0., 'robot': {'pelvis': list(pelvis)+[.78], 'heading_deg': 0., 'torso_pitch_deg': 0., 'wrists': wrists},
            'objects': [{'name': 'box', 'position': [-.95, -4.6, box_z], 'quat_wxyz': [1, 0, 0, 0], 'yaw_deg': 0.}],
            'last_command': {'status': 'completed', 'command': {'type': 'walk'}}}


def test_low_pick_reference_sequence():
    options = json.loads((AGENTIC/'pilot_experiments2'/'experiment3'/'exp3_harness.json').read_text())['commanders']['scripted_hitch_main2']['options']
    s = scripted.LowPickScript('pp_box', squat_height_m=.55, lean_deg=30., low_stance_m=.45, **options)
    first = s.next(low_observation([-1.6, -5.0]))
    assert first['type'] == 'walk' and first['forward_m'] == pytest.approx(.20) and first['left_m'] == pytest.approx(.40)
    at = low_observation([-1.40, -4.6])
    kinds = []
    for _ in range(11):
        c = s.next(at)
        validate(c)
        kinds.append(c['type'])
        if c['type'] == 'hand_pose' and len(kinds) == 3:   # 'over': beside the box, above its grasp height
            z = np.mean([h['position'][2] for h in c['hands'].values()])
            assert z == pytest.approx(.405+table.WRIST_ABOVE_CENTRE+s.over_m, abs=1e-6)
    assert kinds == ['pelvis_height', 'torso_pitch', 'hand_pose', 'hand_pose', 'hand', 'hand_pose', 'hand_pose',
                     'torso_pitch', 'pelvis_height', 'hand_pose', 'walk']
    assert s.stage == 'grasp'


def main2_options():
    return json.loads((AGENTIC/'pilot_experiments2'/'experiment3'/'exp3_harness.json').read_text())['commanders']['scripted_hitch_main2']['options']


def test_low_pick_defaults_are_step_one_start():
    s = scripted.LowPickScript('pp_box', **main2_options())
    assert (s.squat_height_m, s.lean_deg, s.low_stance_m) == (.45, 0., .30)
    first = s.next(low_observation([-1.6, -5.0]))
    assert first['type'] == 'walk' and first['forward_m'] == pytest.approx(.35) and first['left_m'] == pytest.approx(.40)
    at = low_observation([-1.25, -4.6])
    kinds = []
    for _ in range(9):
        c = s.next(at)
        validate(c)
        kinds.append(c['type'])
    # no lean command at all: the planner leans the torso by itself at 0.45 (step 1)
    assert kinds == ['pelvis_height', 'hand_pose', 'hand_pose', 'hand', 'hand_pose', 'hand_pose', 'pelvis_height', 'hand_pose', 'walk']
    assert s.stage == 'grasp'


def test_squat_at_stance_walks_squats_stands_and_ends():
    s = scripted.SquatAtStance('pp_box', **main2_options())
    first = s.next(low_observation([-1.6, -5.0]))
    assert first['type'] == 'walk' and first['forward_m'] == pytest.approx(.35)
    at = low_observation([-1.25, -4.6])
    seq = []
    for _ in range(20):
        c = s.next(at)
        if c is None:
            break
        validate(c)
        seq.append(c)
    assert [c['type'] for c in seq] == ['pelvis_height']+['hand']*4+['pelvis_height']+['hand']*4
    assert seq[0]['height_m'] == .45 and seq[5]['height_m'] == .76
    assert all(c == scripted.HOLD for c in seq if c['type'] == 'hand')   # hands stay open, never reach


def write_scene_run(folder, moved=0., touch=None, squat=False, push=0., knees=False):
    (folder/'loop').mkdir(parents=True)
    stand = {'centre': [-1.0, -4.6, .15], 'min': [-1.15, -4.75, 0.], 'max': [-.85, -4.45, .30], 'top_z': .30, 'side_m': .30,
             'table_gap_m': .209, 'shelf_gap_m': .5}
    (folder/'low-box.json').write_text(json.dumps({'spec': {'stand_top_m': .30, 'shift_m': .45, 'stand_side_m': .30},
                                                   'arena_placed': {}, 'moved_origin': [-1.0, -4.6, .302], 'stand': stand}))
    steps = []
    for k in range(50):
        box = [-1.0+moved*k/49, -4.6, .407]
        back = push*min(max(k-20, 0), 10)/10   # pushed back during the squat (2.0-3.0 s)
        at = [-1.6, -5.0] if k < 15 else [-1.3-back, -4.6]   # walked to the stance by 1.5 s
        steps.append({'time': .1*k, 'root_pos': [*at, .78 if k < 20 or k > 35 else .45], 'tilt_deg': 3., 'fallen': False,
                      'arena_success': False, 'other_contacts_n': ({touch: 30.} if touch and k == 30 else {}),
                      'box_contact': {'robot_other_n': 0.}, 'feet_pos': [[-1.3-back, -4.5, .03], [-1.3-back, -4.7, .03]],
                      **({'knees_pos': [[-1.2, -4.5, .30], [-1.2, -4.7, .30]]} if knees else {}),
                      'objects': [{'name': 'box', 'position': box, 'yaw_deg': 0., 'quat_wxyz': [1, 0, 0, 0]}]})
    (folder/'loop'/'steps.jsonl').write_text('\n'.join(json.dumps(s) for s in steps))
    commands = []
    if squat:
        m = {'root': [-1.30, -4.6, .78], 'pelvis_height_m': .78}
        commands = [{'kind': 'start', 'index': 0, 'type': 'pelvis_height', 'time': 2., 'command': {'type': 'pelvis_height', 'height_m': .45}, 'measured': m},
                    {'kind': 'end', 'index': 0, 'type': 'pelvis_height', 'time': 3.4, 'status': 'completed', 'error': None, 'measured': {**m, 'pelvis_height_m': .45}}]
        commands = [{'kind': 'end', 'index': -1, 'type': 'walk', 'time': 1.5, 'status': 'completed', 'error': None,
                     'measured': {'root': [-1.25, -4.61, .78]}}]+commands
    (folder/'loop'/'commands.jsonl').write_text('\n'.join(json.dumps(c) for c in commands))


def test_scene_check_lines(tmp_path):
    check = load('exp7_scene_check')
    write_scene_run(tmp_path/'still')
    write_scene_run(tmp_path/'moved', moved=.02)
    write_scene_run(tmp_path/'knee', touch='left_knee_link', squat=True)
    rows = {r['run']: r for r in (check.check(tmp_path/n) for n in ('still', 'moved', 'knee'))}
    assert check.verdict(rows['still']) == [] and rows['still']['start_gap_m'] == pytest.approx(np.hypot(.45, .25))
    assert any('箱子移动' in b for b in check.verdict(rows['moved']))
    assert any('left_knee_link' in b for b in check.verdict(rows['knee']))
    assert rows['knee']['squat_box_ahead_m'] == pytest.approx(.30) and rows['knee']['squat'][0]['status'] == 'completed'
    text = check.table(list(rows.values()))
    assert text.count('\n') == 4 and '不过' in text
    # second round: knee clearances, stance error, pushed back
    write_scene_run(tmp_path/'clear', squat=True, knees=True)
    write_scene_run(tmp_path/'pushed', squat=True, push=.40, knees=True)
    clear, pushed = check.check(tmp_path/'clear'), check.check(tmp_path/'pushed')
    assert check.verdict(clear) == []
    assert clear['stance_errors_m'][0] == pytest.approx([-.05, -.01]) and clear['stance_error_at_squat_m'] == pytest.approx([0., 0.])
    k = clear['knees_squat']
    assert k['column_face_x_m'] == pytest.approx(.05) and k['column_3d_m'] == pytest.approx(.05)
    assert k['box_side_m'] == pytest.approx(.095) and k['box_bottom_above_m'] == pytest.approx(.407-.105-.30)
    reasons = check.verdict(pushed)
    assert any('骨盆水平挪' in b for b in reasons) and any('脚挪' in b for b in reasons)
    assert pushed['squat_pelvis_moved_m'] == pytest.approx(.40) and pushed['squat_feet_moved_m'] == pytest.approx(.40)
    assert check.knee_table([clear, pushed]).count('\n') == 3


def test_scene_harness_entries():
    from kimodo_vla.agent.commander import load_config
    main = load_config(HERE/'exp7_harness.json')
    assert main['commanders']['squat_at_stance']['name'] == 'SquatAtStance'
    o = main['commanders']['scripted_lowpick']['options']
    assert (o['squat_height_m'], o['lean_deg'], o['low_stance_m']) == (.5, 0., .4)   # the 0.555 tier (12-11)
    assert 'stance_tol_m' not in o


def test_option_b_cells_read_by_the_table(tmp_path):
    """Step 2 second round, option B: no stand, lean 0, box 0.35 / 0.40 m ahead, rungs 0.555 / 0.405 / 0.33."""
    from kimodo_vla.agent.commander import load_config
    probe = load_config(HERE/'exp7_probe_harness.json')['commanders']
    o = probe['reach_far_h050']['options']
    assert (o['height_m'], o['pitches_deg'], o['ahead_m'], o['box_z_m']) == (.50, [0], [.35, .40], [.555, .405, .33])
    assert probe['reach_far_h045']['options']['height_m'] == .45
    body = FakeBody(lambda h, p: .40)
    body.play(scripted.SquatProbe(**o))
    body.write(tmp_path/'run')
    rows = table.cells(tmp_path/'run')
    assert [r['ahead_m'] for r in rows] == pytest.approx([.35, .40])
    assert all(r['lowest_box_z_arrived'] == pytest.approx(.405, abs=2e-3) for r in rows)
    main = load_config(HERE/'exp7_harness.json')['commanders']
    assert main['squat_at_stance_050']['options']['squat_height_m'] == .50
    assert main['squat_at_stance']['options']['squat_height_m'] == .45


def test_stance_tolerance_option_and_t045_entry():
    """0.555 tier (12-11): the walk to the stance stops within stance_tol_m; default 0.04 as before."""
    off = low_observation([-1.28, -4.6])   # 3 cm short of the 0.30 m stance (box at x -0.95)
    assert scripted.SquatAtStance('pp_box', **main2_options()).next(off)['type'] == 'pelvis_height'
    tight = scripted.SquatAtStance('pp_box', **main2_options(), stance_tol_m=.02).next(low_observation([-1.28, -4.6]))
    assert tight['type'] == 'walk' and tight['forward_m'] == pytest.approx(.03)
    from kimodo_vla.agent.commander import load_config
    o = load_config(HERE/'exp7_harness.json')['commanders']['squat_at_stance_t045']['options']
    assert (o['squat_height_m'], o['low_stance_m'], o['stance_tol_m']) == (.5, .4, .02)


def test_face_box_turns_and_grasps_square_to_the_box():
    """face_box (12-11, step 3): turn to the box face nearest +x; the grasp is the +x grasp turned with it."""
    yaw = np.radians(30.)
    quat = [float(np.cos(yaw/2)), 0., 0., float(np.sin(yaw/2))]

    def obs(pelvis, heading_deg):
        o = low_observation(pelvis, box_z=.555)
        o['robot']['heading_deg'] = heading_deg
        o['objects'][0].update(quat_wxyz=quat, yaw_deg=30.)
        return o
    s = scripted.LowPickScript('pp_box', **main2_options(), squat_height_m=.5, low_stance_m=.4, face_box=True)
    first = s.next(obs([-1.6, -5.0], 0.))
    assert first['type'] == 'turn' and first['left_deg'] == pytest.approx(30.)
    box = np.array([-.95, -4.6])
    stance = box-.4*np.array([np.cos(yaw), np.sin(yaw)])
    assert s.next(obs(list(stance), 30.))['type'] == 'pelvis_height'
    over = s.next(obs(list(stance), 30.))
    validate(over)
    left, right = (np.asarray(over['hands'][k]['position']) for k in ('left', 'right'))
    across = (left-right)[:2]/np.linalg.norm((left-right)[:2])
    assert across == pytest.approx([-np.sin(yaw), np.cos(yaw)], abs=1e-6)   # jaws square to the turned box
    mid = (left+right)[:2]/2-box
    assert abs(float(np.dot(mid, across))) < 1e-6   # centred on the box
    assert over['hands']['left']['palm'] == pytest.approx([np.sin(yaw), -np.cos(yaw), 0.], abs=1e-6)
    # the same box faced from +x (face_box off) is gripped on two rear faces instead
    plain = scripted.LowPickScript('pp_box', **main2_options(), squat_height_m=.5, low_stance_m=.4)
    assert plain.approach_yaw(obs([-1.6, -5.0], 0.)['objects'][0]) == 0.


def test_stand_steps_rise_in_stages_regripping_between():
    s = scripted.LowPickScript('pp_box', **main2_options(), stand_steps_m=[.58, .66, .76])
    s.next(low_observation([-1.6, -5.0]))
    at = low_observation([-1.25, -4.6])
    kinds = [s.next(at) for _ in range(13)]
    heights = [c['height_m'] for c in kinds if c['type'] == 'pelvis_height']
    assert heights == [.45, .58, .66, .76]
    i = [k for k, c in enumerate(kinds) if c['type'] == 'pelvis_height']
    assert all(kinds[j+1]['type'] == 'hand_pose' and 'palm' not in kinds[j+1]['hands']['left'] for j in i[1:3])


def test_approach_back_lines_up_before_walking_in():
    s = scripted.LowPickScript('pp_box', **main2_options(), low_stance_m=.4, approach_back_m=.35)
    first = s.next(low_observation([-1.6, -5.0]))   # box at (-0.95, -4.6): line-up point (-1.70, -4.6)
    assert first['type'] == 'walk' and first['forward_m'] == pytest.approx(-.10) and first['left_m'] == pytest.approx(.40)
    nxt = s.next(low_observation([-1.70, -4.6]))
    assert nxt['type'] == 'walk' and nxt['forward_m'] == pytest.approx(.35) and nxt['left_m'] == pytest.approx(0.)
    assert s.next(low_observation([-1.35, -4.6]))['type'] == 'pelvis_height'


def test_open_extra_widens_only_the_open_hands():
    base = scripted.LowPickScript('pp_box', **main2_options())
    wide = scripted.LowPickScript('pp_box', **main2_options(), open_extra_m=.04)
    o = low_observation([-1.25, -4.6])
    for key, extra in (('over', .08), ('pre', .08), ('squeeze', 0.)):
        a, b = (s.both(key)(o, 1.)['hands'] for s in (base, wide))
        gap = lambda h: h['left']['position'][1]-h['right']['position'][1]
        assert gap(b)-gap(a) == pytest.approx(extra)


def test_clear_m_picks_the_next_face_when_the_shelf_is_in_the_way():
    def obs(shelf_min_y):
        o = low_observation([-1.6, -5.0])
        o['objects'] += [{'name': 'table', 'kind': 'region', 'min': [-.3, -6.2, 0.], 'max': [.4, -3.8, .75]},
                         {'name': 'shelf', 'kind': 'region', 'min': [-2.6, shelf_min_y, 0.], 'max': [-1.1, shelf_min_y+.9, 2.]}]
        return o
    opts = dict(**main2_options(), low_stance_m=.4, approach_back_m=.35, face_box=True, clear_m=.4)
    far = scripted.LowPickScript('pp_box', **opts)
    far.next(obs(-3.5))   # box at (-0.95, -4.6): shelf 1.1 m away
    assert far.face_turn == 0
    near = scripted.LowPickScript('pp_box', **opts)
    first = near.next(obs(-4.45))   # shelf beside the +x stance (0.15 m off it); the +90 deg face is clear
    assert near.face_turn == 1 and first['type'] == 'turn' and first['left_deg'] == pytest.approx(90.)
    off = scripted.LowPickScript('pp_box', **{**opts, 'clear_m': None})
    off.next(obs(-4.45))
    assert off.face_turn == 0
