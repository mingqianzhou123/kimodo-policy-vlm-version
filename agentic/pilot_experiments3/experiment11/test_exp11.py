"""Experiment 3-11: unit tests of the two switches (kimodo_vla/agent/contact_guard.py, the kinematic planner's grip
hold, the loop's switch plumbing) and of the replay source. No simulator, no HITCH (a fake helper)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from kimodo_vla.agent.contact_guard import (ARM_JOINT_NAMES, GRIP_INWARD_M, ContactGuard, held_object, pressed,
                                            translate_both)
from kimodo_vla.agent.kinematic import KinematicPlanner
from kimodo_vla.core.types import G1_JOINT_NAMES

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from exp11_replay import ReplayCommander, read_commands, source_for  # noqa: E402

LEFT = [G1_JOINT_NAMES.index(n) for n in ARM_JOINT_NAMES['left']]
RIGHT = [G1_JOINT_NAMES.index(n) for n in ARM_JOINT_NAMES['right']]
REACH = {'index': 4, 'type': 'hand_pose', 'wrist_targets': {'left': [.4, .2, .9], 'right': [.4, -.2, .9]}}


# ---- stop on contact --------------------------------------------------------------------------------------------
def armed(guard, t=0.):
    """Open hands touching nothing long enough to be armed (0.2 s at 50 Hz, plus one step for an opening)."""
    for k in range(guard.rearm_steps+1):
        guard.observe(t+.02*k, None, [False, False], [0., 0.], np.zeros(29))
    assert guard.armed == {'left': True, 'right': True}
    return t+.02*(guard.rearm_steps+1)


def test_guard_stops_only_the_open_hand_that_presses(tmp_path):
    guard = ContactGuard(3., log_path=tmp_path/'g.jsonl')
    t = armed(guard)
    planned = np.linspace(-1, 1, 29)
    measured = np.full(29, .5)
    # below the touch line and the threshold: nothing
    assert guard.observe(t, REACH, [False, False], [.04, 0.], measured) == []
    assert np.array_equal(guard.apply(REACH, planned), planned)
    # the right hand runs into something: only its arm is held at the measured joints; the left goes on with the plan
    stops = guard.observe(t+.02, REACH, [False, False], [0., 3.5], measured, wrists=[[.3, .2, .9], [.35, -.2, .9]])
    assert [s['side'] for s in stops] == ['right'] and stops[0]['to_target_m'] == pytest.approx(.05)
    out = guard.apply(REACH, planned)
    assert np.allclose(out[RIGHT], .5) and np.array_equal(out[LEFT], planned[LEFT])
    others = [i for i in range(29) if i not in RIGHT]
    assert np.array_equal(out[others], planned[others])
    # the held values do not follow later measurements
    guard.observe(t+.04, REACH, [False, False], [0., 9.], np.full(29, -.3))
    assert np.allclose(guard.apply(REACH, planned)[RIGHT], .5)
    assert [json.loads(x)['event'] for x in (tmp_path/'g.jsonl').read_text().splitlines()] == \
        ['rearmed', 'rearmed', 'stop', 'disarmed']


def test_guard_ignores_closed_hands_and_other_commands():
    guard = ContactGuard(3.)
    t = armed(guard)
    q = np.zeros(29)
    assert guard.observe(t, REACH, [True, True], [50., 50.], q) == []           # closed hands are never stopped
    t = armed(guard, t+1.)
    for other in ({'index': 4, 'type': 'hand', 'wrist_targets': {}}, None):
        assert guard.observe(t, other, [False, False], [50., 50.], q) == []   # only during a hand_pose
    assert guard.stopped == []


def test_guard_ends_with_its_command():
    guard = ContactGuard(3.)
    t = armed(guard)
    planned, measured = np.zeros(29), np.ones(29)
    guard.observe(t, REACH, [False, False], [5., 0.], measured)
    assert np.allclose(guard.apply(REACH, planned)[LEFT], 1.)
    # the next command (a close) plays its own rows; a later hand_pose starts with both arms free
    assert np.array_equal(guard.apply({'index': 5, 'type': 'hand'}, planned), planned)
    assert np.array_equal(guard.apply({**REACH, 'index': 6}, planned), planned)
    assert guard.stopped == []


def test_guard_holds_frames_already_decoded():
    guard = ContactGuard(3.)
    t = armed(guard)
    guard.observe(t, REACH, [False, False], [0., 4.], np.full(29, .7))
    frames = [np.zeros(29), np.zeros(29)]
    guard.hold_frames(['right'], frames, G1_JOINT_NAMES)
    assert all(np.allclose(f[RIGHT], .7) and np.allclose(f[LEFT], 0.) for f in frames)
    # another joint order (Arena/HEFT order): by name
    order = list(reversed(G1_JOINT_NAMES))
    frame = np.zeros(29)
    guard.hold_frames(['right'], [frame], order)
    assert all(frame[order.index(n)] == pytest.approx(.7) for n in ARM_JOINT_NAMES['right'])


def test_guard_is_armed_only_after_0_2_s_touching_nothing(tmp_path):
    guard = ContactGuard(1., log_path=tmp_path/'g.jsonl', dt=.02)
    assert guard.rearm_steps == 10
    q = np.zeros(29)
    t = iter(np.arange(0, 20, .02))
    # a fresh guard is not armed: no history of 0.2 s clear yet
    assert guard.observe(next(t), REACH, [False, False], [0., 5.], q) == []
    # a hand already pressing on something when a command starts: not stopped, however long it presses
    lean = {'index': 7, 'type': 'hand_pose', 'wrist_targets': {'right': [.3, -.2, .7]}}
    for _ in range(30):
        assert guard.observe(next(t), lean, [False, False], [0., 11.], q) == []
    # 9 steps clear: still not armed; a light touch restarts the count; 10 clear steps arm it
    for _ in range(9):
        guard.observe(next(t), lean, [False, False], [0., 0.], q)
    assert not guard.armed['right']
    guard.observe(next(t), lean, [False, False], [0., .3], q)
    for _ in range(10):
        guard.observe(next(t), lean, [False, False], [0., 0.], q)
    assert guard.armed['right']
    # armed: the step it runs into something stops it (the check uses the state from before the step)
    assert [s['side'] for s in guard.observe(next(t), lean, [False, False], [0., 2.], q)] == ['right']
    assert not guard.armed['right']
    # stopped and still touching: the commander's next hand_pose is not stopped (it can push on)
    push = {'index': 8, 'type': 'hand_pose', 'wrist_targets': {'right': [.35, -.2, .7]}}
    assert guard.observe(next(t), push, [False, False], [0., 6.], q) == [] and guard.stopped == []
    # a hand closed on the box and then opened: off until 0.2 s clear (the carry script's retract)
    for _ in range(10):
        guard.observe(next(t), None, [False, True], [0., 0.], q)       # closed in the air: counts as clear
    assert guard.armed['right']
    guard.observe(next(t), {'index': 9, 'type': 'hand'}, [False, False], [0., 0.], q)   # opened: disarmed
    assert not guard.armed['right']
    retract = {'index': 10, 'type': 'hand_pose', 'wrist_targets': {'right': [.2, -.2, 1.]}}
    for _ in range(5):
        assert guard.observe(next(t), retract, [False, False], [0., 4.], q) == []
    # the left hand, never touching, armed since step 10: stopped when it runs into something
    reach = {'index': 11, 'type': 'hand_pose', 'wrist_targets': {'left': [.4, .2, .9]}}
    assert [s['side'] for s in guard.observe(next(t), reach, [False, False], [2., 0.], q)] == ['left']
    log = [json.loads(x) for x in (tmp_path/'g.jsonl').read_text().splitlines()]
    assert [(e['event'], e['side'], e.get('why')) for e in log] == [
        ('rearmed', 'left', None), ('rearmed', 'right', None), ('stop', 'right', None), ('disarmed', 'right', 'touching'),
        ('rearmed', 'right', None), ('disarmed', 'right', 'opened'), ('stop', 'left', None), ('disarmed', 'left', 'touching')]
    assert log[0]['steps'] == 10 and len(guard.events) == 2


def test_guard_logs_how_far_the_hand_came_from_the_command_start():
    guard = ContactGuard(1.)
    t = armed(guard)
    q = np.zeros(29)
    guard.observe(t, REACH, [False, False], [0., 0.], q, wrists=[[.3, .2, .9], [.3, -.2, .9]])
    stop = guard.observe(t+.02, REACH, [False, False], [0., 2.], q, wrists=[[.3, .2, .9], [.305, -.2, .9]])[0]
    assert stop['from_start_m'] == pytest.approx(.005) and stop['event'] == 'stop'
    guard.observe(t+.04, {**REACH, 'index': 5}, [False, False], [0., 0.], q, wrists=[[.3, .2, .9], [.5, -.2, .9]])
    stop = guard.observe(t+.06, {**REACH, 'index': 5}, [False, False], [2., 0.], q, wrists=[[.32, .2, .9], [.5, -.2, .9]])[0]
    assert stop['from_start_m'] == pytest.approx(.02)


# ---- grip hold: geometry ----------------------------------------------------------------------------------------
def test_pressed_and_translate_both():
    wrists = [[0., .15, .9], [0., -.15, .9]]
    p = pressed(wrists, .035)
    assert p['left'] == pytest.approx([0, .115, .9]) and p['right'] == pytest.approx([0, -.115, .9])
    rot = [np.eye(3), np.eye(3)]
    goals = {'left': {'position': [0, .15, 1.0], 'rotation': np.eye(3)},
             'right': {'position': [0, -.15, 1.0], 'rotation': np.eye(3)}}
    new, record = translate_both(goals, wrists, rot, .035)
    assert new['left']['position'] == pytest.approx([0, .115, 1.0]) and new['right']['position'] == pytest.approx([0, -.115, 1.0])
    assert not record['rewritten']
    # a single hand named: both move by its displacement
    new, record = translate_both({'right': {'position': [.1, -.15, .9], 'rotation': np.eye(3)}}, wrists, rot, .035)
    assert new['left']['position'] == pytest.approx([.1, .115, .9]) and not record['rewritten']
    # apart (more than 2 cm) or turned: still only the mean translation, logged as rewritten
    apart = {'left': {'position': [0, .25, .9], 'rotation': np.eye(3)}, 'right': {'position': [0, -.15, .9], 'rotation': np.eye(3)}}
    new, record = translate_both(apart, wrists, rot, .035)
    assert record['rewritten'] and new['left']['position'] == pytest.approx([0, .165, .9])
    assert np.linalg.norm(np.subtract(new['left']['position'], new['right']['position'])) == pytest.approx(.23)
    turned = {'left': {'position': [0, .15, .9], 'rotation': Rotation.from_euler('z', 40, degrees=True).as_matrix()}}
    new, record = translate_both(turned, wrists, rot, .035)
    assert record['rewritten'] and np.allclose(new['left']['rotation'], np.eye(3))


def test_held_object():
    both = {'left': {'objects': ['cracker_box']}, 'right': {'objects': ['cracker_box', 'world']}}
    assert held_object(both, [True, True]) == 'cracker_box'
    assert held_object(both, [True, False]) is None                       # one hand holding: no effect
    assert held_object({'left': {'objects': ['world']}, 'right': {'objects': ['cracker_box']}}, [True, True]) is None
    assert held_object(None, [True, True]) is None
    assert GRIP_INWARD_M == pytest.approx(.035)


# ---- grip hold in the planner -------------------------------------------------------------------------------------
class FakeClient:
    def __init__(self):
        self.messages = []

    def plan(self, message):
        self.messages.append(message)
        world = np.repeat(np.asarray(message['start_pose'])[None], 30, 0)
        return {'ok': True, 'passed': True, 'world': world.tolist(), 'end_torso': [0, 0], 'duration_s': .58}


class FK:
    def __call__(self, joints, root, rotation, body_names):
        out = np.zeros((len(body_names), 3))+root
        return out, np.repeat(np.asarray(rotation)[None], len(body_names), 0)


def sample(wrists=((.3, .15, .9), (.3, -.15, .9))):
    q = [1., 0, 0, 0]
    return {'time': 3., 'root_pos': [0., 0., .77], 'root_quat': q, 'reference_root_pos': [0., 0., .77],
            'reference_root_quat': q, 'joints': [0.]*29, 'reference_joints': [0.]*29,
            'wrist_pos': [list(w) for w in wrists], 'wrist_rot': [np.eye(3).tolist()]*2}


HOLDING = {'left': {'force_n': 8., 'objects': ['cracker_box']}, 'right': {'force_n': 9., 'objects': ['cracker_box']}}


def context(obs, hands, contact=None, index=7):
    out = {'history': [obs], 'hands': hands, 'heading': np.eye(3), 'folder': '.', 'index': index}
    if contact is not None:
        out['hand_contact'] = contact
    return out


def lift(dz=.1):
    return {'type': 'hand_pose', 'duration_s': 1.5,
            'hands': {'left': {'position': [.3, .15, .9+dz]}, 'right': {'position': [.3, -.15, .9+dz]}}}


def test_planner_translates_a_held_lift(tmp_path):
    client = FakeClient()
    planner = KinematicPlanner(tmp_path, settings={'grip_hold': True}, fk=FK(), client=client)
    info = planner.start(lift(), context(sample(), [1., 1.], HOLDING))
    goals = client.messages[-1]['wrist_targets']
    assert goals['left']['position'] == pytest.approx([.3, .115, 1.0]) and goals['right']['position'] == pytest.approx([.3, -.115, 1.0])
    assert info['target']['wrists']['left']['position'] == pytest.approx([.3, .115, 1.0])
    assert info['plan']['grip_hold']['object'] == 'cracker_box' and not info['plan']['grip_hold']['rewritten']
    record = json.loads((tmp_path/'grip-hold.jsonl').read_text().splitlines()[-1])
    assert record['event'] == 'translate' and record['command'] == 7


def test_planner_leaves_commands_alone_without_a_two_hand_hold(tmp_path):
    for hands, contact in (([1., 1.], None), ([1., 0.], HOLDING), ([1., 1.], {**HOLDING, 'left': {'objects': []}})):
        client = FakeClient()
        planner = KinematicPlanner(tmp_path, settings={'grip_hold': True}, fk=FK(), client=client)
        planner.start(lift(), context(sample(), hands, contact))
        assert client.messages[-1]['wrist_targets']['left']['position'] == pytest.approx([.3, .15, 1.0])
    # switch off (the default): the same command with a two-hand hold is planned as given
    client = FakeClient()
    KinematicPlanner(tmp_path, fk=FK(), client=client).start(lift(), context(sample(), [1., 1.], HOLDING))
    assert client.messages[-1]['wrist_targets']['right']['position'] == pytest.approx([.3, -.15, 1.0])


def test_planner_squeezes_when_a_close_ends_on_a_held_box(tmp_path):
    client = FakeClient()
    planner = KinematicPlanner(tmp_path, settings={'grip_hold': True, 'hand_toggle_s': .1}, fk=FK(), client=client)
    obs = sample()
    planner.start({'type': 'hand', 'left': 'close', 'right': 'close'}, context(obs, [0., 0.]))
    request = {'observation': {'oracle_history': [obs], 'hand_contact': HOLDING}}
    assert planner.chunk(request).shape == (5, 40) and not client.messages   # the close's own hold first
    rows = planner.chunk(request)                                            # then the squeeze
    assert rows is not None and len(client.messages) == 1
    goals = client.messages[0]['wrist_targets']
    assert goals['left']['position'] == pytest.approx([.3, .115, .9]) and goals['left']['duration_s'] == 1.
    assert rows[0, 38:].tolist() == [1., 1.]
    # no hold at the end of the close (one hand empty): no squeeze, the command ends
    planner = KinematicPlanner(tmp_path, settings={'grip_hold': True, 'hand_toggle_s': .1}, fk=FK(), client=FakeClient())
    planner.start({'type': 'hand', 'left': 'close', 'right': 'close'}, context(obs, [0., 0.]))
    request = {'observation': {'oracle_history': [obs], 'hand_contact': {**HOLDING, 'right': {'objects': []}}}}
    planner.chunk(request)
    assert planner.chunk(request) is None and not planner.client.messages
    # off: a close is only its hold
    planner = KinematicPlanner(tmp_path, settings={'hand_toggle_s': .1}, fk=FK(), client=FakeClient())
    planner.start({'type': 'hand', 'left': 'close', 'right': 'close'}, context(obs, [0., 0.]))
    planner.chunk({'observation': {'oracle_history': [obs], 'hand_contact': HOLDING}})
    assert planner.chunk({'observation': {'oracle_history': [obs], 'hand_contact': HOLDING}}) is None


# ---- the loop's switches -------------------------------------------------------------------------------------------
class StandIn:
    name, fk = 'standin', FK()

    def __init__(self):
        self.contexts = []

    def start(self, command, context):
        self.contexts.append(context)
        self.left = 3
        return {'target': {'wrists': {'right': {'position': [.4, -.2, .9], 'rotation': np.eye(3).tolist()}}},
                'hands_closed': [False, False]}

    def chunk(self, request):
        if self.left:
            self.left -= 1
            return np.zeros((2, 40))
        return None


class Script:
    needs_image = False

    def __init__(self):
        self.replies = [{'type': 'hand_pose', 'duration_s': 1., 'hands': {'right': {'position': [.4, -.2, .9]}}}]

    def next(self, observation, image=None, error=None):
        command = self.replies.pop(0) if self.replies else {'type': 'done'}
        return {'source': 'list', 'raw': command, 'command': command, 'error': None}


def run_loop(tmp_path, switches, contact):
    from kimodo_vla.agent.loop import CommandLoopPolicy
    config = {'budgets': {'start_hold_s': 0.}, **({'switches': switches} if switches is not None else {})}
    planner = StandIn()
    policy = CommandLoopPolicy(None, None, tmp_path, config=config, task_text='t', planner=planner, commander=Script(), fk=FK())
    reset = policy.reset()
    t, replies = 0., []
    for _ in range(4):
        obs = {**sample(), 'time': t}
        observation = {'oracle_history': [obs], 'scene_truth': {'objects': []}}
        if contact is not None:
            observation['hand_contact'] = contact
        replies.append(policy({'observation': observation}))
        t += .1
    return reset, replies, planner


def test_loop_switches_off_and_on(tmp_path):
    reset, replies, planner = run_loop(tmp_path/'off', None, None)
    assert reset == {'status': 'ok'} and all('active' not in r['command_loop'] for r in replies)
    assert 'hand_contact' not in planner.contexts[0]
    reset, replies, _ = run_loop(tmp_path/'false', {'contact_guard_n': None, 'grip_hold': False}, None)
    assert reset == {'status': 'ok'} and all('active' not in r['command_loop'] for r in replies)
    reset, replies, planner = run_loop(tmp_path/'on', {'contact_guard_n': 3., 'grip_hold': True}, HOLDING)
    assert reset == {'status': 'ok', 'switches': {'contact_guard_n': 3., 'grip_hold': True}}
    active = replies[0]['command_loop']['active']
    assert active == {'index': 0, 'type': 'hand_pose', 'wrist_targets': {'right': [.4, -.2, .9]}}
    assert planner.contexts[0]['hand_contact'] == HOLDING
    # the commander's observation never carries the contacts
    assert 'hand_contact' not in json.dumps([json.loads(x) for x in (tmp_path/'on/loop/vlm.jsonl').read_text().splitlines()])


# ---- replay -----------------------------------------------------------------------------------------------------
def test_replay_sends_the_commands_in_order(tmp_path):
    (tmp_path/'loop').mkdir()
    rows = [{'kind': 'start', 'index': 1, 'command': {'type': 'hand', 'right': 'close'}},
            {'kind': 'end', 'index': 1, 'status': 'completed'},
            {'kind': 'start', 'index': 0, 'command': {'type': 'walk', 'forward_m': .3, 'left_m': 0.}},
            {'kind': 'start', 'index': 2, 'command': {'type': 'pelvis_height', 'height_m': .3}}]   # refused then: sent
    (tmp_path/'loop/commands.jsonl').write_text('\n'.join(json.dumps(r) for r in rows)+'\n')
    commands = read_commands(tmp_path)
    assert [c['type'] for c in commands] == ['walk', 'hand', 'pelvis_height']
    replay = ReplayCommander(commands)
    assert replay.needs_image
    out = [replay.next({}, None, None)['command'] for _ in range(4)]
    assert out[:3] == commands and out[3]['type'] == 'done'


def test_replay_source_from_a_folder_or_a_map(tmp_path):
    assert source_for('/x/runs/r1', {'KVLA_REPLAY_FROM': '/old/run'}) == '/old/run'
    mapping = tmp_path/'map.json'
    mapping.write_text(json.dumps({'exp11-r1': '/src/a', 'exp11-r2': '/src/b'}))
    env = {'KVLA_REPLAY_MAP': str(mapping), 'KVLA_REPLAY_FROM': '/old/run'}
    assert source_for('/x/runs/exp11-r2', env) == '/src/b'
    with pytest.raises(KeyError):
        source_for('/x/runs/exp11-r3', env)


# ---- step 2: the model the Codex CLI reports --------------------------------------------------------------------
def test_codex_records_the_model_the_cli_reports(tmp_path):
    from PIL import Image
    from kimodo_vla.vlm import backends

    class Done:
        def __init__(self, stdout):
            self.stdout, self.stderr, self.returncode = stdout, '', 0

    def run(command, **kw):
        if command[1] == '--version':
            return Done('codex-cli 0.174.0\n')
        assert command[command.index('-m')+1] == 'gpt-6.2-astra'
        Path(command[command.index('-o')+1]).write_text('{"type": "done"}')
        events = [{'type': 'thread.started', 'session': {'model': 'gpt-6.2-astra'}},
                  {'type': 'turn.started'},
                  {'type': 'item.completed', 'item': {'type': 'agent_message', 'text': '{"type": "done"}'}},
                  {'type': 'turn.completed', 'usage': {'input_tokens': 1, 'output_tokens': 1}}]
        return Done('\n'.join(json.dumps(e) for e in events))
    record = backends.CodexCliBackend({'model': 'gpt-6.2-astra', 'reasoning_effort': 'medium'}, run=run).generate(
        Image.new('RGB', (4, 4)), 'prompt', 400)
    assert record['model_version'] == 'gpt-6.2-astra' and record['reported_models'] == ['gpt-6.2-astra']
    assert record['event_types'] == ['item.completed', 'thread.started', 'turn.completed', 'turn.started']
    assert backends.model_names([{'a': {'model_slug': 'x'}}, {'model': 'y', 'other': 'z'}]) == {'x', 'y'}
