"""Experiment 4's ladder, offline: a toy world carries commands out kinematically (no simulator, no model)."""
import copy
import json
from pathlib import Path

import numpy as np
import pytest

from kimodo_vla.agent.commander import ScriptedCommander, load_config

HERE = Path(__file__).resolve().parent
CONFIG = HERE/'exp4_harness.json'
# The first observation of the reference's official episode g0r00 (ev2heft), rounded; the scene as Arena placed it.
OBS0 = {
    "task": "Pick up the box from the table and put it on the shelf.", "time_s": 0.6,
    "budget": {"commands_left": 40, "time_left_s": None},
    "robot": {"pelvis": [-1.5897, -4.9888, 0.7786], "heading_deg": -0.4467, "torso_pitch_deg": 2.14,
              "wrists": {"left": {"position": [-1.5146, -4.7004, 0.7361], "palm": [-0.0203, -0.9334, -0.3583],
                                  "fingers": [0.3309, 0.3319, -0.8834]},
                         "right": {"position": [-1.5176, -5.2738, 0.7395], "palm": [-0.0060, 0.9260, -0.3776],
                                   "fingers": [0.3453, -0.3524, -0.8698]}},
              "hands": {"left": "open", "right": "open"}},
    "objects": [
        {"name": "box", "kind": "object", "position": [-0.4156, -5.6065, 0.8496], "yaw_deg": 22.878,
         "quat_wxyz": [0.98014, 0.00093, 0.00025, 0.19833], "size": [0.21, 0.21, 0.21]},
        {"name": "table", "kind": "region", "min": [-0.6412, -6.2369, 0.0], "max": [0.1208, -3.7632, 0.7455], "top_z": 0.7455},
        {"name": "shelf", "kind": "region", "min": [-3.4285, -3.6399, -0.011], "max": [-1.3726, -2.7031, 2.1763],
         "oriented": {"center": [-2.4006, -3.2265, 1.14], "yaw_deg": -6.6276, "size": [1.8392, 0.6148, 2.0726]}},
        {"name": "shelf_target_layer", "kind": "region", "min": [-3.4285, -3.6399, 0.6477], "max": [-1.3726, -2.7031, 0.6477],
         "oriented": {"center": [-2.4006, -3.2264, 1.135], "yaw_deg": -6.6276, "size": [1.8024, 0.6086, 2.0517]},
         "clear_height_m": 0.4546}],
    "last_command": None, "recent_commands": []}


def rot(deg):
    r = np.radians(deg)
    return np.array([[np.cos(r), -np.sin(r), 0.], [np.sin(r), np.cos(r), 0.], [0., 0., 1.]])


class World:
    """Commands happen exactly; closing both hands with both wrists within 0.3 m of the box centre holds it (it moves
    with the wrists' midpoint), opening drops it onto the target board if it is over the board."""

    def __init__(self):
        self.obs = copy.deepcopy(OBS0)
        self.holding = False
        self.history = []

    def box(self):
        return next(o for o in self.obs['objects'] if o['name'] == 'box')

    def wrists(self):
        return {s: np.asarray(self.obs['robot']['wrists'][s]['position'], float) for s in ('left', 'right')}

    def move_body(self, turn_deg, shift):
        r = self.obs['robot']
        pelvis = np.asarray(r['pelvis'], float)
        R = rot(turn_deg)
        moved = lambda p: (pelvis+R@(np.asarray(p, float)-pelvis)+shift).tolist()
        for s in ('left', 'right'):
            r['wrists'][s]['position'] = moved(r['wrists'][s]['position'])
        if self.holding:
            self.box()['position'] = moved(self.box()['position'])
        r['pelvis'] = (pelvis+shift).tolist()
        r['heading_deg'] = (r['heading_deg']+turn_deg+180.) % 360.-180.

    def apply(self, command):
        r, kind = self.obs['robot'], command['type']
        self.history.append(command)
        if kind == 'walk':
            yaw = np.radians(r['heading_deg'])
            f, l = command['forward_m'], command['left_m']
            self.move_body(0., np.array([np.cos(yaw)*f-np.sin(yaw)*l, np.sin(yaw)*f+np.cos(yaw)*l, 0.]))
        elif kind == 'turn':
            self.move_body(command['left_deg'], np.zeros(3))
        elif kind == 'hand_pose':
            before = np.mean(list(self.wrists().values()), axis=0)
            for s, t in command['hands'].items():
                r['wrists'][s]['position'] = list(t['position'])
            if self.holding:
                delta = np.mean(list(self.wrists().values()), axis=0)-before
                self.box()['position'] = (np.asarray(self.box()['position'])+delta).tolist()
        elif kind == 'hand':
            for s in ('left', 'right'):
                if s in command:
                    r['hands'][s] = 'closed' if command[s] == 'close' else 'open'
            closed = all(r['hands'][s] == 'closed' for s in ('left', 'right'))
            if closed and not self.holding:
                w = self.wrists()
                self.holding = all(np.linalg.norm(w[s]-np.asarray(self.box()['position'])) < .3 for s in w)
            elif not closed and self.holding:
                self.holding = False
                layer = next(o for o in self.obs['objects'] if o['name'] == 'shelf_target_layer')
                p = self.box()['position']
                if all(layer['min'][i] <= p[i] <= layer['max'][i] for i in (0, 1)) and p[2] > layer['max'][2]:
                    p[2] = layer['max'][2]+.105
        self.obs['time_s'] += 1.


def run(commander, world, limit=300):
    """The loop's part: ask, carry out (or not), report the last command. Returns every record."""
    records, error = [], None
    for _ in range(limit):
        record = commander.next(copy.deepcopy(world.obs), None, error)
        records.append(record)
        command = record['command']
        if record['error'] is not None:
            error = record['error']
            continue
        error = None
        if command['type'] == 'done':
            break
        if record.get('not_executed'):
            world.obs['last_command'] = {'command': command, 'status': 'planner_refused', 'error': record['not_executed']}
            error = f"not executed: {record['not_executed']}"
            continue
        world.apply(command)
        world.obs['last_command'] = {'command': command, 'status': 'completed'}
    return records


def reference():
    config = load_config(CONFIG)
    spec = config['commanders']['scripted_hitch_main2']
    from exp3_scripted import TaskScript
    limits = config['limits']
    return ScriptedCommander(TaskScript(**{**spec['options'], 'task': 'pp_box'}), limits)


class Model:
    """A stand-in model: replies from a function of the observation; counts calls."""
    needs_image = True

    def __init__(self, rule):
        self.rule, self.seen = rule, []

    def next(self, observation, image=None, error=None):
        from kimodo_vla.agent.commands import validate
        self.seen.append((observation, error))
        command = validate(self.rule(observation, len(self.seen)), None, observation['robot']['pelvis'])
        return {'source': 'model', 'raw': command, 'command': command, 'error': None}


def ladder(step, model=None):
    from exp4_ladder import LadderCommander
    return LadderCommander(step, model, reference(), .05)


def executed(world):
    return [c['type'] for c in world.history]


def closed(o):
    return all(o['robot']['hands'][s] == 'closed' for s in ('left', 'right'))


def test_config_extends_experiment_3():
    config = load_config(CONFIG)
    base = json.loads((HERE.parent/'experiment3'/'exp3_harness.json').read_text())
    assert config['budgets'] == base['budgets'] and config['limits'] == base['limits'] and config['tasks'] == base['tasks']
    assert {k: {x: y for x, y in v.items() if x != '_dir'} for k, v in config['commanders'].items() if k in base['commanders']} \
        == base['commanders']
    steps = {name: spec['step'] for name, spec in config['commanders'].items() if spec['kind'] == 'ladder'}
    assert sorted(steps.values()) == [0, 1, 1, 2, 2, 3, 4, 5, 5]
    for name, spec in config['commanders'].items():
        if spec['kind'] == 'ladder' and name != 'attach_check':
            assert spec['vlm'] == ('gemini' if name.endswith('_gem') else 'qwen38_27b')
            assert spec['reference'] == 'scripted_hitch_main2'
            assert spec['planner'].get('wrist_feedback', False) == (spec['step'] in (3, 4))
            assert bool(spec.get('attach_box')) == (spec['step'] == 4)



def test_gemini_steps_differ_from_27b_only_in_the_model():
    config = json.loads((HERE/'exp4_harness.json').read_text())['commanders']
    for k in (1, 2):
        gem, q27 = dict(config[f'ladder{k}_gem']), dict(config[f'ladder{k}_q27'])
        assert gem.pop('vlm') == 'gemini' and q27.pop('vlm') == 'qwen38_27b'
        gem.pop('_about'), q27.pop('_about')
        assert gem == q27

def test_step_5_is_the_reference_alone():
    plain, alone = World(), World()
    a = run(reference(), plain)
    b = run(ladder(5), alone)
    assert [r['command'] for r in a] == [r['command'] for r in b]
    assert not any(r.get('budget_exempt') for r in b)        # exactly experiment 3's scripted commander
    assert alone.box()['position'][2] == pytest.approx(.6477+.105)    # placed in the toy world


def test_step_0_is_the_model_alone():
    model = Model(lambda o, n: {'type': 'walk', 'forward_m': .5, 'left_m': 0.} if n < 3 else {'type': 'done'})
    world = World()
    records = run(ladder(0, model), world)
    assert executed(world) == ['walk', 'walk'] and records[-1]['command']['type'] == 'done'
    assert model.seen[0][0]['task'] == OBS0['task']            # no note at step 0
    assert not any('ladder' in r or r.get('budget_exempt') for r in records)


def on_table(position):
    return np.linalg.norm(np.subtract(position[:2], OBS0['objects'][0]['position'][:2])) < .3


def model_hands_only(o, n):
    """At step 2+: close when the open hands are at the box, open when it is over the board, else done."""
    box = next(x for x in o['objects'] if x['name'] == 'box')
    if not closed(o) and on_table(box['position']):
        return {'type': 'hand', 'left': 'close', 'right': 'close'}
    if closed(o):
        return {'type': 'hand', 'left': 'open', 'right': 'open'}
    return {'type': 'done'}


def test_step_2_reference_moves_model_opens_and_closes():
    plain = World()
    run(reference(), plain)
    model, world = Model(model_hands_only), World()
    records = run(ladder(2, model), world)
    # the executed commands are the reference's own, up to the step back; the model then ends
    assert executed(world) == executed(plain)[:len(executed(world))] and len(executed(world)) == len(executed(plain))-2
    assert world.box()['position'][2] == pytest.approx(.6477+.105)
    by = [(r['ladder']['source'], r['command']['type']) for r in records]
    assert [c for s, c in by if s == 'model'] == ['hand', 'hand', 'done']
    assert all(r.get('budget_exempt') for r in records if r['ladder']['source'] == 'reference')
    assert not any(r.get('budget_exempt') for r in records if r['ladder']['source'] == 'model')
    assert 'hand_pose commands are not executed' in model.seen[0][0]['task']
    # the model is asked first with the open hands beside the box (after via, over, pre)
    first = [i for i, r in enumerate(records) if r['ladder']['source'] == 'model'][0]
    assert [r['command']['type'] for r in records[:first]][-3:] == ['hand_pose']*3


def test_step_2_does_not_execute_what_the_model_no_longer_owns():
    calls = {'n': 0}

    def rule(o, n):
        if n <= 2:
            return {'type': 'walk', 'forward_m': .2, 'left_m': 0.}
        if n == 3:
            return {'type': 'hand_pose', 'hands': {'left': {'position': (np.asarray(o['robot']['pelvis'])+[.3, .1, .2]).tolist()}}, 'duration_s': 1.}
        return model_hands_only(o, n)
    model, world = Model(rule), World()
    records = run(ladder(2, model), world)
    blocked = [r for r in records if r.get('not_executed')]
    assert [r['command']['type'] for r in blocked] == ['walk', 'walk', 'hand_pose']
    assert model.seen[1][1].startswith('not executed:')         # the reason goes back to the model
    assert world.box()['position'][2] == pytest.approx(.6477+.105)


def test_step_1_model_grasps_reference_carries():
    plain = World()
    run(reference(), plain)
    box0 = np.asarray(OBS0['objects'][0]['position'])

    def rule(o, n):
        box = np.asarray(next(x for x in o['objects'] if x['name'] == 'box')['position'])
        yaw = np.radians(o['robot']['heading_deg'])
        left = np.array([-np.sin(yaw), np.cos(yaw), 0.])
        lifted = box[2] > box0[2]+.05
        if not closed(o) and not lifted and on_table(box):
            if np.linalg.norm(np.asarray(o['robot']['wrists']['left']['position'])-box) > .2:
                return {'type': 'hand_pose', 'duration_s': 1., 'hands': {
                    'left': {'position': (box+.15*left).tolist()}, 'right': {'position': (box-.15*left).tolist()}}}
            return {'type': 'hand', 'left': 'close', 'right': 'close'}
        if closed(o) and on_table(box) and box[2] < box0[2]+.05:
            w = o['robot']['wrists']
            return {'type': 'hand_pose', 'duration_s': 1., 'hands': {
                s: {'position': (np.asarray(w[s]['position'])+[0, 0, .15]).tolist()} for s in ('left', 'right')}}
        if closed(o):     # over the board after the reference carried it in: down onto it, open
            if box[2] > .6477+.105+.01:
                w = o['robot']['wrists']
                dz = .6477+.105-box[2]
                return {'type': 'hand_pose', 'duration_s': 1., 'hands': {
                    s: {'position': (np.asarray(w[s]['position'])+[0, 0, dz]).tolist()} for s in ('left', 'right')}}
            return {'type': 'hand', 'left': 'open', 'right': 'open'}
        w = o['robot']['wrists']
        if o['last_command']['command']['type'] == 'hand':      # opened: hands out along their line
            out = np.asarray(w['left']['position'])-np.asarray(w['right']['position'])
            out = .3*out/np.linalg.norm(out)   # toy world: held moves squeeze the wrists into the box
            return {'type': 'hand_pose', 'duration_s': 1., 'hands': {
                'left': {'position': (np.asarray(w['left']['position'])+out).tolist()},
                'right': {'position': (np.asarray(w['right']['position'])-out).tolist()}}}
        return {'type': 'done'}
    model, world = Model(rule), World()
    records = run(ladder(1, model), world)
    sources = [(r['ladder']['source'], r['command']['type']) for r in records]
    # reference: the approach walks; model: reach, close, lift; reference: tuck, walk back, carry, insert, walk in;
    # model: set down, open, hands out; reference: step back; model: done
    approach = executed(plain)[:executed(plain).index('hand_pose')]
    assert sources[:len(approach)] == [('reference', c) for c in approach]
    assert world.box()['position'][2] == pytest.approx(.6477+.105)
    assert sources[-2:] == [('reference', 'walk'), ('model', 'done')]
    assert not any(r.get('not_executed') for r in records)
    model_types = [c for s, c in sources if s == 'model']
    assert model_types[:3] == ['hand_pose', 'hand', 'hand_pose']
    assert 'walk, turn, pelvis_height and torso_pitch commands are not executed' in model.seen[0][0]['task']


def test_step_1_blocks_a_walk():
    model = Model(lambda o, n: {'type': 'walk', 'forward_m': .3, 'left_m': 0.} if n == 1 else {'type': 'done'})
    world = World()
    records = run(ladder(1, model), world)
    assert [r.get('not_executed') is not None for r in records if r['ladder']['source'] == 'model'] == [True, False]


# ---- the loop's two hooks and the planner's wrist feedback ----------------------------------
def test_loop_budget_exempt_and_not_executed(tmp_path):
    from test_exp3_loop import FK, StandInPlanner, drive
    from kimodo_vla.agent.episode_log import load_episode
    from kimodo_vla.agent.loop import CommandLoopPolicy

    class Mixed:
        needs_image = False

        def __init__(self):
            self.n, self.errors = 0, []

        def next(self, observation, image=None, error=None):
            self.n += 1
            self.errors.append(error)
            if self.n <= 4:      # the reference: four turns, exempt
                c = {'type': 'turn', 'left_deg': 10.}
                return {'source': 'reference', 'raw': c, 'command': c, 'error': None, 'budget_exempt': True}
            c = {'type': 'walk', 'forward_m': .2, 'left_m': 0.}
            return {'source': 'model', 'raw': c, 'command': c, 'error': None, 'not_executed': 'not yours'}
    commander = Mixed()
    policy = CommandLoopPolicy(None, None, tmp_path, config={'budgets': {'max_commands': 3}}, task_text='t',
                               planner=StandInPlanner(), commander=commander, fk=FK)
    drive(policy, steps=400)
    episode = load_episode(tmp_path)
    assert episode['summary']['end_reason'] == 'command_budget'
    assert [c['type'] for c in episode['commands']] == ['turn']*4+['walk']*3     # 4 exempt + 3 counted
    walks = episode['commands'][4:]
    assert all(c['end']['status'] == 'planner_refused' and c['end']['error'] == 'not executed: not yours' for c in walks)
    assert all(c.get('budget_exempt') for c in episode['commands'][:4]) and not any(c.get('budget_exempt') for c in walks)
    assert commander.errors[5] == 'not executed: not yours'


def test_loop_without_the_hooks_counts_as_before(tmp_path):
    from test_exp3_loop import FK, ListCommander, StandInPlanner, drive
    from kimodo_vla.agent.episode_log import load_episode
    from kimodo_vla.agent.loop import CommandLoopPolicy
    policy = CommandLoopPolicy(None, None, tmp_path, config={'budgets': {'max_commands': 2}}, task_text='t',
                               planner=StandInPlanner(), commander=ListCommander([{'type': 'turn', 'left_deg': 10}]*5), fk=FK)
    drive(policy)
    episode = load_episode(tmp_path)
    assert episode['summary']['end_reason'] == 'command_budget' and len(episode['commands']) == 2
    assert not any('budget_exempt' in c for c in episode['commands'])


def test_wrist_feedback_replans_an_open_hand_reach_only(tmp_path):
    from kimodo_vla.agent.kinematic import KinematicPlanner
    from test_exp3_loop import FK, sample, standing
    q, root = standing()
    obs = sample(1., q, root)

    class Client:
        def __init__(self):
            self.messages = []

        def plan(self, message):
            self.messages.append(message)
            world = np.tile(np.r_[obs['root_pos'], obs['root_quat'], np.zeros(29)], (6, 1))
            return {'ok': True, 'passed': True, 'world': world.tolist(), 'end_torso': [0, 0]}
    target = (np.asarray(obs['wrist_pos'][0])+[.10, 0, 0]).tolist()
    command = {'type': 'hand_pose', 'duration_s': 1., 'hands': {'left': {'position': target}}}
    context = {'history': [obs], 'heading': np.eye(3), 'hands': [0, 0], 'folder': tmp_path/'c', 'index': 7}
    request = {'observation': {'oracle_history': [obs]}}
    for feedback, hands, expected in ((True, [0, 0], 1+2), (False, [0, 0], 1), (True, [1, 1], 1)):
        client = Client()
        planner = KinematicPlanner(tmp_path, settings={'wrist_feedback': feedback}, fk=FK, client=client)
        planner.start(command, {**context, 'hands': hands})
        while planner.chunk(request) is not None:       # the wrist never moves: corrected up to move_corrections
            pass
        assert len(client.messages) == expected
    rows = [json.loads(l) for l in (tmp_path/'wrist-feedback.jsonl').read_text().splitlines()]
    assert [r['correction'] for r in rows] == [1, 2] and rows[0]['command'] == 7
    off = [np.linalg.norm(np.subtract(r['aims']['left'], target)) for r in rows]
    assert off[0] == pytest.approx(.07, abs=1e-6) and off[1] == pytest.approx(.12, abs=1e-6)   # 0.7 x 0.10, capped at 0.12


def test_statistics():
    from exp4_analysis import mcnemar_exact, wilson
    lo, hi = wilson(57, 60)
    assert (round(100*lo), round(100*hi)) == (86, 98)               # experiment 3's 57/60 interval
    assert wilson(0, 60)[1] == pytest.approx(.0602, abs=5e-4)       # 0%-6.0%
    assert mcnemar_exact(0, 0) == 1. and mcnemar_exact(5, 5) == 1.
    assert mcnemar_exact(10, 0) == pytest.approx(2/1024)
    assert mcnemar_exact(0, 10) == mcnemar_exact(10, 0)
