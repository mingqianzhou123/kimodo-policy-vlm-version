"""Pilot batch 3, experiment 4, offline: the two crossover cells in experiment 4's toy world (no simulator, no model).

    python -m pytest agentic/pilot_experiments3/experiment4/test_exp4_crossover.py
"""
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
PILOTS2 = HERE.parents[1]/'pilot_experiments2'
for _p in (HERE.parents[2], HERE.parents[1], HERE.parents[1]/'scripts', PILOTS2/'experiment3', PILOTS2/'experiment4',
           PILOTS2/'experiment5', HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import test_exp4_ladder as L  # noqa: E402  (World, run, reference, Model: experiment 4's toy world)
from exp4_crossover import NOTES, REASONS, CrossoverCommander  # noqa: E402
from exp4_ladder import NOTES as LADDER_NOTES  # noqa: E402
from kimodo_vla.agent.commander import load_config  # noqa: E402

BOARD_Z = .6477+.105
BOX0 = np.asarray(L.OBS0['objects'][0]['position'])


def cell(name, model):
    return CrossoverCommander(name, model, L.reference(), .05)


def box(o):
    return np.asarray(next(x for x in o['objects'] if x['name'] == 'box')['position'])


def side(o):
    yaw = np.radians(o['robot']['heading_deg'])
    return np.array([-np.sin(yaw), np.cos(yaw), 0.])


def reach(o):
    b, left = box(o), side(o)
    return {'type': 'hand_pose', 'duration_s': 1., 'hands': {'left': {'position': (b+.15*left).tolist()},
                                                             'right': {'position': (b-.15*left).tolist()}}}


def shift_wrists(o, d):
    w = o['robot']['wrists']
    return {'type': 'hand_pose', 'duration_s': 1., 'hands': {
        s: {'position': (np.asarray(w[s]['position'])+d).tolist()} for s in ('left', 'right')}}


def place_by_model(o):
    """Step 1's place, by the model: down onto the board, open, hands out; then done."""
    b = box(o)
    if L.closed(o):
        if b[2] > BOARD_Z+.01:
            return shift_wrists(o, [0, 0, BOARD_Z-b[2]])
        return {'type': 'hand', 'left': 'open', 'right': 'open'}
    w = o['robot']['wrists']
    if o['last_command']['command']['type'] == 'hand':
        out = np.asarray(w['left']['position'])-np.asarray(w['right']['position'])
        out = .3*out/np.linalg.norm(out)
        return {'type': 'hand_pose', 'duration_s': 1., 'hands': {
            'left': {'position': (np.asarray(w['left']['position'])+out).tolist()},
            'right': {'position': (np.asarray(w['right']['position'])-out).tolist()}}}
    return {'type': 'done'}


def plain_reference():
    world = L.World()
    records = L.run(L.reference(), world)
    return world, records


def sources(records):
    return [(r['ladder']['source'], r['command']['type']) for r in records]


# ---- configuration --------------------------------------------------------------------------------
def test_config_adds_two_cells_on_experiment_5():
    config = load_config(HERE/'p3e4_harness.json')
    base = load_config(PILOTS2/'experiment5'/'exp5_harness.json')
    strip = lambda v: {x: y for x, y in v.items() if x != '_dir'}
    assert config['budgets'] == base['budgets'] and config['limits'] == base['limits'] and config['tasks'] == base['tasks']
    assert {k: strip(v) for k, v in config['commanders'].items() if k in base['commanders']} == \
        {k: strip(v) for k, v in base['commanders'].items()}
    assert set(config['commanders'])-set(base['commanders']) == {'cross_p_codex', 'cross_q_codex', 'cross_q2_codex'}
    q, q2 = dict(config['commanders']['cross_q_codex']), dict(config['commanders']['cross_q2_codex'])
    assert q.pop('cell') == 'Q' and q2.pop('cell') == 'Q2' and q.pop('_about') != q2.pop('_about') and q == q2
    for name, cell_, step in (('cross_p_codex', 'P', 1), ('cross_q_codex', 'Q', 2)):
        new, old = dict(config['commanders'][name]), dict(base['commanders'][f'ladder{step}_codex'])
        assert new.pop('cell') == cell_ and old.pop('step') == step
        for d in (new, old):
            d.pop('_about'), d.pop('file'), d.pop('_dir'), d.pop('thresholds')
        assert new == old                                   # same model, reference and planner as the ladder step
    t = json.loads((HERE/config['commanders']['cross_p_codex']['thresholds']).read_text())
    assert t == json.loads((PILOTS2/'experiment3'/'exp3_thresholds.json').read_text())


def test_notes_change_only_what_is_done_for_the_model():
    one = LADDER_NOTES[1]
    for k in ('P', 'Q'):
        assert NOTES[k].startswith('In this run part of the work is done for you. Walking, turning, pelvis height and '
                                   'torso lean are not yours')
        assert NOTES[k].endswith('You give the hand_pose and hand commands, and done.') and one.endswith(NOTES[k][-52:])
    assert NOTES['P'].replace(', and neither is the reach to the box', '').replace(
        ', and its open hands are put beside the box', '') == one


# ---- cell P -----------------------------------------------------------------------------------------
def p_rule(o, n):
    b = box(o)
    if not L.closed(o) and L.on_table(b) and b[2] < BOX0[2]+.05:
        return {'type': 'hand', 'left': 'close', 'right': 'close'}
    if L.closed(o) and L.on_table(b) and b[2] < BOX0[2]+.05:
        return shift_wrists(o, [0, 0, .15])
    return place_by_model(o)


def test_p_reference_approaches_model_grips_and_places():
    plain, plain_records = plain_reference()
    model, world = L.Model(p_rule), L.World()
    c = cell('P', model)
    records = L.run(c, world)
    by = sources(records)
    first = [i for i, (s, _) in enumerate(by) if s == 'model'][0]
    # up to the model's first call: exactly the reference's own commands (walk to the stance, via, over, pre)
    assert [r['command'] for r in records[:first]] == [r['command'] for r in plain_records[:first]]
    assert [t for _, t in by[:first]][-3:] == ['hand_pose']*3 and plain_records[first]['command']['type'] == 'hand'
    # the model closes and lifts; the reference tucks (measured, as at step 1), steps back and carries
    assert by[first:first+3] == [('model', 'hand'), ('model', 'hand_pose'), ('reference', 'hand_pose')]
    assert world.box()['position'][2] == pytest.approx(BOARD_Z)
    assert by[-2:] == [('reference', 'walk'), ('model', 'done')]
    assert all(r.get('budget_exempt') for r in records if r['ladder']['source'] == 'reference')
    assert not any(r.get('budget_exempt') or r.get('not_executed') for r in records if r['ladder']['source'] == 'model')
    assert {r['ladder']['step'] for r in records} == {'P'} and NOTES['P'] in model.seen[0][0]['task']
    # the hand-over: the model's first call, open hands at the reference's 'pre'
    assert c.handover['time'] == model.seen[0][0]['time_s'] and c.handover['hands'] == {'left': 'open', 'right': 'open'}
    pre = plain_records[first-1]['command']['hands']
    assert np.allclose(c.handover['wrists']['left'], pre['left']['position'])
    kinds = [e['items'] for e in c.events if e['event'] == 'reference plan' and e['stage'] == 'grasp']
    assert kinds == [['approach']*3+['hand', 'hands', 'hands', 'stance', 'stance']]


def test_p_still_blocks_walking():
    model = L.Model(lambda o, n: {'type': 'walk', 'forward_m': .3, 'left_m': 0.} if n == 1 else {'type': 'done'})
    records = L.run(cell('P', model), L.World())
    blocked = [r.get('not_executed') for r in records if r['ladder']['source'] == 'model']
    assert blocked == [REASONS['stance'], None]
    assert model.seen[0][0]['robot']['hands'] == {'left': 'open', 'right': 'open'}


# ---- cell Q -----------------------------------------------------------------------------------------
class QRule:
    """Reach beside the box (optionally knocking it by ``knock``), close, then open when the box is over the board."""

    def __init__(self, world, knock=None, close=True):
        self.world, self.knock, self.close, self.reached, self.moved = world, knock, close, False, False

    def __call__(self, o, n):
        b = box(o)
        if not L.closed(o) and L.on_table(b) and b[2] < BOX0[2]+.05:
            if not self.reached:
                self.reached = True
                if self.knock is not None:     # the toy world does not push: move the box as a knock would
                    p = self.world.box()['position']
                    self.world.box()['position'] = (np.asarray(p)+self.knock).tolist()
                return reach(o)
            if not self.close:
                return {'type': 'done'} if n > 4 else reach(o)
            return {'type': 'hand', 'left': 'close'}           # one hand only: still the trigger
        if L.closed(o):
            if not self.moved:
                self.moved = True
                return shift_wrists(o, [0, 0, -.05])            # a hand_pose after the trigger: not executed
            return {'type': 'hand', 'left': 'open', 'right': 'open'}
        return {'type': 'done'}


def test_q_model_approaches_reference_grips_from_the_close():
    plain, plain_records = plain_reference()
    world = L.World()
    model = L.Model(QRule(world))
    c = cell('Q', model)
    records = L.run(c, world)
    by = sources(records)
    first = [i for i, (s, _) in enumerate(by) if s == 'model'][0]
    # the walk to the stance is the reference's; then the model, before any reference hand_pose
    assert [r['command'] for r in records[:first]] == [r['command'] for r in plain_records[:first]]
    assert 'hand_pose' not in [t for _, t in by[:first]]
    assert by[first:first+2] == [('model', 'hand_pose'), ('model', 'hand')]
    trigger = records[first+1]
    assert trigger['not_executed'] == REASONS['close'] and trigger['command'] == {'type': 'hand', 'left': 'close'}
    # right after: the reference closes both hands, squeezes, lifts, tucks, steps back
    after = [r['command'] for r in records[first+2:first+7]]
    assert after[0] == {'type': 'hand', 'left': 'close', 'right': 'close'}
    assert [x['type'] for x in after] == ['hand', 'hand_pose', 'hand_pose', 'hand_pose', 'walk']
    assert all(r['ladder']['source'] == 'reference' and r.get('budget_exempt') for r in records[first+2:first+7])
    # nothing of the model's hand pose is taken over: same targets as the reference's own grasp, box unmoved
    own = [r['command'] for r in plain_records if r['command']['type'] == 'hand_pose'][3:6]
    for a, b in zip(after[1:4], own):
        assert all(np.allclose(a['hands'][s]['position'], b['hands'][s]['position']) for s in ('left', 'right'))
    assert world.box()['position'][2] == pytest.approx(BOARD_Z)
    model_after = [r for r in records[first+2:] if r['ladder']['source'] == 'model']
    assert [(r['command']['type'], r.get('not_executed')) for r in model_after] == \
        [('hand_pose', REASONS['after']), ('hand', None), ('done', None)]
    assert c.handover['time'] == model.seen[1][0]['time_s'] and NOTES['Q'] in model.seen[0][0]['task']
    stages = [(e['stage'], e['items']) for e in c.events if e['event'] == 'reference plan' and 'grasp' in e['stage']]
    assert stages == [('grasp', ['approach']*3), ('grasp_after_close', ['grip', 'hands', 'hands', 'stance', 'stance'])]


def test_q_grip_planned_for_the_box_where_it_is_at_the_close():
    _, plain_records = plain_reference()
    knock = np.array([.03, -.02, 0.])
    world = L.World()
    records = L.run(cell('Q', L.Model(QRule(world, knock=knock))), world)
    trigger = next(i for i, r in enumerate(records) if r.get('not_executed') == REASONS['close'])
    squeeze = records[trigger+2]['command']
    own = [r['command'] for r in plain_records if r['command']['type'] == 'hand_pose'][3]
    for s in ('left', 'right'):
        assert np.allclose(np.subtract(squeeze['hands'][s]['position'], own['hands'][s]['position']), knock, atol=1e-9)


def test_q_model_that_never_closes():
    world = L.World()
    c = cell('Q', L.Model(QRule(world, close=False)))
    records = L.run(c, world)
    assert records[-1]['command']['type'] == 'done' and c.handover is None and not c.close_sent
    assert not any(r['ladder']['source'] == 'reference' and r['command']['type'] in ('hand', 'hand_pose') for r in records)
    assert not L.closed(world.obs) and world.box()['position'][2] == pytest.approx(BOX0[2])


def test_q_blocks_walking_but_not_the_reach():
    rule = lambda o, n: ({'type': 'walk', 'forward_m': .3, 'left_m': 0.} if n == 1 else reach(o) if n == 2
                         else {'type': 'done'})
    records = L.run(cell('Q', L.Model(rule)), L.World())
    assert [r.get('not_executed') for r in records if r['ladder']['source'] == 'model'] == [REASONS['stance'], None, None]


def test_unknown_cell():
    with pytest.raises(ValueError):
        CrossoverCommander('R', None, L.reference(), .05)


# ---- analysis: where the wrists are against the box -----------------------------------------------------
def test_wrists_vs_box_in_the_robots_frame():
    from exp4_crossover_analysis import wrists_vs_box
    yaw = np.radians(90.)                        # robot faces +y, its left is -x
    quat = [np.cos(yaw/2), 0., 0., np.sin(yaw/2)]
    step = {'root_quat': quat, 'objects': [{'name': 'box', 'position': [0., 1., .85], 'yaw_deg': 30.}],
            'wrist_pos': [[-.15, .95, .9], [.20, 1., .85]]}
    w = wrists_vs_box(step)
    # the box face normal nearest the robot's left (-x) is the box's -x axis turned 30 degrees
    a = -np.array([np.cos(np.radians(30.)), np.sin(np.radians(30.))])
    assert w['left']['side'] == 'left' and w['right']['side'] == 'right' and w['each_on_its_side']
    assert w['left']['out_of_face_m'] == pytest.approx(abs(np.array([-.15, -.05])@a)-.105)
    assert w['right']['out_of_face_m'] == pytest.approx(abs(np.array([.20, 0.])@a)-.105)
    assert w['left']['forward_m'] == pytest.approx(-.05) and w['left']['up_m'] == pytest.approx(.05)
    step['wrist_pos'] = [[.15, 1., .9], [.2, 1., .85]]          # both on the right
    assert not wrists_vs_box(step)['each_on_its_side']


# ---- cell Q2 (added after Q's development episodes) ---------------------------------------------
def body(obs, point, direction=False):
    r = obs['robot']
    yaw = np.radians(r['heading_deg'])
    rz = np.array([[np.cos(yaw), -np.sin(yaw), 0.], [np.sin(yaw), np.cos(yaw), 0.], [0., 0., 1.]])
    return rz.T@(np.asarray(point, float)-(0. if direction else np.asarray(r['pelvis'], float)))


def test_q2_first_puts_both_wrists_back_where_they_started_relative_to_the_body():
    world = L.World()
    start = copy.deepcopy(world.obs)
    c = cell('Q2', L.Model(QRule(world, knock=np.array([.2, .15, 0.]))))
    seen, decide = [], c.next
    c.next = lambda observation, image=None, error=None: seen.append(observation) or decide(observation, image, error)
    records = L.run(c, world)
    trigger = next(i for i, r in enumerate(records) if r.get('not_executed') == REASONS['close'])
    reset, at = records[trigger+1], seen[trigger+1]
    assert reset['ladder']['source'] == 'reference' and reset['ladder']['item'] == 'reset' and reset['budget_exempt']
    assert np.linalg.norm(np.subtract(at['robot']['pelvis'], start['robot']['pelvis'])) > .05   # walked since the start
    for s in ('left', 'right'):
        h, w = reset['command']['hands'][s], start['robot']['wrists'][s]
        assert np.allclose(body(at, h['position']), body(start, w['position']), atol=1e-6)
        assert np.allclose(body(at, h['palm'], True), body(start, w['palm'], True), atol=1e-3)   # validate() normalizes
        assert np.allclose(body(at, h['fingers'], True), body(start, w['fingers'], True), atol=1e-3)
    done = next(e for e in c.events if e['event'] == 'reset done')
    assert done['status'] == 'completed' and max(done['wrist_off_m'].values()) == pytest.approx(0., abs=1e-9)
    events = [e['event'] for e in c.events]
    assert events.index('re-walk') < events.index('reset done') < events.index('re-walk done')


def test_q2_refused_reset_stops_the_reference_without_retrying():
    world = L.World()
    c = cell('Q2', L.Model(QRule(world, knock=np.array([.2, .15, 0.]))))
    records, error = [], None
    for _ in range(300):        # L.run, except that the planner refuses the reset
        record = c.next(copy.deepcopy(world.obs), None, error)
        records.append(record)
        command, error = record['command'], None
        if record['error'] is not None:
            error = record['error']
            continue
        if command['type'] == 'done':
            break
        if record.get('not_executed') or record['ladder'].get('item') == 'reset':
            why = record.get('not_executed') or 'HAND_POSE_UNREACHABLE'
            world.obs['last_command'] = {'command': command, 'status': 'planner_refused', 'error': why}
            error = f'not executed: {why}'
            continue
        world.apply(command)
        world.obs['last_command'] = {'command': command, 'status': 'completed'}
    trigger = next(i for i, r in enumerate(records) if r.get('not_executed') == REASONS['close'])
    assert records[trigger+1]['ladder']['item'] == 'reset'
    assert all(r['ladder']['source'] == 'model' for r in records[trigger+2:])
    events = [e['event'] for e in c.events]
    assert 'reset refused' in events and 'reference stopped: hand_pose refused by the planner' in events
    assert 're-walk done' not in events and c.stopped


def test_q2_without_a_push_redoes_the_whole_grasp_without_walking():
    _, plain_records = plain_reference()
    world = L.World()
    c = cell('Q2', L.Model(QRule(world)))
    records = L.run(c, world)
    trigger = next(i for i, r in enumerate(records) if r.get('not_executed') == REASONS['close'])
    assert records[trigger+1]['ladder']['item'] == 'reset'
    after = [r['command'] for r in records[trigger+2:trigger+10]]
    assert [x['type'] for x in after] == ['hand_pose']*3+['hand', 'hand_pose', 'hand_pose', 'hand_pose', 'walk']
    own = [r['command'] for r in plain_records if r['command']['type'] in ('hand_pose', 'hand')][:7]
    assert [x for x in after[:7] if x['type'] == 'hand'] == [x for x in own if x['type'] == 'hand']
    for a, b in zip([x for x in after if x['type'] == 'hand_pose'], [x for x in own if x['type'] == 'hand_pose']):
        assert all(np.allclose(a['hands'][s]['position'], b['hands'][s]['position']) for s in ('left', 'right'))
    done = next(e for e in c.events if e['event'] == 're-walk done')
    assert done['walks'] == 0 and done['pelvis_moved_m'] == pytest.approx(0.)
    assert world.box()['position'][2] == pytest.approx(BOARD_Z)


def test_q2_walks_again_for_a_pushed_box_then_grasps_it_from_its_approach():
    knock = np.array([.2, .15, 0.])         # within QRule's "on the table" (0.3 m), past the stance tolerance
    world = L.World()
    c = cell('Q2', L.Model(QRule(world, knock=knock)))
    records = L.run(c, world)
    trigger = next(i for i, r in enumerate(records) if r.get('not_executed') == REASONS['close'])
    assert records[trigger+1]['ladder']['item'] == 'reset'
    trigger += 1
    after = [(r['ladder']['source'], r['command']['type']) for r in records[trigger+1:]]
    walks = next(i for i, (_, t) in enumerate(after) if t == 'hand_pose')
    assert walks >= 1 and all(s == 'reference' and t in ('walk', 'turn') for s, t in after[:walks])
    assert [t for _, t in after[walks:walks+8]] == ['hand_pose']*3+['hand', 'hand_pose', 'hand_pose', 'hand_pose', 'walk']
    # the same grasp as the reference's own on a table where the box starts where the model pushed it
    moved = L.World()
    moved.box()['position'] = (np.asarray(moved.box()['position'])+knock).tolist()
    own = [r['command'] for r in L.run(L.reference(), moved) if r['command']['type'] == 'hand_pose'][:6]
    mine = [r['command'] for r in records[trigger+1+walks:] if r['command']['type'] == 'hand_pose'][:6]
    for a, b in zip(mine, own):
        assert all(np.allclose(a['hands'][s]['position'], b['hands'][s]['position']) for s in ('left', 'right'))
    assert world.box()['position'][2] == pytest.approx(BOARD_Z)
    events = [e['event'] for e in c.events]
    assert events.index('re-walk') < events.index('re-walk done')
    assert next(e for e in c.events if e['event'] == 're-walk done')['pelvis_moved_m'] > .1
    assert [e['stage'] for e in c.events if e['event'] == 'reference plan'].count('grasp_after_rewalk') == 1
