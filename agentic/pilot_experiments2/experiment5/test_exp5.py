"""Experiment 5, offline: the geometry tool, the tool arm and the reverse arm in experiment 4's toy world, the planner
check against a stand-in HITCH client, and the loop's done tail. No simulator, no model."""
import copy
import json
from pathlib import Path

import numpy as np
import pytest

from kimodo_vla.agent.commander import ScriptedCommander, load_config
from kimodo_vla.agent.commands import validate, wrist_rotation

HERE = Path(__file__).resolve().parent
CONFIG = HERE/'exp5_harness.json'


def toy():
    import test_exp4_ladder as t4
    return t4


def box_of(o):
    return next(x for x in o['objects'] if x['name'] == 'box')


def with_box(yaw_deg, heading_deg=0.):
    t4 = toy()
    o = copy.deepcopy(t4.OBS0)
    half = np.radians(yaw_deg)/2
    box_of(o)['quat_wxyz'] = [float(np.cos(half)), 0., 0., float(np.sin(half))]
    box_of(o)['yaw_deg'] = yaw_deg
    o['robot']['heading_deg'] = heading_deg
    return o


# ---- configuration ------------------------------------------------------------------------------
def test_config_extends_experiment_4():
    config = load_config(CONFIG)
    base = load_config(HERE.parent/'experiment4'/'exp4_harness.json')
    for key in ('budgets', 'limits', 'tasks', 'planner'):
        assert config[key] == base[key]
    assert {k: v for k, v in config['commanders'].items() if k in base['commanders']} == base['commanders']
    new = {k: v for k, v in config['commanders'].items() if k not in base['commanders']}
    assert sorted(new) == ['codex_gpt', 'ladder1_codex', 'ladder2_codex', 'program_a', 'program_b', 'program_c', 'program_d',
                           'program_d2', 'reference_as_model', 'reference_as_model_table', 'reverse_check', 'reverse_check_table', 'reverse_codex', 'reverse_gem', 'reverse_q27', 'tool_check', 'tool_codex',
                           'tool_follower', 'tool_gem', 'tool_q27', 'vision_check', 'vision_codex']
    # the Codex entries: experiment 4's ladder steps and the tool arm with only the model swapped
    for k in (1, 2):
        a4 = {x: y for x, y in base['commanders'][f'ladder{k}_gem'].items() if x not in ('vlm', '_about', '_dir', 'file')}
        a5 = {x: y for x, y in new[f'ladder{k}_codex'].items() if x not in ('vlm', '_about', '_dir', 'file')}
        assert a4 == a5 and new[f'ladder{k}_codex']['vlm'] == 'codex_gpt'
    assert {x: y for x, y in new['tool_codex'].items() if x not in ('vlm', '_about')} == \
        {x: y for x, y in new['tool_gem'].items() if x not in ('vlm', '_about')}
    assert {x: y for x, y in new['reverse_codex'].items() if x not in ('vlm', '_about')} == \
        {x: y for x, y in new['reverse_gem'].items() if x not in ('vlm', '_about')}
    gpt, codex = base['commanders']['gpt'], new['codex_gpt']
    assert codex['limits'] == gpt['limits'] and codex['max_tokens'] == gpt['max_tokens'] and codex['api']['model'] == gpt['api']['model']
    assert new['tool_check'].get('audit_dry_runs') is True
    assert not any(new[k].get('audit_dry_runs') for k in ('tool_q27', 'tool_gem'))    # the audit is for checks only
    assert new['reference_as_model_table']['options'] == {**new['reference_as_model']['options'], 'extra_trigger_after_lift': True}
    assert config['commanders']['reference_as_model']['options'] == base['commanders']['scripted_hitch_main2']['options']
    for arm in ('tool', 'reverse'):
        gem, q27 = dict(new[f'{arm}_gem']), dict(new[f'{arm}_q27'])
        assert gem.pop('vlm') == 'gemini' and q27.pop('vlm') == 'qwen38_27b'
        gem.pop('_about'), q27.pop('_about')
        assert gem == q27 and gem['arm'] == arm and gem['reference'] == 'scripted_hitch_main2'
        assert gem['planner'] == {'name': 'hitch'} and 'attach_box' not in gem     # no wrist feedback, no attach


# ---- the tool's geometry ------------------------------------------------------------------------
@pytest.mark.parametrize('yaw, heading', [(0., 0.), (22.878, -0.4467), (-30., 10.), (80., 0.)])
def test_grasp_geometry(yaw, heading):
    from exp5_tool import CLOSED_ALONG_M, CLOSED_REACH_M, OPEN_REACH_M, grasp_geometry
    o = with_box(yaw, heading)
    g = grasp_geometry(o)
    centre = np.asarray(box_of(o)['position'])
    h = np.radians(heading)
    left, ahead = np.array([-np.sin(h), np.cos(h), 0.]), np.array([np.cos(h), np.sin(h), 0.])
    for side, sign in (('left', 1.), ('right', -1.)):
        face, contact, approach = g['faces'][side], g['contact'][side], g['approach'][side]
        out = np.asarray(face['outward'])
        assert sign*out @ left > .7                                 # the hand's face is on its own side (|yaw| <= 45 off)
        assert np.linalg.norm(np.asarray(face['centre'])-centre) == pytest.approx(.105)
        fingers, palm = np.asarray(contact['fingers']), np.asarray(contact['palm'])
        assert palm @ out == pytest.approx(-1.) and abs(fingers @ out) < 1e-9 and fingers @ ahead > 0
        # the closed hand's contact part (11 cm along the fingers, 5.51 cm on the palm side) is the face's centre
        R = wrist_rotation(side, palm, fingers)
        touch = np.asarray(contact['position'])+R@np.array([CLOSED_ALONG_M, -CLOSED_REACH_M if side == 'left' else CLOSED_REACH_M, 0.])
        assert np.allclose(touch, face['centre'], atol=1e-9)
        # the open thumb's tip (0.114 m on the palm side) just at the face plane, same place along the face
        approach_touch = np.asarray(approach['position'])+R@np.array([0., -OPEN_REACH_M if side == 'left' else OPEN_REACH_M, 0.])
        assert (approach_touch-np.asarray(face['centre'])) @ out == pytest.approx(0., abs=1e-9)
        assert np.allclose(np.asarray(approach['position'])-np.asarray(contact['position']), (OPEN_REACH_M-CLOSED_REACH_M)*out)
        assert np.allclose(approach['direction_in'], -out)
    command = {'type': 'hand_pose', 'duration_s': 1.5, 'hands': {s: g['contact'][s] for s in ('left', 'right')}}
    validate(command)          # a valid command as it stands (palm 90 deg off fingers); the robot is still at its start here


def test_no_tuned_numbers_in_the_tool():
    text = (HERE/'exp5_tool.py').read_text()
    for name in ('squeeze_m', 'lift_m', 'over_m', 'loosen_', 'tuck_m', 'place_clearance', 'place_depth', 'wrist_pitch_down'):
        assert name not in text


def test_place_geometry():
    from exp5_tool import place_geometry
    t4 = toy()
    o = copy.deepcopy(t4.OBS0)
    box_of(o)['position'] = [-2.3, -3.3, 1.0]
    g = place_geometry(o)
    layer = next(x for x in o['objects'] if x['name'] == 'shelf_target_layer')
    assert g['box_target'][:2] == pytest.approx(layer['oriented']['center'][:2])
    assert g['box_target'][2] == pytest.approx(layer['max'][2]+.105)
    move = np.asarray(g['move_both_wrists_by'])
    assert np.allclose(move, np.asarray(g['box_target'])-[-2.3, -3.3, 1.0])
    w = o['robot']['wrists']
    assert np.allclose(g['wrists_after_move']['left'], np.asarray(w['left']['position'])+move)
    out = np.asarray(g['release_outward']['left'])
    assert out[2] == 0 and np.linalg.norm(out) == pytest.approx(1.) and np.allclose(g['release_outward']['right'], -out)
    assert out @ (np.asarray(w['left']['position'])-np.asarray(w['right']['position'])) > 0


def test_tool_block_parts():
    from exp5_tool import tool_block
    t4 = toy()
    held, free, released = (tool_block(t4.OBS0, s) for s in ('carrying', 'free', 'released'))
    assert set(held) == {'place'} and held['place']['planner_would_accept_wrists_after_move'] is None
    assert set(free) == {'grasp'} and free['grasp']['planner_would_accept'] is None
    assert released == {'place': {'release_outward': held['place']['release_outward']}}
    json.dumps(free)


# ---- the planner check ----------------------------------------------------------------------------
class FakeClient:
    """Refuses requests without a torso lean when ``refuse_upright``; refuses everything when ``refuse_all``."""

    def __init__(self, obs, refuse_upright=False, refuse_all=False):
        self.obs, self.refuse_upright, self.refuse_all, self.messages = obs, refuse_upright, refuse_all, []

    def plan(self, message):
        self.messages.append(message)
        lean = (message['request'].get('torso') or {}).get('pitch_deg', 0)
        if self.refuse_all or (self.refuse_upright and not lean):
            return {'ok': False, 'code': 'PLAN_REJECTED', 'error': 'A palm target is farther from its shoulder than the arm reaches.',
                    'details': {'reason': 'HAND_REACH_LIMIT', 'arms': {'left': {'distance_m': .61, 'absolute_radius_m': .55},
                                                                        'right': {'distance_m': .50, 'absolute_radius_m': .55}},
                                'suggestion': {'translation_O_m': [.08, -.02, 0.]}}}
        world = np.tile(np.r_[self.obs['root_pos'], self.obs['root_quat'], np.zeros(29)], (6, 1))
        return {'ok': True, 'passed': True, 'world': world.tolist(), 'end_torso': [lean, 0]}


def stand_in_loop(tmp_path, client):
    from kimodo_vla.agent.kinematic import KinematicPlanner
    from test_exp3_loop import FK, sample, standing
    q, root = standing()
    obs = sample(1., q, root)
    planner = KinematicPlanner(tmp_path, fk=FK, client=client)

    class Loop:
        pass
    loop = Loop()
    loop.planner, loop.history, loop.heading, loop.hands, loop.run = planner, [obs], np.eye(3), np.zeros(2), tmp_path
    return loop, obs


@pytest.mark.parametrize('case', ['accepted', 'lean', 'refused'])
def test_planner_check_answers_and_leaves_the_planner_as_it_was(tmp_path, case):
    from exp5_tool import planner_check
    loop, obs = stand_in_loop(tmp_path, None)
    client = FakeClient(obs, refuse_upright=case == 'lean', refuse_all=case == 'refused')
    loop.planner.client = client
    loop.planner.torso, loop.planner.queue = (5, 0), 'queued'
    before = {k: (v.copy() if isinstance(v, (list, dict)) else v) for k, v in loop.planner.__dict__.items()}
    target = (np.asarray(obs['wrist_pos'][0])+[.1, 0, 0]).tolist()
    answer = planner_check(loop, {'left': {'position': target}}, heading_deg=90.)
    assert loop.planner.torso == (5, 0) and loop.planner.queue == 'queued' and loop.planner.log == []
    assert set(loop.planner.__dict__) == set(before) and loop.planner.client is client
    if case == 'accepted':
        assert answer == {'accepted': True}
    elif case == 'lean':
        assert answer == {'accepted': True, 'with_torso_lean_deg': 10}
    else:
        assert answer['accepted'] is False and answer['reason_code'] == 'HAND_REACH_LIMIT'
        assert answer['beyond_arm_reach_m'] == pytest.approx({'left': .06, 'right': -.05})
        # O is the reference heading (0 here): +x 8 cm, -y 2 cm; the robot faces +y (heading 90): back 2 cm... in its frame
        shift = answer['planner_suggests_body_shift_m']
        assert shift['forward'] == pytest.approx(-.02) and shift['left'] == pytest.approx(-.08)
        assert answer['reason'].startswith('HITCH refused: PLAN_REJECTED')


# ---- the tool arm in the toy world ------------------------------------------------------------------
def test_tool_arm_is_step_1_plus_the_block():
    from exp4_ladder import NOTES
    from exp5_arms import TOOL_NOTE, ToolCommander, ToolFollower
    t4 = toy()
    seen = []

    class Watch(ScriptedCommander):
        def next(self, observation, image=None, error=None):
            seen.append(observation)
            return super().next(observation, image, error)
    commander = ToolCommander(Watch(ToolFollower()), t4.reference(), .05)
    world = t4.World()
    records = t4.run(commander, world)
    assert world.box()['position'][2] == pytest.approx(.6477+.105)       # placed in the toy world
    assert all('geometry_tool' in o for o in seen)
    assert all(o['task'] == f"{t4.OBS0['task']}\n{NOTES[1]}\n{TOOL_NOTE}" for o in seen)
    parts = [next(iter(o['geometry_tool'])) for o in seen]
    assert parts[:3] == ['grasp']*3 and 'place' in parts
    # after the model opened the hands on the board: only the outward directions (the follower moves out along them)
    opened = [o for o in seen if all(o['robot']['hands'][s] == 'open' for s in ('left', 'right'))
              and box_of(o)['position'][2] < .8]
    assert opened and all(o['geometry_tool'] == {'place': {'release_outward': o['geometry_tool']['place']['release_outward']}}
                          for o in opened)
    model = [r for r in records if r['ladder']['source'] == 'model']
    assert [r['command']['type'] for r in model][:4] == ['hand_pose', 'hand', 'hand_pose', 'hand_pose']   # approach, close, contact, press
    first = [r for r in model if r['command']['type'] == 'hand_pose']
    contact, press = first[1]['command']['hands'], first[2]['command']['hands']
    from exp5_tool import CLOSED_REACH_M
    for s in ('left', 'right'):         # the stand-in's own press: CLOSED_REACH_M further in along the face's inward direction
        d = np.asarray(press[s]['position'])-np.asarray(contact[s]['position'])
        assert np.linalg.norm(d) == pytest.approx(CLOSED_REACH_M) and np.allclose(d/np.linalg.norm(d), contact[s]['palm'])
    assert all(r['ladder']['arm'] == 'tool' for r in model) and not any(r.get('not_executed') for r in records)
    assert records[-1]['command']['type'] == 'done' and [r['command']['type'] for r in model][-3:] == ['hand', 'hand_pose', 'done']
    # the reference's part is step 1's: its records are budget-exempt and the approach is the reference's own walk
    plain = t4.World()
    t4.run(t4.reference(), plain)
    approach = t4.executed(plain)[:t4.executed(plain).index('hand_pose')]
    assert [(r['ladder']['source'], r['command']['type']) for r in records[:len(approach)]] == [('reference', c) for c in approach]


def test_tool_arm_blocks_a_walk_as_step_1():
    from exp5_arms import ToolCommander
    t4 = toy()
    model = t4.Model(lambda o, n: {'type': 'walk', 'forward_m': .3, 'left_m': 0.} if n == 1 else {'type': 'done'})
    records = t4.run(ToolCommander(model, t4.reference(), .05), t4.World())
    assert [r.get('not_executed') is not None for r in records if r['ladder']['source'] == 'model'] == [True, False]


# ---- the reverse arm in the toy world ------------------------------------------------------------------
def reference_as_model():
    from exp5_arms import ReferenceAsModel
    config = load_config(CONFIG)
    spec = config['commanders']['reference_as_model']
    return ScriptedCommander(ReferenceAsModel(**spec['options']), config['limits'])


def test_reverse_arm_with_the_reference_as_its_model():
    from exp5_arms import REVERSE_NOTE, ReverseCommander
    t4 = toy()
    commander = ReverseCommander(reference_as_model(), t4.reference(), .05)
    world = t4.World()
    records = t4.run(commander, world)
    assert world.box()['position'][2] == pytest.approx(.6477+.105)
    triggers = [r['ladder']['trigger'] for r in records if r['ladder'].get('trigger')]
    assert triggers[:2] == ['reach', 'grip'] and triggers[-2:] == ['set_down', 'release'] and set(triggers[2:-2]) == {'insert'}
    model = [r for r in records if r['ladder']['source'] == 'model']
    assert not any(r.get('budget_exempt') for r in model)
    assert all(r.get('budget_exempt') for r in records if r['ladder']['source'] == 'reference')
    # every hand_pose the model sent was a trigger; walks, turns and toggles were its own
    assert all(r['ladder'].get('trigger') for r in model if r['command']['type'] == 'hand_pose')
    assert {r['command']['type'] for r in model} >= {'walk', 'turn', 'hand', 'hand_pose', 'done'}
    # the reach segment is the reference's via, over, pre: one trigger + two exempt commands
    first = next(i for i, r in enumerate(records) if r['ladder'].get('trigger') == 'reach')
    assert [r['ladder']['source'] for r in records[first:first+3]] == ['model', 'reference', 'reference']
    plain = t4.World()
    ref = t4.run(t4.reference(), plain)
    poses = [r['command'] for r in ref if r['command']['type'] == 'hand_pose'][:3]
    assert [r['command'] for r in records[first:first+3]] == poses       # same stance here, so the same targets


def test_reverse_arm_note_and_not_executed():
    from exp5_arms import REVERSE_NOTE, REVERSE_REASONS, ReverseCommander
    t4 = toy()
    replies = iter([{'type': 'hand', 'left': 'close'},                          # one hand closed: mixed
                    {'type': 'hand_pose', 'duration_s': 1., 'hands': {'left': {'position': [-1.3, -4.9, .9]}}},
                    {'type': 'done'}])
    model = t4.Model(lambda o, n: next(replies))
    records = t4.run(ReverseCommander(model, t4.reference(), .05), t4.World())
    assert model.seen[0][0]['task'] == f"{t4.OBS0['task']}\n{REVERSE_NOTE}"
    assert records[1]['not_executed'] == REVERSE_REASONS['mixed'] and records[1]['ladder']['trigger'] == 'mixed'
    assert model.seen[2][1] == f"not executed: {REVERSE_REASONS['mixed']}"


def test_reverse_arm_refused_reference_command_drops_its_segment():
    from exp5_arms import ReverseCommander
    t4 = toy()
    replies = iter([{'type': 'hand_pose', 'duration_s': 1., 'hands': {'left': {'position': [-1.3, -4.9, .9]}}},
                    {'type': 'done'}])
    model = t4.Model(lambda o, n: next(replies))
    commander = ReverseCommander(model, t4.reference(), .05)
    o = copy.deepcopy(t4.OBS0)
    first = commander.next(o)
    assert first['ladder']['trigger'] == 'reach' and len(commander.pending) == 2
    o['last_command'] = {'command': first['command'], 'status': 'planner_refused', 'error': 'HITCH refused: ...'}
    second = commander.next(o, None, 'planner_refused: HITCH refused: ...')
    assert second['ladder']['source'] == 'model' and commander.pending == []
    assert model.seen[1][1] == 'planner_refused: HITCH refused: ...'      # the planner's words go back to the model


# ---- the loop's done tail ----------------------------------------------------------------------------
@pytest.mark.parametrize('tail', [None, 1.0])
def test_done_tail(tmp_path, tail):
    from test_exp3_loop import FK, ListCommander, StandInPlanner, drive
    from kimodo_vla.agent.episode_log import load_episode
    from kimodo_vla.agent.loop import CommandLoopPolicy
    commander = ListCommander([{'type': 'turn', 'left_deg': 10}, {'type': 'done'}])
    budgets = {} if tail is None else {'done_tail_s': tail}
    policy = CommandLoopPolicy(None, None, tmp_path, config={'budgets': budgets}, task_text='t', planner=StandInPlanner(),
                               commander=commander, fk=FK)
    drive(policy, steps=400)
    episode = load_episode(tmp_path)
    summary = episode['summary']
    assert summary['end_reason'] == 'commander_done' and len(commander.seen) == 2      # never asked after done
    if tail is None:
        assert 'done_time' not in summary and not (tmp_path/'loop'/'done.json').exists()
        assert 'done_tail_s' not in summary['budgets']           # logged budgets exactly as before
    else:
        done = json.loads((tmp_path/'loop'/'done.json').read_text())['done_time']
        assert summary['done_time'] == done and summary['time'] == pytest.approx(done+tail, abs=.021)


# ---- the analysis' readings ---------------------------------------------------------------------------
def test_staged_readouts_and_cut():
    from exp5_analysis import cut_at, staged
    layer = {'name': 'shelf_target_layer', 'min': [-3., -4., .65], 'max': [-2., -3., .65]}
    box = lambda x, y, z: {'name': 'box', 'position': [x, y, z]}
    step = lambda t, closed, b: {'time': t, 'hands_closed': closed, 'objects': [b]}
    steps = [step(0., [False, False], box(0, 0, .85)), step(1., [True, True], box(0, 0, .87)),
             step(2., [True, True], box(0, 0, .91)),                  # lifted 6 cm with both hands closed
             step(3., [True, True], box(-2.5, -3.5, .85)),            # carried in over the board, as high as at the start
             step(4., [False, False], box(-2.5, -3.5, .75))]
    episode = {'scene': {'objects': [box(0, 0, .85), layer]}, 'steps': steps, 'commands': [{'time': 0.}, {'time': 3.5}],
               'episode': {'success': True}}
    assert staged(episode, .05) == (True, True)
    early = cut_at(episode, 2.)
    assert staged(early, .05) == (True, False) and len(early['commands']) == 1 and early['episode'] is None
    opened = copy.deepcopy(episode)
    opened['steps'][2]['hands_closed'] = [True, False]                # a hand opened before the box went in
    opened['steps'][3]['hands_closed'] = [True, True]
    assert staged(opened, .05) == (False, False)


def test_readme_prompt_paragraphs_are_the_code_s():
    from exp5_arms import REVERSE_NOTE, TOOL_NOTE
    text = (HERE/'README.md').read_text()
    blocks = [b.split('```', 1)[0].strip() for b in text.split('```text\n')[1:]]
    assert REVERSE_NOTE in blocks and TOOL_NOTE in blocks


def test_dry_run_audit_compares_only_executed_requests(tmp_path):
    from exp5_tool import DryRunAudit

    class Fixed:
        def __init__(self, world):
            self.world, self.n = world, 0

        def plan(self, message):
            self.n += 1
            return {'ok': True, 'world': self.world}
    (tmp_path/'loop').mkdir()
    main, twin = Fixed([[1., 2.]]), Fixed([[1., 2.]])
    audit = DryRunAudit(main, twin, tmp_path)
    audit.exp5_dry_run = True
    audit.plan({'request': {'hands': {}}})            # a dry run: not compared, the twin never sees it
    audit.exp5_dry_run = False
    audit.plan({'request': {'walk': {}}})
    twin.world = [[1., 2.000001]]
    audit.plan({'request': {'walk': {}}})
    rows = [json.loads(l) for l in (tmp_path/'loop'/'dryrun-audit.jsonl').read_text().splitlines()]
    assert [r['same'] for r in rows] == [True, False] and main.n == 3 and twin.n == 2


def test_reverse_check_table_variant_triggers_over_the_table():
    from exp5_arms import ReferenceAsModel, ReverseCommander
    t4 = toy()
    config = load_config(CONFIG)
    spec = config['commanders']['reference_as_model_table']
    commander = ReverseCommander(ScriptedCommander(ReferenceAsModel(**spec['options']), config['limits']), t4.reference(), .05)
    records = t4.run(commander, t4.World())
    triggers = [r['ladder']['trigger'] for r in records if r['ladder'].get('trigger')]
    assert triggers[:3] == ['reach', 'grip', 'insert']
    i = next(i for i, r in enumerate(records) if r['ladder'].get('trigger') == 'insert')
    nxt = next(r for r in records[i+1:] if r['ladder']['source'] == 'model')
    assert nxt['command'] == {'type': 'walk', 'forward_m': -0.35, 'left_m': 0.0}        # then the script's walk back


def test_over_board_uses_the_turned_board():
    from exp5_tool import over_board
    t4 = toy()
    layer = next(x for x in t4.OBS0['objects'] if x['name'] == 'shelf_target_layer')     # turned -6.6 degrees
    o = layer['oriented']
    yaw = np.radians(o['yaw_deg'])
    across = np.array([-np.sin(yaw), np.cos(yaw)])
    centre = np.asarray(o['center'][:2])
    assert over_board(centre.tolist(), layer)
    inside = centre+across*(o['size'][1]/2-.01)
    assert over_board(inside.tolist(), layer)
    # beside the board's long sides near its ends: outside the turned board, yet inside the axis-aligned region
    along = np.array([np.cos(yaw), np.sin(yaw)])
    points = [centre+i*(o['size'][0]/2-.05)*along+j*(o['size'][1]/2+.02)*across for i in (-1, 1) for j in (-1, 1)]
    in_region = [p for p in points if all(layer['min'][k] <= p[k] <= layer['max'][k] for k in (0, 1))]
    assert in_region and not any(over_board(p.tolist(), layer) for p in in_region)


def test_tool_note_says_contact_does_not_hold():
    from exp5_arms import TOOL_NOTE
    assert 'only touches the face and presses on it with no force' in TOOL_NOTE


def test_a_region_refusal_is_an_infrastructure_failure(monkeypatch):
    """Gemini's 400 'User location is not supported' is the route, not the model: infra_failure, not an invalid reply."""
    from PIL import Image
    from kimodo_vla.vlm import backends
    monkeypatch.setenv('GEMINI_API_KEY', 'AIzaSECRETSECRET')
    config = {'model': 'm', 'base_url': 'https://example.invalid/v1beta', 'request': {}, 'transport_retries': 4}
    body = '{"error": {"code": 400, "message": "User location is not supported for the API use.", "status": "FAILED_PRECONDITION"}}'
    record = backends.GeminiBackend(config, lambda *a: (400, {'error_body': body}), sleep=lambda s: None).generate(
        Image.new('RGB', (4, 4)), 'p', 64)
    assert record['infra_failure'] and record['region_refused'] and record['transport_retries'] == 0
    other = backends.GeminiBackend(config, lambda *a: (400, {'error_body': 'bad request'}), sleep=lambda s: None).generate(
        Image.new('RGB', (4, 4)), 'p', 64)
    assert not other['infra_failure'] and 'region_refused' not in other


def test_a_billing_refusal_is_an_infrastructure_failure(monkeypatch):
    """402 'prepayment credits are depleted' is the account, not the model: infra_failure, not an invalid reply."""
    from PIL import Image
    from kimodo_vla.vlm import backends
    monkeypatch.setenv('GEMINI_API_KEY', 'AIzaSECRETSECRET')
    config = {'model': 'm', 'base_url': 'https://example.invalid/v1beta', 'request': {}, 'transport_retries': 4}
    body = '{"error": {"code": 402, "message": "Your prepayment credits are depleted."}}'
    record = backends.GeminiBackend(config, lambda *a: (402, {'error_body': body}), sleep=lambda s: None).generate(
        Image.new('RGB', (4, 4)), 'p', 64)
    assert record['infra_failure'] and record['billing_refused'] and record['transport_retries'] == 0
    quota = backends.GeminiBackend(config, lambda *a: (429, {'error_body': 'insufficient_quota'}), sleep=lambda s: None).generate(
        Image.new('RGB', (4, 4)), 'p', 64)
    assert quota['infra_failure'] and quota['billing_refused']


def test_codex_cli_backend_reads_the_event_stream_and_flags_failures(tmp_path, monkeypatch):
    """The Codex CLI backend: reply text, usage, non-message items; a usage-limit or timeout call is infrastructure."""
    import subprocess
    from PIL import Image
    from kimodo_vla.vlm import backends

    class Done:
        def __init__(self, stdout, code=0):
            self.stdout, self.stderr, self.returncode = stdout, '', code

    def ok(command, **kw):
        if command[1] == '--version':
            return Done('codex-cli 0.174.0\n')
        assert command[1] == 'exec' and kw['stdin'] == subprocess.DEVNULL and '-i' in command and command[-2] == '--'
        assert 'model_reasoning_effort="medium"' in command and command[command.index('-m')+1] == 'gpt-6.2-astra'
        Path(command[command.index('-o')+1]).write_text('{"type": "done"}')
        events = [{'type': 'thread.started'},
                  {'type': 'item.completed', 'item': {'type': 'error', 'message': 'Code Mode is unavailable because ...'}},
                  {'type': 'turn.started'},
                  {'type': 'item.completed', 'item': {'type': 'reasoning', 'text': '...'}},
                  {'type': 'item.completed', 'item': {'type': 'command_execution', 'command': 'ls'}},
                  {'type': 'item.completed', 'item': {'type': 'agent_message', 'text': '{"type": "done"}'}},
                  {'type': 'turn.completed', 'usage': {'input_tokens': 25500, 'cached_input_tokens': 20000, 'output_tokens': 50}}]
        return Done('\n'.join(json.dumps(e) for e in events))
    config = {'model': 'gpt-6.2-astra', 'reasoning_effort': 'medium', 'timeout_s': 60}
    record = backends.CodexCliBackend(config, run=ok).generate(Image.new('RGB', (4, 4)), 'prompt', 400)
    assert record['text'] == '{"type": "done"}' and not record['infra_failure']
    assert record['input_tokens'] == 25500 and record['output_tokens'] == 50 and record['codex_version'] == 'codex-cli 0.174.0'
    assert record['non_message_items'] == ['command_execution'] and record['reasoning_items'] == 1
    assert record['cli_notices'] == ['Code Mode is unavailable because ...']

    def limited(command, **kw):
        if command[1] == '--version':
            return Done('codex-cli 0.174.0\n')
        return Done(json.dumps({'type': 'turn.failed', 'error': {'message': "You've hit your usage limit."}}), code=1)
    record = backends.CodexCliBackend(config, run=limited).generate(Image.new('RGB', (4, 4)), 'prompt', 400)
    assert record['infra_failure'] and record['codex_failure'] and record['text'] == '' and 'usage limit' in record['error_summary']

    def slow(command, **kw):
        if command[1] == '--version':
            return Done('codex-cli 0.174.0\n')
        raise subprocess.TimeoutExpired(command, 60)
    record = backends.CodexCliBackend(config, run=slow).generate(Image.new('RGB', (4, 4)), 'prompt', 400)
    assert record['infra_failure'] and record['error_summary'].startswith('timeout')


def test_codex_cli_gets_the_launchers_api_proxy(monkeypatch):
    """run_oracle.py keeps the usual proxy variables off and passes KVLA_API_*_PROXY; the CLI must get them back."""
    from kimodo_vla.vlm import backends
    monkeypatch.delenv('https_proxy', raising=False)
    monkeypatch.delenv('HTTPS_PROXY', raising=False)
    monkeypatch.setenv('KVLA_API_HTTPS_PROXY', 'http://127.0.0.1:7890')
    monkeypatch.setenv('ALL_PROXY', 'socks5://127.0.0.1:7891')
    env = backends.CodexCliBackend.environment()
    assert env['https_proxy'] == env['HTTPS_PROXY'] == 'http://127.0.0.1:7890' and 'ALL_PROXY' not in env
    assert '127.0.0.1' in env['NO_PROXY']
    monkeypatch.delenv('KVLA_API_HTTPS_PROXY')
    monkeypatch.delenv('ALL_PROXY')
    assert 'HTTPS_PROXY' not in backends.CodexCliBackend.environment()


# ---- the added "write a program" control --------------------------------------------------------
def write_program(tmp_path, body, cell='a'):
    path = tmp_path/cell/'program.py'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body)
    return path


def test_program_wrapping_the_reference_places_the_box(tmp_path):
    from exp5_program import ProgramCommander
    t4 = toy()
    config = load_config(CONFIG)
    options = {**config['commanders']['scripted_hitch_main2']['options'], 'task': 'pp_box'}
    path = write_program(tmp_path, f'from exp3_scripted import TaskScript\nS = TaskScript(**{options!r})\n'
                                   'def act(observation, error):\n    return S.next(observation)\n')
    commander = ProgramCommander(path, config['limits'], .05)
    world = t4.World()
    records = t4.run(commander, world)
    assert world.box()['position'][2] == pytest.approx(.6477+.105)
    assert all(r['source'] == 'program' and r['error'] is None for r in records)
    assert records[-1]['command']['type'] == 'done' and 'geometry_tool' not in records[0]


def test_program_with_the_tool_sees_the_tool_arms_block(tmp_path):
    from exp5_program import ProgramCommander
    from exp5_tool import tool_block
    t4 = toy()
    path = write_program(tmp_path, 'import json\nSEEN = []\ndef act(observation, error):\n'
                                   '    SEEN.append(observation)\n    return None\n', 'b')
    commander = ProgramCommander(path, load_config(CONFIG)['limits'], .05, tool=True)
    record = commander.next(copy.deepcopy(t4.OBS0))
    seen = commander.module.SEEN
    assert record['command']['type'] == 'done'
    assert seen[0]['geometry_tool'] == record['geometry_tool'] == tool_block(t4.OBS0, 'free', None)
    assert 'geometry_tool' not in t4.OBS0 and seen[0]['task'] == t4.OBS0['task']   # a copy; the task line unchanged


@pytest.mark.parametrize('body, code', [
    ('def act(observation, error):\n    raise ValueError("no box")\n', 'program_error: ValueError: no box'),
    ('import time\ndef act(observation, error):\n    while True:\n        time.sleep(.01)\n', 'program_timeout'),
    ('def act(observation, error):\n    return 42\n', 'program_error: act returned int'),
    ('def act(observation, error):\n    return {"type": "fly"}\n', None),
    ('def act(observation, error)\n    return None\n', 'program_error: loading failed (SyntaxError'),
])
def test_program_failures_are_the_programs_own(tmp_path, body, code):
    from exp5_program import ProgramCommander
    t4 = toy()
    commander = ProgramCommander(write_program(tmp_path, body), load_config(CONFIG)['limits'], .05, timeout_s=.3)
    record = commander.next(copy.deepcopy(t4.OBS0))
    assert record['command'] is None and record['error']
    assert code is None or record['error'].startswith(code)
    assert not record.get('infra_failure')


def test_program_gets_the_refusal_and_may_return_json_text(tmp_path):
    from exp5_program import ProgramCommander
    t4 = toy()
    path = write_program(tmp_path, 'GOT = []\ndef act(observation, error):\n    GOT.append(error)\n'
                                   '    return \'{"type": "turn", "left_deg": 10}\'\n')
    commander = ProgramCommander(path, load_config(CONFIG)['limits'], .05)
    record = commander.next(copy.deepcopy(t4.OBS0), None, 'invalid_command: unknown type')
    assert record['command']['type'] == 'turn' and record['error'] is None
    assert commander.module.GOT == ['invalid_command: unknown type']


def test_program_cells_in_the_configuration(monkeypatch, tmp_path):
    from exp5_arms import make_commander
    config = load_config(CONFIG)
    cells = {k: v for k, v in config['commanders'].items() if k.startswith('program_')}
    assert sorted(cells) == ['program_a', 'program_b', 'program_c', 'program_d', 'program_d2']
    assert [cells[f'program_{c}']['tool'] for c in ('a', 'b', 'c', 'd', 'd2')] == [False, True, False, True, True]
    write_program(tmp_path, 'def act(observation, error):\n    return None\n', 'c')
    monkeypatch.setenv('KVLA_EXP5_PROGRAMS', str(tmp_path))
    commander = make_commander(cells['program_c'], config, None, 'pp_box')
    assert commander.limits == {**config['limits'], **config['commanders']['codex_gpt']['limits']}
    assert commander.path == tmp_path/'c'/'program.py' and not commander.tool


def fake_dev_run(tmp_path, tool):
    t4 = toy()
    run = tmp_path/'exp5dev-pp_box-tool_codex-dcx-s90002'
    (run/'loop').mkdir(parents=True)
    o0 = copy.deepcopy(t4.OBS0)
    o1 = {**copy.deepcopy(t4.OBS0), 'last_command': {'command': {'type': 'turn', 'left_deg': 10}, 'status': 'completed'}}
    o2 = {**copy.deepcopy(t4.OBS0), 'last_command': {'command': {'type': 'walk', 'forward_m': 1.}, 'status': 'planner_refused',
                                                    'error': 'too far'}}
    block = {'grasp': {'faces': 'x'}} if tool else None
    rows = [{'call': 0, 'time': .7, 'observation': o0, 'command': {'type': 'turn', 'left_deg': 10}, 'error': None},
            {'call': 1, 'time': 2., 'observation': o1, 'command': None, 'error': 'invalid_command: x', 'raw': '{"type": "x"}',
             'geometry_tool': block},
            {'call': 2, 'time': 3., 'observation': o2, 'command': {'type': 'done'}, 'error': None, 'geometry_tool': block}]
    (run/'loop'/'vlm.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    return run


@pytest.mark.parametrize('cell', ['a', 'b'])
def test_write_program_interface(tmp_path, cell):
    from exp5_arms import TOOL_NOTE
    import exp5_write_program as w
    config = load_config(CONFIG)
    text = w.interface_text(cell, fake_dev_run(tmp_path, cell == 'b'), config)
    assert w.COMMANDS_HEADER not in text and 'COMMANDS (act returns exactly one' in text
    assert config['tasks']['pp_box']['task_text'] in text and 'def act' not in text and '`act(observation, error)`' in text
    assert 'THE ROBOT' in text and 'Reply with one JSON command' not in text and '{observation}' not in text
    assert (TOOL_NOTE in text) == (cell == 'b') and text.count('Sample observation') == (3 if cell == 'a' else 2)
    assert ('geometry_tool' in text.split('SAMPLE OBSERVATIONS')[1]) == (cell == 'b')


def test_write_program_d2_prompt_is_d_prompt(tmp_path):
    """Cell D generated a second time (d2) gets exactly D's prompt."""
    import exp5_write_program as w
    config = load_config(CONFIG)
    run = fake_dev_run(tmp_path, True)
    assert w.interface_text('d2', run, config) == w.interface_text('d', run, config)


def test_write_program_summary_and_extraction(tmp_path):
    import exp5_write_program as w
    run = fake_dev_run(tmp_path, False)
    judged = {'end_reason': 'commander_done', 'cut': {'lifted': True, 'reached_placement': False, 'success': False,
                                                       'link': '3'}}
    out = json.loads(w.episode_summary(run, judged))
    assert [r['call'] for r in out['calls']] == [0, 1, 2]
    assert out['calls'][0]['result']['status'] == 'completed' and out['calls'][1]['returned'] == '{"type": "x"}'
    assert out['calls'][1]['error'] == 'invalid_command: x' and out['calls'][2]['result'] is None
    assert out['readouts'] == {'lifted': True, 'reached_placement': False, 'success': False, 'failed_at': '3'}
    assert w.extract_program('a\n```python\nx = 1\n```\nb\n```python\ndef act(o, e):\n    return None\n```\n') == \
        'def act(o, e):\n    return None\n'
    assert w.extract_program('no code') is None


def test_write_program_codex_command(monkeypatch):
    import exp5_write_program as w
    monkeypatch.setenv('CODEX_BIN', '/x/codex')
    first, _ = w.codex_command()
    again, _ = w.codex_command('thread-1')
    assert first[:2] == ['/x/codex', 'exec'] and again[:3] == ['/x/codex', 'exec', 'resume']
    assert '--ephemeral' not in first and first[-1] == '-' and again[-2:] == ['thread-1', '-']
    for cmd in (first, again):
        assert 'model_reasoning_effort="medium"' in cmd and 'gpt-6.2-astra' in cmd and 'sandbox_mode="read-only"' in cmd


def test_write_program_check_on_the_samples(tmp_path):
    import exp5_write_program as w
    run = fake_dev_run(tmp_path, False)
    good = write_program(tmp_path, 'def act(observation, error):\n    return {"type": "turn", "left_deg": 10}\n', 'good')
    bad = write_program(tmp_path, 'def act(observation, error):\n    if observation.get("last_command"):\n'
                                  '        raise KeyError("pelvis")\n    return {"type": "turn", "left_deg": 1}\n', 'bad')
    assert w.check_program(good, run, False) == []
    errors = w.check_program(bad, run, False)
    assert len(errors) == 3 and errors[0].startswith('on the sample observation first: out_of_range')
    assert 'program_error: KeyError' in errors[1] and 'Traceback' in errors[1]


def test_write_program_selfcheck_rounds(tmp_path, monkeypatch):
    import exp5_write_program as w
    run = fake_dev_run(tmp_path, False)
    monkeypatch.setenv('KVLA_EXP5_PROGRAMS', str(tmp_path/'programs'))
    folder = tmp_path/'programs'/'a'
    (folder/'empty').mkdir(parents=True)
    (folder/'session.json').write_text(json.dumps({'cell': 'a', 'thread_id': 't', 'turns': 1}))
    w.save_version(folder, 0, 'def act(observation, error):\n    return 1/0\n')
    replies = iter(['```python\ndef act(observation, error)\n```', '```python\ndef act(observation, error):\n'
                    '    return {"type": "turn", "left_deg": 10}\n```'])
    prompts = []

    def fake_codex(folder_, k, prompt, session=None):
        prompts.append((k, session, prompt))
        return next(replies), session, [], None
    monkeypatch.setattr(w, 'run_codex', fake_codex)
    assert w.selfcheck('a', run) is True
    session = json.loads((folder/'session.json').read_text())
    assert [len(r['errors']) > 0 for r in session['selfchecks'][0]] == [True, True, False] and session['turns'] == 3
    assert [p[:2] for p in prompts] == [(1, 't'), (2, 't')] and 'ZeroDivisionError' in prompts[0][2]
    assert 'nothing was simulated' in prompts[0][2] and 'SyntaxError' in prompts[1][2]
    assert (folder/'versions'/'v2.py').read_text() == (folder/'program.py').read_text()


# ---- the "see the positions yourself" cell ------------------------------------------------------------
def frozen_prompt():
    from kimodo_vla.agent.commander import load_prompt
    return load_prompt(HERE.parent/'experiment3'/'vlm-config.md')


def test_vision_template_changes_only_the_named_parts():
    import exp5_vision as v
    frozen = frozen_prompt()
    t = v.vision_template(frozen)
    assert v.OBSERVATION_OLD not in t and v.OBSERVATION_NEW in t
    assert 'THE CAMERA' in t and '"type": "measure"' in t and '"note": {"box": [x, y, z]}' in t
    lines = t.split('\n')
    done = next(i for i, line in enumerate(lines) if line.startswith('{"type": "done"}'))
    assert lines[done+1].startswith('{"type": "measure"')
    # removing the additions gives the frozen template back
    back = (t.replace(v.CAMERA_SECTION, '').replace(v.NOTE_SECTION, '').replace(v.MEASURE_LINE, '')
            .replace(v.OBSERVATION_NEW, v.OBSERVATION_OLD))
    assert back == frozen


def camera_pose(yaw_deg=30., pitch_deg=40.):
    from scipy.spatial.transform import Rotation
    # optical frame: x right, y down, z forward; looking along the robot's heading, tilted down by pitch
    base = np.array([[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]])      # columns: right=-y, down=-z, forward=+x
    R = Rotation.from_euler('zy', [yaw_deg, pitch_deg], degrees=True).as_matrix() @ base
    return np.array([[243.2, 0, 320], [0, 243.2, 240], [0, 0, 1.]]), R, np.array([-1.5, -5., 1.27])


def test_vision_measure_inverts_project():
    import exp5_vision as v
    K, R, t = camera_pose()
    point = t + R @ np.array([.2, .1, 1.4])
    u, vv, z = v.project(point, K, R, t)
    depth = np.full((480, 640), np.nan)
    depth[int(round(vv))-1:int(round(vv))+2, int(round(u))-1:int(round(u))+2] = z
    p, d = v.measure(depth, K, R, t, u, vv)
    assert np.allclose(p, point, atol=1e-6) and abs(d-z) < 1e-9
    assert v.measure(np.full((480, 640), np.nan), K, R, t, u, vv) is None
    block = v.camera_block(K, R, t)
    assert np.allclose(block['forward'], R[:, 2], atol=1e-4) and block['fx'] == 243.2


def test_vision_check_pixels_and_note():
    import exp5_vision as v
    from kimodo_vla.agent.commands import CommandError
    assert v.check_pixels({'type': 'measure', 'pixels': [[0, 0], [639, 479]]}) == [(0., 0.), (639., 479.)]
    for bad in ({'type': 'measure', 'pixels': []}, {'type': 'measure', 'pixels': [[640, 0]]},
                {'type': 'measure', 'pixels': [[1, 2, 3]]}, {'type': 'measure', 'pixels': [[1, 2]]*9},
                {'type': 'measure', 'pixels': [[1, 2]], 'extra': 1}):
        with pytest.raises(CommandError):
            v.check_pixels(bad)
    assert v.note_box('{"type": "done", "note": {"box": [1, 2, 3]}}') == [1., 2., 3.]
    assert v.note_box('{"type": "done", "note": {"box": null}}') is None
    # the frozen check accepts and drops the note
    from kimodo_vla.agent.commands import parse
    assert parse('{"type": "turn", "left_deg": 10, "note": {"box": [1, 2, 3]}}') == {'type': 'turn', 'left_deg': 10.}


def test_vision_leaks_finds_truth_numbers():
    import exp5_vision as v
    objects = [{'name': 'box', 'position': [-0.41559, -5.6065, 0.8496], 'size': [0.21, 0.21, 0.21]}]
    assert v.leaks('{"robot": {"pelvis": [-1.59, -4.99, 0.78]}, "n": 12}', objects) == []
    hits = v.leaks('x [-0.416, -5.607, 0.85] size 0.21 and 3e-2', objects)
    assert [h['printed'] for h in hits] == ['-0.416', '-5.607', '0.85', '0.21']
    box = {'position': [0, 0, 1.], 'quat_wxyz': [1, 0, 0, 0], 'size': [.2, .2, .2]}
    assert abs(v.box_surface_distance([0, 0, 1.1], box)) < 1e-9 and abs(v.box_surface_distance([0, 0, 1.15], box)-.05) < 1e-9
    assert abs(v.box_surface_distance([0, 0, 1.], box)-.1) < 1e-9


class FakeBackend:
    name = 'codex'

    def __init__(self, replies):
        self.replies, self.prompts = list(replies), []

    def generate(self, image, prompt, max_tokens):
        self.prompts.append(prompt)
        return {'text': self.replies.pop(0), 'latency_s': .1, 'input_tokens': 10, 'output_tokens': 2}


def vision_loop(tmp_path, time_s=3.):
    import types
    K, R, t = camera_pose()
    (tmp_path/'loop').mkdir(parents=True, exist_ok=True)
    depth = np.full((480, 640), 1.5, dtype=np.float32)
    np.savez_compressed(tmp_path/'loop'/'capture-000.npz', rgb=np.zeros((480, 640, 3), np.uint8), K=K,
                        camera_position=np.zeros(3), camera_rotation=np.eye(3), time=10.+time_s,
                        camera_position_live=t, camera_rotation_live=R, depth=depth)
    return types.SimpleNamespace(run=tmp_path, start_time=10.)


def vision_observation(time_s=3.):
    return {'task': 'Pick up the box from the table and put it on the shelf.', 'time_s': time_s,
            'budget': {'commands_left': 40, 'time_left_s': None},
            'robot': {'pelvis': [-1.5, -5., .78], 'heading_deg': 0., 'hands': {'left': 'open', 'right': 'open'}},
            'objects': [{'name': 'box', 'position': [-0.41559, -5.6065, 0.8496]}], 'last_command': None,
            'recent_commands': []}


def test_vision_commander_measures_then_commands(tmp_path):
    import exp5_vision as v
    backend = FakeBackend(['{"type": "measure", "pixels": [[320, 240], [10, 10]], "note": {"box": null}}',
                           '{"type": "walk", "forward_m": 0.5, "left_m": 0, "note": {"box": [-0.4, -5.6, 0.85]}}'])
    c = v.VisionCommander(backend, None, frozen_prompt(), 'Put it on the lowest board.')
    c.bind(vision_loop(tmp_path))
    record = c.next(vision_observation(), image=None, error=None)
    assert record['command']['type'] == 'walk' and record['error'] is None
    assert record['vision'] == {'model_call': 1, 'measured_before': 1, 'note_box': [-0.4, -5.6, 0.85]}
    first, second = backend.prompts
    assert '-0.416' not in first and '0.85' not in first.split('OBSERVATION')[1]      # no object truth
    assert 'Put it on the lowest board.' in first and '"measures_left": 30' in first and '"measurements": []' in first
    assert '"measures_left": 29' in second and '"call": 0' in second and '"time_s": 3.0' in second
    rows = [json.loads(line) for line in (tmp_path/'loop'/'vision.jsonl').read_text().splitlines()]
    assert [r['kind'] for r in rows] == ['measure', 'command']
    K, R, t = camera_pose()
    assert np.allclose(rows[0]['results'][0]['point'], t+1.5*R[:, 2], atol=1e-3)


def test_vision_commander_measure_limits(tmp_path):
    import exp5_vision as v
    m = '{"type": "measure", "pixels": [[320, 240]]}'
    c = v.VisionCommander(FakeBackend([m]*4), None, frozen_prompt(), 'board')
    c.bind(vision_loop(tmp_path))
    record = c.next(vision_observation(), None, None)
    assert record['command'] is None and record['error'].startswith('measure_limit') and c.measures_used == 3
    c = v.VisionCommander(FakeBackend([m, '{"type": "done"}']), None, frozen_prompt(), 'board')
    c.bind(vision_loop(tmp_path/'b'))
    c.measures_used = v.MEASURE_BUDGET
    record = c.next(vision_observation(), None, None)
    assert record['error'].startswith('measure_limit: the 30')
    bad = v.VisionCommander(FakeBackend(['{"type": "measure", "pixels": [[700, 1]]}']), None, frozen_prompt(), 'board')
    bad.bind(vision_loop(tmp_path/'c'))
    assert bad.next(vision_observation(), None, None)['error'].startswith('measure_pixels')


def test_vision_commander_refuses_a_stale_capture(tmp_path):
    import exp5_vision as v
    c = v.VisionCommander(FakeBackend(['{"type": "done"}']), None, frozen_prompt(), 'board')
    c.bind(vision_loop(tmp_path, time_s=3.))
    with pytest.raises(RuntimeError):
        c.next(vision_observation(time_s=5.), None, None)


def test_vision_config_entries():
    config = load_config(CONFIG)
    for name in ('vision_codex', 'vision_check'):
        spec = config['commanders'][name]
        assert spec['vision'] is True and spec['vlm'] == 'codex_gpt' and spec['file'] == 'exp5_arms.py'


def test_vision_prompt_does_not_depend_on_objects(tmp_path):
    import exp5_vision as v
    c = v.VisionCommander(None, None, frozen_prompt(), 'board')
    o = vision_observation()
    camera = v.camera_block(*camera_pose())
    moved = {**o, 'objects': v.moved_objects(o['objects'])}
    assert moved['objects'][0]['position'][0] != o['objects'][0]['position'][0]
    assert v.fill(c.template, c.shown(o, camera), None) == v.fill(c.template, c.shown(moved, camera), None)


def test_vision_prompt_file_matches_the_code():
    import exp5_vision as v
    text = (HERE/'vision-prompt.txt').read_text()
    assert text.split('\n\n', 1)[1] == v.vision_template(frozen_prompt())
    assert load_config(CONFIG)['commanders']['vision_codex']['board_sentence'] in text.split('\n\n', 1)[0]
