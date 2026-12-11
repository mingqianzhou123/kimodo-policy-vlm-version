"""Experiment 8 (OpenDoor): the evaluation list, the development seeds, the harness, and the door-frame arithmetic."""
import json
import math
from pathlib import Path

import numpy as np

from exp8_eval_episodes import FORMAL_REPEATS, TASK_NAME, official_episodes
from kimodo_vla.agent.commander import load_config

HERE = Path(__file__).resolve().parent


def test_formal_episodes_fixed_by_rule():
    every, formal = official_episodes(), official_episodes(FORMAL_REPEATS)
    assert len(every) == 60 and len(formal) == 30
    assert [(e['group_seed'], e['repeat_idx']) for e in formal] == [(g, r) for g in (0, 1, 2) for r in range(10)]
    assert all(e['task_name'] == TASK_NAME for e in every)
    assert len({e['episode_seed'] for e in every}) == 60


def test_development_seeds_are_not_evaluation_episodes():
    config = load_config(HERE/'exp8_harness.json')
    task = config['tasks']['open_door']
    seeds = set(task['dev_seeds'])|set(task['check_seeds'])
    assert len(seeds) == 20
    used = {e['episode_seed'] for e in official_episodes()}|{0, 1, 2}
    assert not seeds & used


def test_harness_extends_experiment3():
    config = load_config(HERE/'exp8_harness.json')
    assert 'pp_box' in config['tasks'] and 'open_door' in config['tasks']
    assert config['commanders']['look_door']['planner']['name'] == 'hitch'


def test_look_script_has_five_commands():
    from exp8_scripted import LookScript
    from kimodo_vla.agent.commands import validate
    script, out = LookScript(), []
    while (c := script.next({})) is not None:
        out.append(validate(c))
    assert [c['type'] for c in out] == ['walk', 'turn', 'turn', 'hand', 'hand']


def test_door_frame_and_success_parts():
    from arena.door_state import door_frame_coords, success_parts
    # door at the origin, not turned: x_local is x, y_local is y
    assert door_frame_coords([0.3, 0.7], [0., 0.], 0.) == (0.3, 0.7)
    xl, yl = door_frame_coords([1., 0.], [0., 0.], math.pi/2)
    assert abs(xl) < 1e-9 and abs(yl+1.) < 1e-9
    upright = [1., 0., 0., 0.]
    parts = success_parts(np.array([0.1, 0.6, 0.75]), upright, [0., 0.], 0., True, -65.)
    assert parts['standing'] and parts['strict'] and parts['legacy'] and parts['passed_strict_clearance']
    parts = success_parts(np.array([0.1, 0.0, 0.75]), upright, [0., 0.], 0., True, 65.)
    assert parts['strict'] and not parts['legacy']        # the strict rule does not ask for the walk through
    parts = success_parts(np.array([0.1, 0.6, 0.75]), upright, [0., 0.], 0., False, 80.)
    assert not parts['strict'] and parts['legacy']        # the legacy rule ignores the latch and the leaf
    parts = success_parts(np.array([0.1, 0.6, 0.30]), upright, [0., 0.], 0., True, 80.)
    assert not parts['standing'] and not parts['strict'] and not parts['legacy']
    parts = success_parts(np.array([0.1, 0.6, 0.75]), upright, [0., 0.], 0., True, float('nan'))
    assert not parts['leaf_open'] and not parts['strict']


def test_probe_script_commands_validate():
    import numpy as np
    from kimodo_vla.agent.commands import validate
    from exp8_scripted import ProbeScript
    obs = {'robot': {'pelvis': [-1.6, 0.2, 0.78], 'heading_deg': 90.},
           'objects': [{'name': 'doorway', 'from': [-2.57, 2.04, 0], 'to': [-1.47, 2.04, 0], 'through': [0, 1, 0]},
                       {'name': 'door_state', 'handle_link_pos': [-1.636, 1.937, 0.904],
                        'handle_box_min': [-1.802, 1.873, 0.889], 'handle_box_max': [-1.621, 2.038, 0.915]}]}
    s, out = ProbeScript(), []
    while (c := s.next(obs)) is not None:
        out.append(validate(c, None, obs['robot']['pelvis'])['type'])
        if c['type'] == 'walk':   # pretend the walk landed
            obs['robot']['pelvis'] = [obs['robot']['pelvis'][0]-c['left_m'], obs['robot']['pelvis'][1]+c['forward_m'], .78]
    assert out == ['walk', 'hand_pose', 'hand_pose', 'hand_pose', 'hand_pose']
    first = ProbeScript().geometry(obs)
    assert first[2] == -1. and np.allclose(first[3], [-1.666, 1.913], atol=1e-3)


def test_door_script_commands_validate():
    from kimodo_vla.agent.commands import validate
    from exp8_scripted import DoorScript
    obs = {'robot': {'pelvis': [-1.6, 0.2, 0.78], 'heading_deg': 90.},
           'objects': [{'name': 'doorway', 'from': [-2.57, 2.04, 0], 'to': [-1.47, 2.04, 0], 'through': [0, 1, 0]},
                       {'name': 'door_state', 'handle_link_pos': [-1.636, 1.937, 0.904], 'leaf_link_pos': [-2.502, 2.014, .8],
                        'latch_unlocked': False,
                        'handle_box_min': [-1.802, 1.873, 0.889], 'handle_box_max': [-1.621, 2.038, 0.915]}]}
    s, out = DoorScript(), []
    while (c := s.next(obs)) is not None:
        out.append(validate(c, None, obs['robot']['pelvis'])['type'])
        if c['type'] == 'walk':
            obs['robot']['pelvis'] = [obs['robot']['pelvis'][0]-c['left_m'], obs['robot']['pelvis'][1]+c['forward_m'], .78]
        if len(out) == 5:
            obs['objects'][1]['latch_unlocked'] = True
    assert out[:6] == ['walk', 'hand_pose', 'hand_pose', 'hand_pose', 'hand_pose', 'hand_pose'] and out[6:] == ['walk']*2
    assert abs(obs['robot']['pelvis'][0]-(-2.502+0.55)) < 1e-6 and obs['robot']['pelvis'][1] > 2.04+0.7


def test_door_script_tuck_validates():
    import json, pathlib
    from kimodo_vla.agent.commands import validate
    from exp8_scripted import DoorScript
    opts = json.loads((pathlib.Path(__file__).parent/'exp8_harness.json').read_text())['commanders']['door_ref_tuck']['options']
    obs = {'robot': {'pelvis': [-1.6, 0.2, 0.78], 'heading_deg': 90.},
           'objects': [{'name': 'doorway', 'from': [-2.57, 2.04, 0], 'to': [-1.47, 2.04, 0], 'through': [0, 1, 0]},
                       {'name': 'door_state', 'handle_link_pos': [-1.636, 1.937, 0.904], 'leaf_link_pos': [-2.502, 2.014, .8],
                        'latch_unlocked': True,
                        'handle_box_min': [-1.802, 1.873, 0.889], 'handle_box_max': [-1.621, 2.038, 0.915]}]}
    s, out = DoorScript(**opts), []
    while (c := s.next(obs)) is not None:
        out.append(validate(c, None, obs['robot']['pelvis'])['type'])
        if c['type'] == 'walk':
            obs['robot']['pelvis'] = [obs['robot']['pelvis'][0]-c['left_m'], obs['robot']['pelvis'][1]+c['forward_m'], .78]
    assert out[:6] == ['walk']+['hand_pose']*3+['hand_pose', 'hand'] and set(out[6:]) == {'walk'}
    assert abs(obs['robot']['pelvis'][0]-(-2.502+0.65)) < 1e-6 and obs['robot']['pelvis'][1] > 2.04+0.7


def test_judge_rows_and_wilson():
    from exp8_judge import judge_rows, summary, wilson
    part = dict(standing=True, x_local=0.1, y_local=-0.5, legacy=False)
    row = lambda leaf, unl, **kw: {'door': {'leaf_deg': leaf, 'latch_unlocked': unl, 'success_parts': {**part, **kw}}}
    a = judge_rows(True, [row(0, False), row(61, True, y_local=0.6, legacy=True)])
    assert a['arena_strict'] and a['legacy'] and a['through'] and a['where'] == 'success' and a['max_leaf_deg'] == 61
    b = judge_rows(False, [row(0, False), row(20, True)])
    assert b['where'] == 'leaf_below_60' and not b['through']
    c = judge_rows(False, [row(0, False, standing=False)])
    assert c['where'] == 'fell' and c['fell']
    assert summary([a, b, c])['arena_strict']['k'] == 1
    lo, hi = wilson(27, 30)
    assert abs(lo-0.744) < 0.002 and abs(hi-0.965) < 0.002


def test_door_script_tuck3_fallback():
    import json, pathlib
    from kimodo_vla.agent.commands import validate
    from exp8_scripted import DoorScript
    opts = json.loads((pathlib.Path(__file__).parent/'exp8_harness.json').read_text())['commanders']['door_ref_tuck4']['options']
    obs = {'robot': {'pelvis': [-1.6, 0.2, 0.78], 'heading_deg': 90.},
           'objects': [{'name': 'doorway', 'from': [-2.57, 2.04, 0], 'to': [-1.47, 2.04, 0], 'through': [0, 1, 0]},
                       {'name': 'door_state', 'handle_link_pos': [-1.636, 1.937, 0.904], 'leaf_link_pos': [-2.502, 2.014, .8],
                        'latch_unlocked': True,
                        'handle_box_min': [-1.802, 1.873, 0.889], 'handle_box_max': [-1.621, 2.038, 0.915]}]}
    s, out = DoorScript(**opts), []
    while (c := s.next(obs)) is not None:
        validate(c, None, obs['robot']['pelvis'])
        out.append(c)
        obs['last_command'] = {'status': 'completed', 'command': c}
        if c['type'] == 'hand_pose' and c['hands'].get('left', {}).get('palm') not in (None, [0., 0., -1.]):
            obs['last_command']['status'] = 'planner_refused'   # the palm-forward chest pose is refused
        if c['type'] == 'walk':
            obs['robot']['pelvis'] = [obs['robot']['pelvis'][0]-c['left_m'], obs['robot']['pelvis'][1]+c['forward_m'], .78]
    types = [c['type'] for c in out]
    assert types[:8] == ['walk']+['hand_pose']*6+['hand'] and set(types[8:]) == {'walk'}
    assert out[6]['hands']['right']['palm'] == [0., 0., -1.] and out[6]['hands']['right']['fingers'][0] < -0.99


def test_door_script_tuck4_all_refused():
    import json, pathlib
    from kimodo_vla.agent.commands import validate
    from exp8_scripted import DoorScript
    opts = json.loads((pathlib.Path(__file__).parent/'exp8_harness.json').read_text())['commanders']['door_ref_tuck4']['options']
    obs = {'robot': {'pelvis': [-1.6, 0.2, 0.78], 'heading_deg': 90.},
           'objects': [{'name': 'doorway', 'from': [-2.57, 2.04, 0], 'to': [-1.47, 2.04, 0], 'through': [0, 1, 0]},
                       {'name': 'door_state', 'handle_link_pos': [-1.636, 1.937, 0.904], 'leaf_link_pos': [-2.502, 2.014, .8],
                        'latch_unlocked': True,
                        'handle_box_min': [-1.802, 1.873, 0.889], 'handle_box_max': [-1.621, 2.038, 0.915]}]}
    s, out = DoorScript(**opts), []
    while (c := s.next(obs)) is not None and len(out) < 40:
        validate(c, None, obs['robot']['pelvis'])
        out.append(c)
        obs['last_command'] = {'status': 'completed', 'command': c}
        if c['type'] == 'hand_pose' and 'left' in c['hands']:
            obs['last_command']['status'] = 'planner_refused'     # every chest pose refused
        if c['type'] == 'walk':
            obs['robot']['pelvis'] = [obs['robot']['pelvis'][0]-c['left_m'], obs['robot']['pelvis'][1]+c['forward_m'], .78]
    types = [c['type'] for c in out]
    assert types[:9] == ['walk']+['hand_pose']*8 and 'hand' not in types and set(types[9:]) == {'walk'}
    assert obs['robot']['pelvis'][1] > 2.04+0.7


def test_door_script_freezes_lever():
    import copy, json, pathlib
    from exp8_scripted import DoorScript
    opts = json.loads((pathlib.Path(__file__).parent/'exp8_harness.json').read_text())['commanders']['door_ref_tuck5']['options']
    obs = {'robot': {'pelvis': [-1.6, 0.2, 0.78], 'heading_deg': 90.},
           'objects': [{'name': 'doorway', 'from': [-2.57, 2.04, 0], 'to': [-1.47, 2.04, 0], 'through': [0, 1, 0]},
                       {'name': 'door_state', 'handle_link_pos': [-1.636, 1.937, 0.904], 'leaf_link_pos': [-2.502, 2.014, .8],
                        'latch_unlocked': True,
                        'handle_box_min': [-1.802, 1.873, 0.889], 'handle_box_max': [-1.621, 2.038, 0.915]}]}
    s = DoorScript(**opts)
    first = s.geometry(obs)[3].copy()
    moved = copy.deepcopy(obs)
    moved['objects'][1]['handle_box_min'][1] += 0.1
    moved['objects'][1]['handle_link_pos'][1] += 0.1
    assert (s.geometry(moved)[3] == first).all()
    assert DoorScript(**{**opts, 'freeze_lever': False}).geometry(moved)[3][1] > first[1]+0.09


def test_unlock_during():
    from exp8_judge import unlock_during
    rows = [{'time': t, 'door': {'latch_unlocked': t >= 5}} for t in range(10)]
    hp = lambda z: {'type': 'hand_pose', 'hands': {'right': {'position': [0, 0, z]}}}
    cmds = lambda cmd: [{'kind': 'start', 'index': 0, 'time': 4, 'command': cmd}, {'kind': 'end', 'index': 0, 'time': 6}]
    assert unlock_during(rows, cmds(hp(1.0)), 0.92) == 'placing'
    assert unlock_during(rows, cmds(hp(0.86)), 0.92) == 'pressing'
    assert unlock_during(rows, cmds({'type': 'walk'}), 0.92) == 'walking'
    assert unlock_during(rows, [], 0.92) == 'between'
    assert unlock_during([{'time': 0, 'door': {'latch_unlocked': False}}], [], 0.92) == 'never'


def test_door_codex_is_experiment5_codex_cell():
    """Step 4: the model cell is experiment 5's codex_gpt with only the task changed (same page, model, limits)."""
    from kimodo_vla.agent.commander import fill, load_prompt
    mine = load_config(HERE/'exp8_harness.json')['commanders']['door_codex']
    exp5 = load_config(HERE/'../../pilot_experiments2/experiment5/exp5_harness.json')['commanders']['codex_gpt']
    for key in ('kind', 'limits', 'planner', 'backend', 'max_tokens', 'api'):
        assert mine[key] == exp5[key], key
    assert (Path(mine['_dir'])/mine['page']).resolve() == (Path(exp5['_dir'])/exp5['page']).resolve()
    task = load_config(HERE/'exp8_harness.json')['tasks']['open_door']['task_text']
    for fact in ('push door', 'leaf_link_pos', '-20', '60', '36 seconds'):
        assert fact in task
    prompt = fill(load_prompt(Path(mine['_dir'])/mine['page']), {'task': task, 'time_s': 0.6})
    assert task in prompt and 'Reply with one JSON command.' in prompt


def _run_folder(tmp_path, name, success, times, success_at=None, done=None, end='arena_ended'):
    run = tmp_path/name
    (run/'loop').mkdir(parents=True)
    (run/'episode.json').write_text(json.dumps({'success': success}))
    rows = [{'time': t, 'arena_success': success_at is not None and t >= success_at} for t in times]
    (run/'loop'/'steps.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    (run/'loop'/'vlm.jsonl').write_text(json.dumps({'error': None, 'input_tokens': 10, 'output_tokens': 2,
                                                    'latency_s': 3.}) + '\n')
    (run/'loop'/'commands.jsonl').write_text(json.dumps({'kind': 'end', 'status': 'completed'})+'\n')
    (run/'loop'/'summary.json').write_text(json.dumps({'end_reason': end, 'arena_failure_reason': 'success' if success else 'timeout'}))
    if done is not None:
        (run/'loop'/'done.json').write_text(json.dumps({'done_time': done, 'done_tail_s': 6.}))
    return run


def test_model_readings_cut_tail_and_ended_before_done(tmp_path):
    from exp8_judge import model_readings
    a = model_readings(_run_folder(tmp_path, 'a', True, [1., 2., 3.], success_at=3.))
    assert a['cut'] and a['tail'] and a['ended_before_done'] and not a['said_done'] and a['end'] == 'arena_success'
    b = model_readings(_run_folder(tmp_path, 'b', True, [1., 2., 3., 6.], success_at=6., done=2.))
    assert not b['cut'] and b['tail'] and not b['ended_before_done'] and b['said_done']
    c = model_readings(_run_folder(tmp_path, 'c', False, [1., 2., 8.], done=2., end='commander_done'))
    assert not c['cut'] and not c['tail'] and c['end'] == 'commander_done'
    assert a['calls'] == 1 and a['input_tokens'] == 10 and a['commands'] == 1


def test_paired_threshold_against_reference():
    from exp8_judge import paired
    ref = {i: True for i in range(30)}
    assert paired(ref, {i: i < 22 for i in range(30)})['verdict'] == 'a_higher'
    assert paired(ref, {i: i < 23 for i in range(30)})['verdict'] == 'no_difference_measured'
    both = paired(ref, dict(ref))
    assert both['verdict'] == 'no_difference_measured' and both['p'] == 1.
