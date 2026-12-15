"""Experiment 14's own checks: how each cell's prompt is built from cell B's, the configuration entries, the reading
bands. No simulator, no Codex."""
import json
from pathlib import Path

import numpy as np

import pytest

import exp5_write_program as wp
import p3e14_analysis as an
import p3e14_write as w
from kimodo_vla.agent.commander import load_config

HERE = Path(__file__).resolve().parent
BASE = ('Intro\n\nTHE ROBOT\n- About 1.3 m tall. Standing, its pelvis is about 0.78 m above the floor; the shoulders are '
        'about 0.3 m above the pelvis and 0.2 m to either side of its centre line.\n- Each arm reaches about 0.55 m from '
        'its shoulder. The hands can only open or close.\n\nSAMPLE OBSERVATIONS\n{"a": 1}\n')


def test_appended_prompt_is_the_base_plus_header_and_text(tmp_path):
    (tmp_path/'layer2_text.txt').write_text('1. First note.\n2. Second note.\n\n')
    prompt = w.prompt_for('l2', BASE, tmp_path)
    assert prompt == BASE+'\n'+w.NOTES_HEADER+'1. First note.\n2. Second note.\n'
    assert prompt.startswith(BASE) and w.prompt_for('l2r', BASE, tmp_path) == prompt
    (tmp_path/'capability_table.txt').write_text('reach 0.4 m: x')
    probe = w.prompt_for('probe', BASE, tmp_path)
    assert probe == BASE+'\n'+w.CAPABILITY_HEADER+'reach 0.4 m: x\n'
    assert w.describe('probe', BASE, probe)['starts_with_base']


def test_replaced_prompt_changes_only_the_listed_sentences(tmp_path):
    reps = [{'old': 'Each arm reaches about 0.55 m from its shoulder.', 'new': 'Each wrist reaches about 0.38 m from its shoulder.'},
            {'old': '0.2 m to either side of its centre line', 'new': '0.10 m to either side of its centre line'}]
    (tmp_path/'dim_replacements.json').write_text(json.dumps({'replacements': reps}))
    prompt = w.prompt_for('dim', BASE, tmp_path)
    assert [n for n, _, _ in w.changed_lines(BASE, prompt)] == [4, 5]
    assert '0.38 m' in prompt and '0.55' not in prompt and prompt.count('\n') == BASE.count('\n')
    assert prompt.replace(reps[0]['new'], reps[0]['old']).replace(reps[1]['new'], reps[1]['old']) == BASE
    (tmp_path/'dim_replacements.json').write_text(json.dumps({'replacements': [{'old': 'not in the prompt', 'new': 'x'}]}))
    with pytest.raises(SystemExit):
        w.prompt_for('dim', BASE, tmp_path)
    (tmp_path/'dim_replacements.json').write_text(json.dumps({'replacements': [{'old': 'about', 'new': 'x'}]}))
    with pytest.raises(SystemExit):        # occurs more than once
        w.prompt_for('dim', BASE, tmp_path)


def test_base_prompt_must_be_cell_bs(tmp_path, monkeypatch):
    (tmp_path/'p.txt').write_text(BASE)
    with pytest.raises(SystemExit):
        w.base_prompt(tmp_path/'p.txt')
    monkeypatch.setattr(w, 'B_SHA256', w.sha(BASE)[:16])
    assert w.base_prompt(tmp_path/'p.txt') == BASE


def test_selfcheck_text_and_headers_are_the_written_ones():
    source = (Path(wp.__file__)).read_text()
    assert "'Your program was loaded and called on the sample observations given above (nothing was simulated). '" in source
    assert "'```python code block.'" in source
    assert w.SELFCHECK_FIX.format(errors='E') == ('Your program was loaded and called on the sample observations given above '
                                                  '(nothing was simulated). It failed:\n\nE\n\nFix it and reply with the whole '
                                                  'program in one ```python code block.')
    readme = (HERE/'README.md').read_text()
    for header in (w.NOTES_HEADER, w.CAPABILITY_HEADER):
        for line in header.strip().split('\n'):
            assert line in readme


def test_entries_are_program_b_with_another_folder():
    config = load_config(HERE/'p3e14_harness.json')
    b = config['commanders']['program_b']
    for cell in list(w.CELLS)+['dv8', 'dno1', 'dno2', 'dno3', 'blind', 'blind2']:
        e = config['commanders'][f'program_{cell}']
        assert e['cell'] == cell
        for key in ('kind', 'arm', 'tool', 'limits_from', 'planner'):
            assert e[key] == b[key]
        for key in ('file', 'thresholds'):
            assert (Path(e['_dir'])/e[key]).resolve() == (Path(b['_dir'])/b[key]).resolve()
        assert set(e)-{'_about', '_dir'} == set(b)-{'_about', '_dir'}


def test_layer2_text_has_no_code_and_maps_to_entries():
    text = (HERE/'layer2_text.txt').read_text()
    lines = [x for x in text.split('\n') if x.strip()]
    assert len(lines) == 15 and all(x.split('.')[0] == str(i+1) for i, x in enumerate(lines))
    for banned in ('def ', 'import ', '==', '`', '_', 'shelf', 'table', 'board', 'box'):
        assert banned not in text


def test_bands():
    assert an.band(8, 0, 8, 0, 30) == '有用'
    assert an.band(7, 0, 7, 0, 30) == '说明不了'
    assert an.band(4, 0, 4, 0, 30) == '说明不了'
    assert an.band(3, 0, 3, 0, 30) == '≤ 3 个'
    assert an.band(0, 0, 0, 0, 30) == '≤ 3 个'


def test_blind_first_prompt_and_instruction(tmp_path):
    reps = [{'old': '0.2 m to either side of its centre line', 'new': '0.1 m to either side of its centre line'}]
    (tmp_path/'dim_replacements.json').write_text(json.dumps({'replacements': reps}))
    prompt = w.blind_first_prompt(BASE, 'def act(observation, error):\n    return None\n\n', tmp_path)
    corrected = BASE.replace(reps[0]['old'], reps[0]['new'])
    assert prompt == (corrected+'\n'+w.CURRENT_HEADER+'```python\ndef act(observation, error):\n    return None\n```\n\n'
                      + w.REVISE.format(n=1)+'\n')
    assert wp.extract_program(prompt) == 'def act(observation, error):\n    return None\n'
    readme = (HERE/'README.md').read_text()
    assert w.REVISE in readme
    for line in w.CURRENT_HEADER.strip().split('\n'):
        assert line in readme
    for word in ('success', 'failed', 'lifted', 'summary', 'SUMMARY'):
        assert word not in w.REVISE


def test_blind_rounds_continue_one_session(tmp_path, monkeypatch):
    base, draft = BASE, 'def act(observation, error):\n    return None\n'
    (tmp_path/'b.txt').write_text(base)
    (tmp_path/'v0.py').write_text(draft)
    monkeypatch.setattr(w, 'B_SHA256', w.sha(base)[:16])
    monkeypatch.setattr(w, 'D_V0_SHA256', w.sha(draft)[:16])
    for k, v in (('KVLA_P3E14_B_PROMPT', tmp_path/'b.txt'), ('KVLA_P3E14_D_PROMPT', tmp_path/'b.txt'),
                 ('KVLA_P3E14_D_V0', tmp_path/'v0.py'), ('KVLA_EXP5_PROGRAMS', tmp_path/'programs')):
        monkeypatch.setenv(k, str(v))
    calls = []

    def fake(folder, k, prompt, session=None, timeout_s=1800):
        calls.append((k, prompt, session))
        return f'ok\n```python\n# round {k}\ndef act(observation, error):\n    return None\n```', 'thread-1', [], None
    monkeypatch.setattr(wp, 'run_codex', fake)
    w.blind('blind')
    assert [c[0] for c in calls] == list(range(1, 9))
    assert calls[0][2] is None and all(c[2] == 'thread-1' for c in calls[1:])
    assert calls[0][1].endswith(w.REVISE.format(n=1)+'\n') and draft.strip() in calls[0][1]
    assert [c[1] for c in calls[1:]] == [w.REVISE.format(n=n)+'\n' for n in range(2, 9)]
    folder = tmp_path/'programs'/'blind'
    assert (folder/'versions'/'v0.py').read_text() == draft
    assert (folder/'program.py').read_text().startswith('# round 8')
    session = json.loads((folder/'session.json').read_text())
    assert session['rounds'] == 8 and session['turns'] == 9 and len(session['chars']) == 8
    w.blind('blind')                      # nothing left to do
    assert len(calls) == 8


def test_undo_and_blind_verdict_lines():
    import p3e14_analysis as an
    # supports: at least 25 points down with p < 0.01 and lower than both other variants
    assert an.undo_verdict(27, {1: (25, .5), 2: (10, 1e-4), 3: (26, 1.)}, 30) == '支持'
    assert an.undo_verdict(27, {1: (9, 1e-4), 2: (10, 1e-4), 3: (26, 1.)}, 30) == '说明不了'      # not the largest drop
    assert an.undo_verdict(27, {1: (10, 1e-4), 2: (10, 1e-4), 3: (26, 1.)}, 30) == '说明不了'     # a tie is not 'more'
    assert an.undo_verdict(27, {1: (25, .5), 2: (24, .25), 3: (26, 1.)}, 30) == '不成立'          # at most 3 fewer
    assert an.undo_verdict(27, {1: (25, .5), 2: (20, .02), 3: (26, 1.)}, 30) == '说明不了'
    assert an.undo_verdict(27, {1: (25, .5), 2: (19, .02), 3: (26, 1.)}, 30) == '说明不了'        # 26.7 points, p not < 0.01
    assert an.undo_verdict(27, {1: None, 2: (10, 1e-4), 3: (26, 1.)}, 30).startswith('支持（')
    assert an.undo_verdict(27, {1: (25, .5), 2: None, 3: (26, 1.)}, 30).startswith('说明不了（')
    assert an.blind_verdict(11).startswith('不成立') and an.blind_verdict(3).startswith('支持')
    assert an.blind_verdict(4) == an.blind_verdict(10) == '说明不了'


def test_stage_readouts():
    import p3e14_analysis as an
    layer = {'name': 'shelf_target_layer', 'min': [1, -.3, .9], 'max': [1.4, .3, 1.0]}
    scene = {'objects': [{'name': 'box', 'position': [0, 0, .8]}, layer]}

    def step(t, z, closed, x=0.):
        return {'time': t, 'hands_closed': [closed, closed], 'objects': [{'name': 'box', 'position': [x, 0, z]}]}
    cmd = lambda t, kind: {'time': t, 'type': kind}
    # lifted at t=2, the first walk after it starts at t=3 with the box still held; ends on the board, hands open
    steps = [step(0, .8, False), step(1, .8, True), step(2, .9, True), step(3, .9, True), step(4, 1.1, True, 1.2),
             step(5, 1.1, False, 1.2)]
    e = {'scene': scene, 'steps': steps, 'commands': [cmd(.5, 'walk'), cmd(1.5, 'hand_pose'), cmd(3, 'walk')], 'episode': None}
    assert an.stage_readouts(e, None, .05) == {'lifted': True, 'held_at_carry_start': True, 'on_board': True}
    # cut at t=4: still in the hands over the board -> not put down
    assert an.stage_readouts(e, 4, .05) == {'lifted': True, 'held_at_carry_start': True, 'on_board': False}
    # dropped before the first walk after the lift
    steps2 = [step(0, .8, False), step(1, .9, True), step(2, .8, True), step(3, .8, True)]
    e2 = {'scene': scene, 'steps': steps2, 'commands': [cmd(2, 'turn')], 'episode': None}
    assert an.stage_readouts(e2, None, .05) == {'lifted': True, 'held_at_carry_start': False, 'on_board': False}
    # never lifted; no walk after a lift
    e3 = {'scene': scene, 'steps': steps2[:1], 'commands': [], 'episode': None}
    assert an.stage_readouts(e3, None, .05) == {'lifted': False, 'held_at_carry_start': False, 'on_board': False}


class FakeScript:
    task, stop_after, hold_extra_m = 'pp_box', None, .01
    grasp = {'box_half_m': .105, 'fist_offset_m': .05, 'squeeze_m': .025}

    def plan_box(self, observation):
        pass

    def held_move(self, observation, dz, duration_s=None):
        w = observation['robot']['wrists']
        return {'type': 'hand_pose', 'duration_s': float(duration_s or 1.),
                'hands': {s: {'position': (np.asarray(w[s]['position'])+[0, 0, dz]).tolist()} for s in ('left', 'right')}}


class FakeReference:
    limits = None

    def __init__(self, n):
        self.script, self.n = FakeScript(), n

    def next(self, observation, image=None, error=None):
        self.n -= 1
        return {'source': 'scripted', 'raw': None, 'error': None,
                'command': {'type': 'hand', 'left': 'close', 'right': 'close'} if self.n >= 0 else {'type': 'done'}}


def probe_observation(box_z, hands='close', forward=.3, above=.2, status='completed'):
    wrist = lambda y: {'position': [forward, y, .78+above]}
    return {'robot': {'pelvis': [0., 0., .78], 'heading_deg': 0., 'hands': {'left': hands, 'right': hands},
                      'wrists': {'left': wrist(.13), 'right': wrist(-.13)}},
            'objects': [{'name': 'box', 'position': [forward, 0., box_z]}], 'last_command': {'status': status}}


def test_probe_press_sequence():
    import p3e14_probe as pr
    globals()['waypoints'] = lambda *a: {}                  # the module global the probe replaces (plan_box's globals)
    probe = pr.Probe(FakeReference(2), {'mode': 'press', 'half_width_m': .12, 'out_steps': 3})
    assert probe.script.stop_after == 'hold'
    table = probe_observation(.80, 'open')
    assert probe.next(table)['probe'] == {'stage': 'reference'} and probe.rest_z == .80
    assert probe.next(table)['probe'] == {'stage': 'reference'}
    held = probe_observation(.98)
    labels, record = [], probe.next(held)                   # the reference says done: the probe's first command
    while record['command']['type'] != 'done':
        assert record['budget_exempt'] and record['error'] is None
        labels.append(record['probe']['label'])
        if labels[-1] == 'lower':
            assert abs(record['raw']['hands']['left']['position'][2]-(.98-.18)) < 1e-9
        record = probe.next(probe_observation(.80, 'open' if 'open' in labels else 'close'))
    assert labels == ['lower', 'rest', 'open', 'out', 'out', 'out']
    out = probe.outward(held)['hands']
    assert abs(out['left']['position'][1]-.14) < 1e-9 and abs(out['right']['position'][1]+.14) < 1e-9
    # the reference ended without the box in the hands: nothing is probed
    probe = pr.Probe(FakeReference(0), {'mode': 'press'})
    assert probe.next(table)['probe']['stage'] == 'end'


def test_probe_carry_sequence_and_widths():
    import p3e14_probe as pr
    globals()['waypoints'] = lambda *a: {}
    probe = pr.Probe(FakeReference(0), {'mode': 'carry', 'cells': [[.30, .20], [.20, .20]]})
    probe.rest_z = .80
    held = probe_observation(.98)
    labels = []
    record = probe.next(held)
    while record['command']['type'] != 'done' and len(labels) < 40:
        labels.append(record['probe']['label'])
        if labels[-1] == 'move':                            # one step of at most 12 cm toward the cell, back here
            assert record['probe']['cell'] == (.20, .20)
            assert abs(record['raw']['hands']['left']['position'][0]-.20) < 1e-9
            held = probe_observation(.98, forward=.20)
        record = probe.next(held)
    tries = ['walk_back', 'walk_forward', 'turn_left', 'turn_right']
    assert labels == ['step_back']+tries+['move']+tries
    # dropped: the episode ends
    probe = pr.Probe(FakeReference(0), {'mode': 'carry', 'cells': [[.30, .20]]})
    probe.rest_z = .80
    assert probe.next(probe_observation(.98))['probe']['label'] == 'step_back'
    assert probe.next(probe_observation(.80))['command']['type'] == 'done'
    # the width replacement: the reference's own width leaves the targets alone, another one moves both wrists
    base = lambda *a: {'squeeze': np.array([[0, .13, 1.], [0, -.13, 1.]]), 'lift': np.array([[0, .13, 1.2], [0, -.13, 1.2]])}
    cfg = {'box_half_m': .105, 'fist_offset_m': .05, 'squeeze_m': .025}
    same = pr.pressed(base, lambda: (.130, .130))(None, None, None, cfg)
    assert same['squeeze'][0, 1] == .13
    moved = pr.pressed(base, lambda: (.12, .12))(None, None, None, cfg)
    assert abs(moved['squeeze'][0, 1]-.12) < 1e-12 and abs(moved['lift'][1, 1]+.12) < 1e-12
    config = json.loads((HERE/'p3e14_probe_harness.json').read_text())
    assert all(c['reference'] == 'scripted_hitch_main2' and c['file'] == 'p3e14_probe.py' for c in config['commanders'].values())
    assert sorted(map(tuple, config['commanders']['probe_carry_a']['cells'])) == sorted(map(tuple, config['commanders']['probe_carry_c']['cells']))
