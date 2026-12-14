"""Pilot batch 3, experiment 12: the contact-force switch (no simulator, no model)."""
import hashlib
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from kimodo_vla.agent.commander import fill, load_config, load_prompt

HERE = Path(__file__).resolve().parent
EXP5 = HERE.parent.parent/'pilot_experiments2'/'experiment5'
for p in (HERE, EXP5):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import exp12_force as f  # noqa: E402
import exp5_vision as v  # noqa: E402

CONFIG = HERE/'p3e12_harness.json'


def frozen():
    return load_prompt(EXP5.parent/'experiment3'/'vlm-config.md')


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


class FakeBackend:
    name = 'codex'

    def __init__(self, replies):
        self.replies, self.prompts = list(replies), []

    def generate(self, image, prompt, max_tokens):
        self.prompts.append(prompt)
        return {'text': self.replies.pop(0), 'latency_s': .1, 'input_tokens': 10, 'output_tokens': 2}


def camera_pose():
    K = np.array([[600., 0, 320], [0, 600, 240], [0, 0, 1]])
    R = np.array([[0., 0, 1], [-1, 0, 0], [0, -1, 0]]).T
    return K, R, np.array([-1.5, -5., 1.6])


def loop(tmp_path, force=None, time_s=3.):
    K, R, t = camera_pose()
    (tmp_path/'loop').mkdir(parents=True, exist_ok=True)
    np.savez_compressed(tmp_path/'loop'/'capture-000.npz', rgb=np.zeros((480, 640, 3), np.uint8), K=K,
                        camera_position=np.zeros(3), camera_rotation=np.eye(3), time=10.+time_s,
                        camera_position_live=t, camera_rotation_live=R, depth=np.full((480, 640), 1.5, np.float32))
    return types.SimpleNamespace(run=tmp_path, start_time=10., hand_force=force)


def observation(time_s=3.):
    return {'task': 'Pick up the box from the table and put it on the shelf.', 'time_s': time_s,
            'budget': {'commands_left': 40, 'time_left_s': None},
            'robot': {'pelvis': [-1.5, -5., .78], 'heading_deg': 0., 'hands': {'left': 'open', 'right': 'open'}},
            'objects': [{'name': 'box', 'position': [-0.41559, -5.6065, 0.8496]}], 'last_command': None,
            'recent_commands': []}


def test_template_adds_only_the_sentence_under_the_observation_heading():
    control = v.vision_template(frozen())
    with_force = f.force_template(control)
    assert with_force.replace(f.FORCE_SENTENCE+'\n', '', 1) == control
    assert with_force.count(f.FORCE_SENTENCE) == 1
    assert v.OBSERVATION_NEW+'\n'+f.FORCE_SENTENCE+'\n{observation}' in with_force
    # nothing about how hard to grip, how deep to press, when to stop, or which object is touched
    for word in ('grip', 'squeeze', 'press', 'stop', 'box', 'object'):
        assert word not in f.FORCE_SENTENCE.lower()


def test_prompt_file_matches_the_code():
    text = (HERE/'force-prompt.txt').read_text()
    assert text.split('\n\n', 1)[1] == f.force_template(v.vision_template(frozen()))


def test_switch_off_is_the_control_byte_for_byte(tmp_path):
    """contact_force off: make_commander gives experiment 5's VisionCommander; prompt and observation (sha256) are the
    control cell's, also when the simulator sends a force."""
    config = load_config(CONFIG)
    spec = dict(config['commanders']['vision_force_codex'], contact_force=False)
    make = lambda s: types.SimpleNamespace(backend=FakeBackend(['{"type": "done"}']), limits=None, max_tokens=256)
    off = f.make_commander(spec, config, make, 'pp_box')
    control = v.make_vision_commander(config['commanders']['vision_codex'], config, make)
    assert type(off) is v.VisionCommander and off.template == control.template
    for c in (off, control):
        c.bind(loop(tmp_path, force=[12.3, 0.]))
        c.next(observation(), None, None)
    assert sha(off.backend.prompts[0]) == sha(control.backend.prompts[0])
    camera = v.camera_block(*camera_pose())
    assert sha(fill(off.template, off.shown(observation(), camera))) == sha(fill(control.template, control.shown(observation(), camera)))


def test_switch_on_shows_the_force_and_nothing_else(tmp_path):
    config = load_config(CONFIG)
    make = lambda s: types.SimpleNamespace(backend=FakeBackend(['{"type": "hand", "left": "close", "right": "close"}']),
                                           limits=None, max_tokens=256)
    on = f.make_commander(config['commanders']['vision_force_codex'], config, make, 'pp_box')
    control = v.make_vision_commander(config['commanders']['vision_codex'], config, make)
    assert isinstance(on, f.ForceVisionCommander)
    on.bind(loop(tmp_path, force=[12.345, 0.04]))
    o = observation()
    record = on.next(o, None, None)
    assert record['hand_force_shown'] == {'left': 12.3, 'right': 0.0}
    assert 'hand_force_n' not in o['robot']                     # the logged observation is not changed
    prompt = on.backend.prompts[0]
    assert '"hand_force_n": {"left": 12.3, "right": 0.0}' in prompt
    camera = v.camera_block(*camera_pose())
    control.bind(loop(tmp_path, force=[12.345, 0.04]))
    plain = fill(control.template, control.shown(o, camera))
    shown = on.shown(o, camera)
    assert {k: x for k, x in shown['robot'].items() if k != 'hand_force_n'} == control.shown(o, camera)['robot']
    assert {k: x for k, x in shown.items() if k != 'robot'} == {k: x for k, x in control.shown(o, camera).items() if k != 'robot'}
    assert '-0.416' not in prompt and '0.8496' not in prompt   # still no object truth
    assert plain != prompt


def test_switch_on_without_a_force_from_the_simulator_raises(tmp_path):
    config = load_config(CONFIG)
    make = lambda s: types.SimpleNamespace(backend=FakeBackend(['{"type": "done"}']), limits=None, max_tokens=256)
    on = f.make_commander(config['commanders']['vision_force_codex'], config, make, 'pp_box')
    on.bind(loop(tmp_path, force=None))
    with pytest.raises(RuntimeError, match='KVLA_HAND_FORCE_OBS'):
        on.next(observation(), None, None)


def test_shown_forces_rounds_and_accepts_both_shapes():
    assert f.shown_forces([0., 17.96]) == {'left': 0.0, 'right': 18.0}
    assert f.shown_forces({'left': 2.449, 'right': 2.45}) == {'left': 2.4, 'right': 2.5}
    with pytest.raises(ValueError):
        f.shown_forces([1.])


def test_config_entry_is_the_control_plus_the_switch():
    config = load_config(CONFIG)
    mine, control = config['commanders']['vision_force_codex'], config['commanders']['vision_codex']
    differ = {k for k in set(mine) | set(control) if k not in ('_about', '_dir') and mine.get(k) != control.get(k)}
    assert differ == {'file', 'contact_force'}
    assert mine['file'] == 'exp12_force.py' and mine['contact_force'] is True


def test_loop_keeps_the_simulators_force():
    """kimodo_vla/agent/loop.py keeps observation.hand_force_n as hand_force (read from the source: building the loop
    needs a planner)."""
    src = (HERE.parent.parent.parent/'kimodo_vla'/'agent'/'loop.py').read_text()
    assert "self.hand_force = request['observation'].get('hand_force_n')" in src
    assert 'self.hand_force = None' in src
    sim = (HERE.parent.parent/'arena'/'command_loop.py').read_text()
    assert "os.environ.get('KVLA_HAND_FORCE_OBS') == '1'" in sim
    assert "payload['observation']['hand_force_n'] = hooks.hand_forces()" in sim


# ---- second cell: handling principles only (coordinator 12-13 22:0x) ---------------------------------------------
import re  # noqa: E402

import exp12_principles as pr  # noqa: E402


def test_principles_add_only_their_section_before_frames_and_units():
    control = v.vision_template(frozen())
    with_p = pr.principles_template(control)
    assert with_p.replace(pr.PRINCIPLES+'\n\n', '', 1) == control
    assert '\n\n'+pr.PRINCIPLES+'\n\nFRAMES AND UNITS\n' in with_p
    assert pr.PRINCIPLES.count('\n- ') == 4
    assert not re.search(r'\d', pr.PRINCIPLES)                 # no numbers: no widths, depths, coordinates
    assert 'box' not in pr.PRINCIPLES.lower() and 'shelf' not in pr.PRINCIPLES.lower()


def test_principles_prompt_file_matches_the_code():
    text = (HERE/'principles-prompt.txt').read_text()
    assert text.split('\n\n', 1)[1] == pr.principles_template(v.vision_template(frozen()))


def test_principles_cell_is_the_control_commander_with_only_the_template_changed(tmp_path):
    config = load_config(CONFIG)
    make = lambda s: types.SimpleNamespace(backend=FakeBackend(['{"type": "done"}']), limits=None, max_tokens=256)
    on = pr.make_commander(config['commanders']['vision_principles_codex'], config, make, 'pp_box')
    off = pr.make_commander(dict(config['commanders']['vision_principles_codex'], principles=False), config, make, 'pp_box')
    control = v.make_vision_commander(config['commanders']['vision_codex'], config, make)
    assert type(on) is v.VisionCommander and type(off) is v.VisionCommander
    assert off.template == control.template and on.template == pr.principles_template(control.template)
    assert {k: x for k, x in vars(on).items() if k not in ('template', 'backend')} == \
        {k: x for k, x in vars(control).items() if k not in ('template', 'backend')}
    for c in (on, off, control):
        c.bind(loop(tmp_path, force=[12.3, 0.]))
        c.next(observation(), None, None)
    assert sha(off.backend.prompts[0]) == sha(control.backend.prompts[0])
    assert on.backend.prompts[0].replace(pr.PRINCIPLES+'\n\n', '', 1) == control.backend.prompts[0]
    assert 'hand_force_n' not in on.backend.prompts[0]
    with pytest.raises(ValueError):
        pr.make_commander(dict(config['commanders']['vision_principles_codex'], contact_force=True), config, make, 'pp_box')


def test_principles_config_entry_is_the_control_plus_the_switch():
    config = load_config(CONFIG)
    mine, control = config['commanders']['vision_principles_codex'], config['commanders']['vision_codex']
    differ = {k for k in set(mine) | set(control) if k not in ('_about', '_dir') and mine.get(k) != control.get(k)}
    assert differ == {'file', 'principles'}
    assert mine['file'] == 'exp12_principles.py' and mine['principles'] is True
