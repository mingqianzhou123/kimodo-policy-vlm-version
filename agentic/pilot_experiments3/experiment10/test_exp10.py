"""Offline checks of experiment 3-10's model cell (no simulator, no model)."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE.parents[1]/'pilot_experiments2'/'experiment5'))


def test_prompt_file_matches_the_template():
    from exp5_vision import vision_template
    from kimodo_vla.agent.commander import load_prompt
    sys.path.insert(0, str(HERE))
    from exp10_codex import FACTS, NEUTRAL, TWO_HANDS, neutral, simple_facts
    text = (HERE/'codex-prompt.txt').read_text()
    body = text[text.index('\n\n')+2:]
    frozen = load_prompt(HERE.parents[1]/'pilot_experiments2'/'experiment3'/'vlm-config.md')
    assert body == vision_template(simple_facts(neutral(frozen)))
    # = experiment 5's vision template with only the grip sentence and the SIMPLE fact sentences replaced
    e5 = (HERE.parents[1]/'pilot_experiments2'/'experiment5'/'vision-prompt.txt').read_text()
    e5 = e5[e5.index('\n\n')+2:]
    expected = e5.strip().replace(TWO_HANDS, NEUTRAL)
    for old, new in FACTS:
        expected = expected.replace(old, new)
    assert e5.strip() == vision_template(frozen).strip() and body.strip() == expected


def test_task_line_is_simple_verbatim():
    task = json.loads((HERE/'exp10_harness.json').read_text())['tasks']['simple_carry']['task_text']
    assert task == 'pick up the cracker box from table1,locomotion to table2,and place  on table2.'
    assert 'basket' not in task and 'left' not in task


def test_shown_observation_has_no_objects_and_no_extra_sentence():
    from exp5_vision import VisionCommander
    from kimodo_vla.agent.commander import load_prompt
    frozen = load_prompt(HERE.parents[1]/'pilot_experiments2'/'experiment3'/'vlm-config.md')
    c = VisionCommander(None, {}, frozen, '')
    obs = {'task': 'pick up the cracker box from table1,locomotion to table2,and place  on table2.', 'time_s': 0.,
           'budget': {}, 'robot': {}, 'objects': [{'name': 'cracker_box', 'position': [-0.31, -0.02, 0.76]}]}
    shown = c.shown(obs, {'position': [0, 0, 1]})
    assert 'objects' not in shown and shown['task'] == obs['task']


def test_measure_inverts_project():
    from exp5_vision import measure, project
    K = np.array([[300., 0, 320], [0, 300., 240], [0, 0, 1]])
    R = np.array([[0, 0, 1.], [-1, 0, 0], [0, -1, 0]])     # camera looking along world +x (right = -y, down = -z)
    t = np.array([0., 0., 1.2])
    point = np.array([1.5, 0.2, 0.8])
    u, v, z = project(point, K, R, t)
    depth = np.full((480, 640), z)
    p, d = measure(depth, K, R, t, u, v)
    assert np.allclose(p, point, atol=1e-6) and abs(d-z) < 1e-9
