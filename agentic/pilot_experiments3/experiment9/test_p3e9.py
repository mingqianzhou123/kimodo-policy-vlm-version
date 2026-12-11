"""Third pilot batch, experiment 9, offline: the press-depth wrapper around the scripted reference, in experiment 4's
toy world (no simulator, no model), and the record-only per-body contact log."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
PILOTS2 = HERE.parents[1]/'pilot_experiments2'
for _p in (PILOTS2/'experiment3', PILOTS2/'experiment4', HERE.parents[1]/'scripts', HERE.parents[1], HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from kimodo_vla.agent.commander import ScriptedCommander, load_config  # noqa: E402
import p3e9_press as press  # noqa: E402

CONFIG = HERE/'p3e9_harness.json'
NAMES = ('p3e9_orig', 'p3e9_surf', 'p3e9_half', 'p3e9_liftsurf', 'p3e9_deep')


def t4():
    import test_exp4_ladder
    return test_exp4_ladder


def make_like_serve_oracle(config):
    """serve_oracle.py's make_commander for the scripted kind (same file, options and limits)."""
    def make(spec):
        limits = {**config.get('limits', {}), **spec.get('limits', {})}
        return ScriptedCommander.from_file(Path(spec['_dir'])/spec['file'], spec['name'],
                                           {**spec.get('options', {}), 'task': 'pp_box'}, limits)
    return make


def build(name):
    config = load_config(CONFIG)
    return press.make_commander(config['commanders'][name], config, make_like_serve_oracle(config), 'pp_box')


def commands(records):
    return [r['command'] for r in records]


def grasp_poses(records):
    """The reference's squeeze, lift and tuck commands: the three hand_pose commands right after the first close."""
    cmds = commands(records)
    i = next(i for i, c in enumerate(cmds) if c['type'] == 'hand' and c.get('left') == 'close' and c.get('right') == 'close'
             and any(d['type'] == 'hand_pose' and 'palm' in d['hands']['left'] for d in cmds[:i]))
    poses = [c for c in cmds[i+1:i+4]]
    assert [c['type'] for c in poses] == ['hand_pose']*3
    return poses


def half_width(command):
    return (command['hands']['left']['position'][1]-command['hands']['right']['position'][1])/2


def test_harness_reference_is_experiment3s_unchanged():
    config = load_config(CONFIG)
    base = json.loads((PILOTS2/'experiment3'/'exp3_harness.json').read_text())
    assert config['commanders']['scripted_hitch_main2']['options'] == base['commanders']['scripted_hitch_main2']['options']
    for name in NAMES:
        spec = config['commanders'][name]
        assert spec['kind'] == 'ladder' and spec['reference'] == 'scripted_hitch_main2'
        assert spec['planner'] == base['commanders']['scripted_hitch_main2']['planner']
    assert config['planner'] == base['planner'] and config['limits'] == base['limits'] and config['budgets'] == base['budgets']
    presses = {n: (config['commanders'][n]['press_m'], config['commanders'][n]['lift_press_m']) for n in NAMES}
    assert presses == {'p3e9_orig': (.025, .025), 'p3e9_surf': (0., 0.), 'p3e9_half': (.0125, .0125),
                       'p3e9_liftsurf': (.025, 0.), 'p3e9_deep': (.05, .05)}


def test_original_press_is_the_reference_command_for_command():
    """p3e9_orig gives the reference's commands exactly, through a whole episode."""
    T = t4()
    bare = T.run(T.reference(), T.World())
    wrapped = T.run(build('p3e9_orig'), T.World())
    assert commands(wrapped) == commands(bare)
    assert len(bare) > 15 and bare[-1]['command']['type'] == 'done'
    assert all(r['p3e9'] == {'press_m': .025, 'lift_press_m': .025} for r in wrapped)


def test_press_moves_only_squeeze_lift_and_tuck_sideways():
    T = t4()
    bare = commands(T.run(T.reference(), T.World()))
    squeeze0, lift0, tuck0 = grasp_poses([{'command': c} for c in bare])
    assert half_width(squeeze0) == pytest.approx(.130, abs=1e-9)     # 0.105 + 0.05 - 0.025
    assert half_width(lift0) == pytest.approx(.130, abs=1e-9)
    expect = {'p3e9_surf': (.155, .155), 'p3e9_half': (.1425, .1425), 'p3e9_liftsurf': (.130, .155), 'p3e9_deep': (.105, .105)}
    for name, (squeeze_hw, lift_hw) in expect.items():
        records = T.run(build(name), T.World())
        cmds = commands(records)
        squeeze, lift, tuck = grasp_poses(records)
        assert half_width(squeeze) == pytest.approx(squeeze_hw, abs=1e-9), name
        assert half_width(lift) == pytest.approx(lift_hw, abs=1e-9), name
        assert half_width(tuck) == pytest.approx(lift_hw, abs=1e-9), name
        for a, b, hw in ((squeeze, squeeze0, squeeze_hw), (lift, lift0, lift_hw), (tuck, tuck0, lift_hw)):
            for side, sign in (('left', 1.), ('right', -1.)):
                d = np.subtract(a['hands'][side]['position'], b['hands'][side]['position'])
                assert d[0] == pytest.approx(0., abs=1e-12) and d[2] == pytest.approx(0., abs=1e-12)
                assert sign*d[1] == pytest.approx(hw-.130, abs=1e-9)   # only along y, out (in for deep) by the change
            assert a['hands']['left'].get('palm') == b['hands']['left'].get('palm')
        # everything before the squeeze is the reference's own
        k = bare.index(squeeze0)
        assert cmds[:k] == bare[:k], name
        assert len(cmds) > k+4


def test_install_twice_does_not_stack():
    c = build('p3e9_surf')
    module = c.script.plan_box.__func__.__globals__
    first = module['waypoints']
    press.install(c.script, .0, .0)
    assert module['waypoints'].p3e9_original is first.p3e9_original


def test_each_commander_has_its_own_module():
    """Two commanders in one process (tests) do not share the replaced function."""
    a, b = build('p3e9_surf'), build('p3e9_orig')
    ga, gb = (x.script.plan_box.__func__.__globals__ for x in (a, b))
    assert ga is not gb


def test_bind_records_the_press(tmp_path):
    c = build('p3e9_liftsurf')
    c.bind(type('Loop', (), {'run': tmp_path})())
    record = json.loads((tmp_path/'loop'/'p3e9_press.json').read_text())
    assert record['press_m'] == .025 and record['lift_press_m'] == 0.
    assert record['squeeze_half_width_m'] == pytest.approx(.130) and record['lift_half_width_m'] == pytest.approx(.155)
    assert record['held_move_inward_m'] == pytest.approx(.035)


def test_out_of_range_refused():
    with pytest.raises(ValueError):
        press.PressReference(t4().reference(), .2, .0)


def test_contact_bodies_record_is_per_body_and_not_summed():
    """read_contact_bodies keeps each body's force; read_contact's per-hand sum cancels opposite fingers."""
    import torch
    sys.path.insert(0, str(HERE.parents[1]))
    from arena import grasp_scene
    names = ['left_hand_index_0_link', 'left_hand_thumb_1_link', 'left_hand_palm_link', 'torso_link']
    forces = torch.tensor([[[[0., 3., 0.], [0., -3., 0.], [0., .004, 0.], [0., 0., 0.]]]])
    data = type('D', (), {'force_matrix_w': forces, 'net_forces_w': torch.zeros(1, 1, 3)})()
    sensor = type('S', (), {'data': data})()
    scene = type('Sc', (), {'sensors': {grasp_scene.SENSOR: sensor}, 'grasp_filter_bodies': names})()
    env = type('E', (), {'scene': scene})()
    bodies = grasp_scene.read_contact_bodies(env)
    assert bodies == {'left_hand_index_0_link': [0., 3., 0.], 'left_hand_thumb_1_link': [0., -3., 0.]}
    assert grasp_scene.read_contact(env)['left_n'] == pytest.approx(.004, abs=1e-6)
