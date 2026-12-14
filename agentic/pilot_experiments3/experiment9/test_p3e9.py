"""Third pilot batch, experiment 9, offline: the squeeze / lift width wrapper around the scripted reference, in
experiment 4's toy world (no simulator, no model), and the record-only per-body contact log."""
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
NAMES = ('p3e9_orig', 'p3e9_touch', 'p3e9_mid', 'p3e9_liftouch', 'p3e9_deep')
SEED = 575085118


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


def build(name, table=None, runs=None, monkeypatch=None):
    config = load_config(CONFIG)
    if runs is not None:
        monkeypatch.setenv('KVLA_AGENTIC_RUNS', str(runs))
        (runs/'p3e9-touch-o1.json').write_text(json.dumps(table or {str(SEED): .17, '_about': 'test'}))
    c = press.make_commander(config['commanders'][name], config, make_like_serve_oracle(config), 'pp_box')
    c.set_episode(SEED)
    return c


def commands(records):
    return [r['command'] for r in records]


def grasp_poses(cmds):
    """The reference's squeeze, lift and tuck: the three hand_pose commands right after the first close."""
    i = next(i for i, c in enumerate(cmds) if c['type'] == 'hand' and c.get('left') == 'close' and c.get('right') == 'close'
             and any(d['type'] == 'hand_pose' and 'palm' in d['hands']['left'] for d in cmds[:i]))
    poses = cmds[i+1:i+4]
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
    widths = {n: (config['commanders'][n]['squeeze_hw'], config['commanders'][n]['lift_hw']) for n in NAMES}
    assert widths == {'p3e9_orig': (.130, .130), 'p3e9_touch': ('touch', 'touch'), 'p3e9_mid': ('mid', 'mid'),
                      'p3e9_liftouch': (.130, 'touch'), 'p3e9_deep': (.105, .105)}


def test_original_width_is_the_reference_command_for_command():
    T = t4()
    bare = T.run(T.reference(), T.World())
    wrapped = T.run(build('p3e9_orig'), T.World())
    assert commands(wrapped) == commands(bare)
    assert len(bare) > 15 and bare[-1]['command']['type'] == 'done'
    assert all(r['p3e9'] == {'squeeze_hw_m': .130, 'lift_hw_m': .130} for r in wrapped)


def test_widths_move_only_squeeze_lift_and_tuck_sideways(tmp_path, monkeypatch):
    T = t4()
    bare = commands(T.run(T.reference(), T.World()))
    squeeze0, lift0, tuck0 = grasp_poses(bare)
    assert half_width(squeeze0) == pytest.approx(.130, abs=1e-9)     # 0.105 + 0.05 - 0.025
    assert half_width(lift0) == pytest.approx(.130, abs=1e-9)
    expect = {'p3e9_touch': (.17, .17), 'p3e9_mid': (.15, .15), 'p3e9_liftouch': (.130, .17), 'p3e9_deep': (.105, .105)}
    for name, (squeeze_hw, lift_hw) in expect.items():
        cmds = commands(T.run(build(name, runs=tmp_path, monkeypatch=monkeypatch), T.World()))
        squeeze, lift, tuck = grasp_poses(cmds)
        for a, b, hw in ((squeeze, squeeze0, squeeze_hw), (lift, lift0, lift_hw), (tuck, tuck0, lift_hw)):
            assert half_width(a) == pytest.approx(hw, abs=1e-9), name
            for side, sign in (('left', 1.), ('right', -1.)):
                d = np.subtract(a['hands'][side]['position'], b['hands'][side]['position'])
                assert d[0] == pytest.approx(0., abs=1e-12) and d[2] == pytest.approx(0., abs=1e-12)
                assert sign*d[1] == pytest.approx(hw-.130, abs=1e-9)   # only along y, symmetric
            assert a['hands']['left'].get('palm') == b['hands']['left'].get('palm')
        k = bare.index(squeeze0)
        assert cmds[:k] == bare[:k], name                # everything before the squeeze is the reference's own
        assert len(cmds) > k+4


def test_touch_table_lookup_and_fallback(tmp_path, monkeypatch):
    table = {str(SEED): .17, '1': .16, '2': .18, '_about': 'not a seed'}
    c = build('p3e9_touch', table, tmp_path, monkeypatch)
    assert c.widths() == (.17, .17) and not c.fallback
    c.set_episode(99)                                   # no measurement on this layout: the table's median
    assert c.widths() == (pytest.approx(.17), pytest.approx(.17)) and c.fallback
    m = build('p3e9_mid', table, tmp_path, monkeypatch)
    assert m.widths() == (pytest.approx(.15), pytest.approx(.15))


def test_touch_needs_the_episode(tmp_path, monkeypatch):
    config = load_config(CONFIG)
    monkeypatch.setenv('KVLA_AGENTIC_RUNS', str(tmp_path))
    (tmp_path/'p3e9-touch-o1.json').write_text(json.dumps({str(SEED): .17}))
    c = press.make_commander(config['commanders']['p3e9_touch'], config, make_like_serve_oracle(config), 'pp_box')
    with pytest.raises(RuntimeError):
        c.widths()
    run = tmp_path/'p3e9eval-pp_box-p3e9_touch-x-g0r00'
    run.mkdir()
    with pytest.raises(RuntimeError):
        c.bind(type('Loop', (), {'run': run})())
    (run/'episodes.json').write_text(json.dumps({'episodes': [{'seed': 0, 'episode_seed': SEED, 'repeat_idx': 0}]}))
    c.bind(type('Loop', (), {'run': run})())
    record = json.loads((run/'loop'/'p3e9_press.json').read_text())
    assert record['touch_hw_m'] == .17 and record['squeeze_hw_m'] == .17 and record['lift_hw_m'] == .17
    assert record['held_move_inward_m'] == pytest.approx(.035) and record['touch_fallback_median'] is False


def test_each_commander_has_its_own_module():
    a, b = build('p3e9_deep'), build('p3e9_orig')
    assert a.script.plan_box.__func__.__globals__ is not b.script.plan_box.__func__.__globals__


def test_out_of_range_refused():
    with pytest.raises(ValueError):
        press.PressReference(t4().reference(), .3, .13)
    with pytest.raises(ValueError):
        press.PressReference(t4().reference(), 'wide', .13)
    with pytest.raises(ValueError):
        press.PressReference(t4().reference(), 'touch', .13)    # no table


def test_contact_bodies_record_is_per_body_and_not_summed():
    """read_contact_bodies keeps each body's force; read_contact's per-hand sum cancels opposite fingers."""
    import torch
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
