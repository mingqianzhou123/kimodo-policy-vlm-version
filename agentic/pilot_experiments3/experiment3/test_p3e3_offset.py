"""Third pilot batch, experiment 3, offline: the box-offset wrapper around the scripted reference, in experiment 4's toy
world (no simulator, no model)."""
import copy
import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
PILOTS2 = HERE.parents[1]/'pilot_experiments2'
for _p in (PILOTS2/'experiment3', PILOTS2/'experiment4', HERE.parents[1]/'scripts', HERE.parents[1]):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from kimodo_vla.agent.commander import ScriptedCommander, load_config  # noqa: E402
import p3e3_offset as off  # noqa: E402

CONFIG = HERE/'p3e3_harness.json'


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


def build(name, episode_seed=575085118):
    config = load_config(CONFIG)
    commander = off.make_commander(config['commanders'][name], config, make_like_serve_oracle(config), 'pp_box')
    commander.set_episode(episode_seed)
    return commander


def box(o):
    return next(x for x in o['objects'] if x['name'] == 'box')


def yaw_of(q):
    w, x, y, z = q
    return np.degrees(np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z)))


def test_harness_reference_is_experiment3s_unchanged():
    config = load_config(CONFIG)
    base = json.loads((PILOTS2/'experiment3'/'exp3_harness.json').read_text())
    assert config['commanders']['scripted_hitch_main2']['options'] == base['commanders']['scripted_hitch_main2']['options']
    for name in ('p3e3_off0', 'p3e3_off2', 'p3e3_off5', 'p3e3_yaw5', 'p3e3_shelf2'):
        spec = config['commanders'][name]
        assert spec['kind'] == 'ladder' and spec['reference'] == 'scripted_hitch_main2'
        assert spec['planner'] == base['commanders']['scripted_hitch_main2']['planner']
        assert spec['noise_seed'] == 20261211
    assert config['planner'] == base['planner'] and config['limits'] == base['limits'] and config['budgets'] == base['budgets']


def test_draws_fixed_per_episode_and_shared_across_sizes():
    a, sa, ha = off.draws(20261211, 575085118)
    b, sb, hb = off.draws(20261211, 575085118)
    assert np.allclose(a, b) and sa == sb and np.allclose(ha, hb)
    assert abs(np.linalg.norm(a)-1) < 1e-12 and abs(np.linalg.norm(ha)-1) < 1e-12 and sa in (-1., 1.)
    c, _, _ = off.draws(20261211, 575085119)
    assert not np.allclose(a, c)
    two, five = build('p3e3_off2'), build('p3e3_off5')
    assert np.allclose(np.asarray(five.box_dxy)/.05, np.asarray(two.box_dxy)/.02)
    assert abs(np.linalg.norm(two.box_dxy)-.02) < 1e-12 and abs(np.linalg.norm(five.box_dxy)-.05) < 1e-12


def test_directions_spread_over_episodes():
    """Over many episode seeds the drawn directions cover the circle (no bias toward one side)."""
    angles = np.array([np.arctan2(*off.draws(20261211, s)[0][::-1]) for s in range(2000)])
    counts, _ = np.histogram(angles, bins=8, range=(-np.pi, np.pi))
    assert counts.min() > 180


def test_perturb_moves_only_what_it_should():
    o = copy.deepcopy(t4().OBS0)
    keep = copy.deepcopy(o)
    assert off.perturb(o) == o
    seen = off.perturb(o, (0.03, -0.04), 0., (0., 0.))
    assert o == keep                                   # the original is not touched
    assert np.allclose(np.subtract(box(seen)['position'], box(o)['position']), [0.03, -0.04, 0.])
    assert box(seen)['quat_wxyz'] == box(o)['quat_wxyz']
    for name in ('table', 'shelf', 'shelf_target_layer'):
        assert next(x for x in seen['objects'] if x['name'] == name) == next(x for x in o['objects'] if x['name'] == name)
    assert seen['robot'] == o['robot']
    turned = off.perturb(o, (0., 0.), -5., (0., 0.))
    assert abs(yaw_of(box(turned)['quat_wxyz'])-yaw_of(box(o)['quat_wxyz'])+5.) < 1e-3   # the toy quaternion is rounded, not unit
    assert abs(np.linalg.norm(box(turned)['quat_wxyz'])-np.linalg.norm(box(o)['quat_wxyz'])) < 1e-9
    assert abs(box(turned)['yaw_deg']-(box(o)['yaw_deg']-5.)) < 1e-9
    assert box(turned)['position'] == box(o)['position']
    moved = off.perturb(o, (0., 0.), 0., (0.02, 0.01))
    for name in ('shelf', 'shelf_target_layer'):
        a = next(x for x in moved['objects'] if x['name'] == name)
        b = next(x for x in o['objects'] if x['name'] == name)
        assert np.allclose(np.subtract(a['min'], b['min']), [.02, .01, 0.])
        assert np.allclose(np.subtract(a['max'], b['max']), [.02, .01, 0.])
        assert np.allclose(np.subtract(a['oriented']['center'], b['oriented']['center']), [.02, .01, 0.])
        assert a['oriented']['yaw_deg'] == b['oriented']['yaw_deg']
    assert box(moved) == box(o)


def commands(records):
    return [r['command'] for r in records]


def test_zero_offset_is_the_reference_command_for_command():
    """Off by default: with no offset the wrapper gives the reference's commands exactly, through a whole episode."""
    T = t4()
    bare = T.run(T.reference(), T.World())
    wrapped = T.run(build('p3e3_off0'), T.World())
    assert commands(wrapped) == commands(bare)
    assert len(bare) > 15 and bare[-1]['command']['type'] == 'done'
    assert all(r['p3e3']['box_dxy'] == [0., 0.] for r in wrapped)


def test_offset_moves_the_stance_and_the_reach_by_the_offset():
    """With the box read 5 cm off, the walk to the stance and the hands' reach target move with the read box."""
    T = t4()
    bare_world, off_world = T.World(), T.World()
    bare = T.run(T.reference(), bare_world)
    c = build('p3e3_off5')
    shifted = T.run(c, off_world)
    dxy = np.asarray(c.box_dxy)
    assert abs(np.linalg.norm(dxy)-.05) < 1e-12
    pre = lambda recs: next(r['command'] for r in recs if r['command']['type'] == 'hand_pose'
                            and r['command'].get('duration_s') == 1.0 and 'palm' in r['command']['hands']['left'])
    for side in ('left', 'right'):
        d = np.subtract(pre(shifted)['hands'][side]['position'], pre(bare)['hands'][side]['position'])
        assert np.allclose(d[:2], dxy, atol=1e-6) and abs(d[2]) < 1e-6
    # the reference really saw the moved box, the world kept the true one
    first = shifted[0]['p3e3']['seen_box_position']
    assert np.allclose(np.subtract(first, box(T.OBS0)['position'])[:2], dxy)


def test_bind_reads_the_episode_seed_and_records_the_draw(tmp_path):
    run = tmp_path/'p3e3eval-pp_box-p3e3_off2-x-g0r00'
    run.mkdir()
    (run/'episodes.json').write_text(json.dumps({'episodes': [{'seed': 0, 'episode_seed': 575085118, 'repeat_idx': 0}]}))
    config = load_config(CONFIG)
    c = off.make_commander(config['commanders']['p3e3_off2'], config, make_like_serve_oracle(config), 'pp_box')
    with pytest.raises(RuntimeError):
        c.next(copy.deepcopy(t4().OBS0))
    c.bind(type('Loop', (), {'run': run})())
    record = json.loads((run/'loop'/'p3e3_offset.json').read_text())
    assert record['episode_seed'] == 575085118 and record['box_offset_m'] == .02
    assert np.allclose(record['box_dxy'], build('p3e3_off2').box_dxy)
    empty = tmp_path/'empty'
    empty.mkdir()
    c2 = off.make_commander(config['commanders']['p3e3_off2'], config, make_like_serve_oracle(config), 'pp_box')
    with pytest.raises(RuntimeError):
        c2.bind(type('Loop', (), {'run': empty})())


def test_negative_sizes_refused():
    with pytest.raises(ValueError):
        off.OffsetReference(t4().reference(), box_offset_m=-.02)


def test_analysis_helpers():
    import p3e3_analysis as an
    old = an.old_times()
    assert all(f'g{g}r{r:02d}' in old for g in range(3) for r in range(10))   # the fixed 30
    assert old['g0r00'] == 76.9 and old['g2r06'] == 96.0 and 'g0r11' not in old
    step = lambda t, x: {'time': t, 'objects': [{'name': 'box', 'position': [x, 0., .85]}]}
    steps = [step(0., 0.), step(1., .004), step(2., .015), step(3., .2)]
    close = [{'kind': 'start', 'time': 2.5, 'command': {'type': 'hand', 'left': 'close', 'right': 'close'}}]
    assert an.first_reach_moved(steps, close) == (pytest.approx(.015), True)
    half = [{'kind': 'start', 'time': 0.5, 'command': {'type': 'hand', 'left': 'close'}}]
    assert an.first_reach_moved(steps, half) == (pytest.approx(.2), False)
    # box faces vs the robot's heading, folded to 0-45 deg (a box looks the same every 90 deg)
    assert [an.fold90(d) for d in (0, 37.3, 50, 90, -10, 135)] == pytest.approx([0, 37.3, 40, 0, 10, 45])
    q = lambda deg: [math.cos(math.radians(deg)/2), 0, 0, math.sin(math.radians(deg)/2)]
    assert an.yaw_deg(q(-29.7)) == pytest.approx(-29.7)
    turn = [{'time': 0., 'root_quat': q(0), 'objects': [{'name': 'box', 'position': [0, 0, 0], 'quat_wxyz': q(-29.7)}]},
            {'time': 1., 'root_quat': q(-28.8), 'objects': [{'name': 'box', 'position': [0, 0, 0], 'yaw_deg': -29.7}]},
            {'time': 3., 'root_quat': q(60), 'objects': [{'name': 'box', 'position': [0, 0, 0], 'yaw_deg': -29.7}]}]
    assert an.box_vs_heading(turn, close) == (pytest.approx(29.7), pytest.approx(.9))
    assert an.box_vs_heading(turn, half) == (pytest.approx(29.7), None)
