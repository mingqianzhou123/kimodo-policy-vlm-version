"""Toy logs for kimodo_vla.agent.episode_events (pilot batch 3, experiment 13)."""
import numpy as np

from kimodo_vla.agent import episode_events as ev


def toy(force_on=True, drop_at=4.0, end=8.0, dt=.02):
    """Hands close at 1 s, lift at 2-3 s to 10 cm, the box falls out at drop_at (hands stay closed)."""
    t = np.arange(0, end+1e-9, dt)
    closed = np.stack([t >= 1.]*2, axis=1)
    z = np.where(t < 2, 0., np.minimum((t-2)*.1, .1))
    z = np.where(t >= drop_at, 0., z)
    wrist_z = .1+np.where(t < 2, 0., np.minimum((t-2)*.1, .1))
    wrist = np.stack([np.stack([np.zeros_like(t), np.full_like(t, .15), wrist_z], 1),
                      np.stack([np.zeros_like(t), np.full_like(t, -.15), wrist_z], 1)], 1)
    obj = np.stack([np.zeros_like(t), np.zeros_like(t), .1+z], 1)
    f = np.where((t >= 1.) & (t < drop_at) & force_on, 10., 0.)
    fr = ev.Frames(t=t, closed=closed, wrist=wrist, obj=obj, quat=np.tile([1, 0, 0, 0], (len(t), 1)),
                   yaw=np.zeros_like(t), force=np.stack([f, f], 1))
    m = lambda tt: {'root': [0, 0, .8], 'wrists': {s: {'position': [0, y, .1+min(max(tt-2, 0)*.1, .1)]}
                                                    for s, y in (('left', .15), ('right', -.15))}}
    cmds = [{'index': 0, 'type': 'hand', 'time': .9, 'command': {'left': 'close', 'right': 'close'},
             'measured': m(.9), 'end': {'time': 1.0, 'measured': m(1.)}},
            {'index': 1, 'type': 'hand_pose', 'time': 2., 'command': {'hands': {}}, 'measured': m(2.),
             'target': {'wrists': {'left': {'position': [0, .15, .2]}, 'right': {'position': [0, -.15, .2]}}},
             'end': {'time': 3., 'measured': m(3.)}},
            {'index': 2, 'type': 'walk', 'time': 3.5, 'command': {}, 'measured': m(3.5), 'end': {'time': 6., 'measured': m(6.)}}]
    return fr, cmds


def run(fr, cmds):
    return ev.episode_events(fr, cmds, lambda c: False, rest=.1, quat0=[1, 0, 0, 0], lift_a_m=.05, hands=(0, 1),
                             reached_fn=lambda p: False, settle={'settled': False}, done={'said': True, 'time': 7.,
                             'end_reason': 'commander_done'}, success={'cut': False})


def test_drop_while_walking():
    fr, cmds = toy()
    r = run(fr, cmds)
    assert r['first_lift']['index'] == 1
    assert r['A']['at_lift_end_2s'] is False and r['B']['at_lift_end_2s'] is False   # 3 s + 2 = 5 s, dropped at 4
    assert r['A']['releases'][0]['running']['cat'] == '走'
    assert r['A']['releases'][0]['how'] == '手合着、物体没了'
    assert r['A']['cause'].startswith('4 ')
    assert r['A']['earliest']['what'] == '离手'


def test_rule_b_needs_force():
    fr, cmds = toy(force_on=False, drop_at=99.)
    r = run(fr, cmds)
    assert r['A']['held_2s'] and not r['B']['ever']
    assert r['a_without_force_s'] > 1.
    assert '手上没力却 A 判拿着' in r['A']['tags']


def test_held_through():
    fr, cmds = toy(drop_at=99.)
    r = run(fr, cmds)
    assert r['A']['at_lift_end_2s'] and r['B']['at_lift_end_2s']
    assert r['A']['held_at_end'] and not r['A']['releases']
    assert r['A']['cause'].startswith('6 ')
