"""The higher-step switch (kinematic.py walk_swing_height_m, hitch_server.with_swing_height) without HITCH: off, the
message to HITCH is exactly as before; on, only walks carry the swing apex, and only HITCH's walk skill gets it."""
import numpy as np
from scipy.spatial.transform import Rotation

from kimodo_vla.agent.hitch_server import with_swing_height
from kimodo_vla.agent.kinematic import SETTINGS, KinematicPlanner


class Client:
    def __init__(self):
        self.messages = []

    def plan(self, message):
        self.messages.append(message)
        world = np.repeat(np.asarray(message['start_pose'])[None], 30, 0)
        return {'ok': True, 'passed': True, 'world': world.tolist(), 'end_torso': [0, 0], 'duration_s': .58}


class FK:
    def __call__(self, joints, root, rotation, body_names):
        return np.zeros((len(body_names), 3))+root, np.repeat(np.asarray(rotation)[None], len(body_names), 0)


def sample():
    q = Rotation.from_euler('z', np.radians(90.)).as_quat(scalar_first=True).tolist()
    return {'time': 3., 'root_pos': [1., 1., .77], 'root_quat': q, 'reference_root_pos': [1., 1., .77],
            'reference_root_quat': q, 'joints': [0.]*29, 'reference_joints': [0.]*29}


def messages(tmp_path, settings):
    client = Client()
    planner = KinematicPlanner(tmp_path, settings=settings, fk=FK(), client=client)
    context = {'history': [sample()], 'hands': [0, 0], 'heading': np.eye(3), 'folder': tmp_path}
    planner.start({'type': 'walk', 'forward_m': .5, 'left_m': 0.}, context)
    planner.start({'type': 'turn', 'left_deg': 45.}, context)
    return client.messages


def test_off_by_default_and_message_unchanged(tmp_path):
    assert SETTINGS['walk_swing_height_m'] is None
    base = messages(tmp_path/'a', None)
    assert all('swing_height_m' not in m for m in base)
    assert messages(tmp_path/'b', {'walk_swing_height_m': None}) == base


def test_on_only_adds_the_swing_apex(tmp_path):
    base, high = messages(tmp_path/'a', None), messages(tmp_path/'b', {'walk_swing_height_m': .12})
    assert len(base) == len(high)
    for b, h in zip(base, high):
        assert {k: v for k, v in h.items() if k != 'swing_height_m'} == b
        assert h.get('swing_height_m') == (.12 if 'walk' in h['request'] else None)


def test_server_sets_only_the_walk_skill():
    calls = []
    step = lambda skill, parameters, state, offset: calls.append((skill, parameters)) or skill
    assert with_swing_height(step, None) is step
    higher = with_swing_height(step, .16)
    walk = {'target': [.5, 0.], 'turn_deg': 0}
    higher('walk', walk, None, 0)
    higher('hold', {'duration_s': 1.}, None, 0)
    assert calls == [('walk', {'target': [.5, 0.], 'turn_deg': 0, 'swing_height_m': .16}), ('hold', {'duration_s': 1.})]
    assert walk == {'target': [.5, 0.], 'turn_deg': 0}    # the caller's parameters are not changed
