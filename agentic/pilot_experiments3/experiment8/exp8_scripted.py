"""Experiment 8 (third pilot batch): scripted command sources for OpenDoor (task ``open_door``).

New command sources beside experiment 3's (``exp3_scripted`` is not changed). ``next(observation)`` returns one
command dict, or None when the script is done. Every position comes from the ground-truth observation
(``agentic/arena/command_loop.py`` with ``agentic/arena/door_state.py``: ``door_state``, ``doorway``, ``door_leaf``,
``door_handle``, ``door_frame_body``).
"""
import numpy as np


class LookScript:
    """Step 2 check: stand, record the scene, one short walk toward the door, a small turn and back, close the right
    hand and open it; the door is not touched."""

    def __init__(self, task='open_door'):
        if task != 'open_door':
            raise ValueError(task)
        self.step = 0

    def next(self, observation):
        k, self.step = self.step, self.step+1
        return [{'type': 'walk', 'forward_m': 0.2, 'left_m': 0.0},
                {'type': 'turn', 'left_deg': -30},
                {'type': 'turn', 'left_deg': 30},
                {'type': 'hand', 'right': 'close'},
                {'type': 'hand', 'right': 'open'}][k] if k < 5 else None


def _obj(observation, name):
    return next((o for o in observation['objects'] if o['name'] == name), None)


def _door_axes(observation):
    """Unit vectors on the floor: ``along`` the doorway line and ``through`` it (away from the robot's start side)."""
    line = _obj(observation, 'doorway')
    a = np.subtract(line['to'][:2], line['from'][:2])
    t = np.asarray(line['through'][:2], dtype=float)
    return a/np.linalg.norm(a), t/np.linalg.norm(t)


def _ground(xy):
    return np.asarray(xy[:2], dtype=float)


class ProbeScript:
    """Step 2 check, development only (not a reference): find out which way the leaf swings and what holds it.
    Walk to a stance in front of the lever, put the right palm on the lever with the fingers along it, press it down,
    then move the wrist forward through the doorway (a push). The record (``steps.jsonl``: leaf and handle angles,
    latch, joint drive values, hand contact force) answers push or pull. Positions from the observation only."""

    def __init__(self, task='open_door', forward_m=0.42, right_m=0.18, above_m=0.05, press_z=0.86,
                 from_pivot_m=0.03, push_m=(0.25, 0.40)):
        if task != 'open_door':
            raise ValueError(task)
        self.o = dict(forward_m=forward_m, right_m=right_m, above_m=above_m, press_z=press_z,
                      from_pivot_m=from_pivot_m, push_m=list(push_m))
        self.stage, self.queue, self.walks = 'face', [], 0

    def geometry(self, observation):
        along, through = _door_axes(observation)
        door = _obj(observation, 'door_state')
        pivot = np.asarray(door['handle_link_pos'], dtype=float)
        lo, hi = np.asarray(door['handle_box_min']), np.asarray(door['handle_box_max'])
        centre = (lo+hi)/2
        side = np.sign(np.dot(centre[:2]-pivot[:2], along)) or -1.   # the lever's free end, along the doorway
        corners = np.array([[x, y] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])])
        near = float(np.min(corners @ through))                       # the lever's face toward the robot
        lever_t = near+0.04
        base = pivot[:2]+(lever_t-np.dot(pivot[:2], through))*through
        wrist = base+side*self.o['from_pivot_m']*along
        return along, through, side, wrist, float(hi[2])

    def next(self, observation):
        along, through, side, wrist, top = self.geometry(observation)
        robot = observation['robot']
        if self.stage == 'face':
            self.stage = 'walk'
            want = np.degrees(np.arctan2(through[1], through[0]))
            turn = (want-robot['heading_deg']+180.) % 360.-180.
            if abs(turn) > 4.:
                return {'type': 'turn', 'left_deg': float(turn)}
        if self.stage == 'walk':
            right = np.array([through[1], -through[0]])
            goal = wrist-self.o['forward_m']*through-self.o['right_m']*right
            yaw = np.radians(robot['heading_deg'])
            d = goal-_ground(robot['pelvis'])
            fwd, left = np.cos(yaw)*d[0]+np.sin(yaw)*d[1], -np.sin(yaw)*d[0]+np.cos(yaw)*d[1]
            if np.hypot(fwd, left) > 0.06 and self.walks < 3:
                self.walks += 1
                return {'type': 'walk', 'forward_m': float(np.clip(fwd, -2, 2)), 'left_m': float(np.clip(left, -2, 2))}
            self.stage = 'hand'
            fingers = [float(side*along[0]), float(side*along[1]), 0.]
            pose = lambda xy, z: {'right': {'position': [float(xy[0]), float(xy[1]), float(z)],
                                            'palm': [0., 0., -1.], 'fingers': fingers}}
            self.queue = [{'type': 'hand_pose', 'hands': pose(wrist, top+self.o['above_m']), 'duration_s': 2.0},
                          {'type': 'hand_pose', 'hands': pose(wrist, self.o['press_z']), 'duration_s': 1.5}]
            self.queue += [{'type': 'hand_pose', 'hands': pose(wrist+m*through, self.o['press_z']), 'duration_s': 2.0}
                           for m in self.o['push_m']]
        return self.queue.pop(0) if self.queue else None
