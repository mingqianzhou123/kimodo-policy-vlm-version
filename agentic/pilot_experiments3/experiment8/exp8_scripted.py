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


class DoorScript(ProbeScript):
    """Step 3 reference for OpenDoor (a push door, found with ``probe_door``): walk to a stance in front of the lever,
    right palm on the lever and press it down until the latch reads unlocked (one deeper retry), lift the hand, then
    walk forward through the doorway on a line ``line_m`` from the hinge, so the body pushes the leaf open. Positions
    from the observation only; tuned on the development seeds only."""

    def __init__(self, task='open_door', line_m=0.55, past_m=0.8, walk_step_m=0.7, hold_s=1.0, retry_z=0.82,
                 tuck=None, max_walks=4, lift_first=False, freeze_lever=False, **probe):
        super().__init__(task, **{'push_m': (), **probe})
        self.o.update(line_m=line_m, past_m=past_m, walk_step_m=walk_step_m, hold_s=hold_s, retry_z=retry_z,
                      tuck=tuck, max_walks=max_walks, lift_first=lift_first, freeze_lever=freeze_lever)
        self.frozen = None
        self.pressed, self.retried, self.through_walks, self.alt_tucks, self.opened = False, False, 0, [], False

    def geometry(self, observation):
        # freeze_lever: the lever as first seen (before the hand touches it). Read afresh, the lever moves with the
        # leaf once the latch is open, and the lift-off target then follows it into the door (dev 94003, 94009).
        if not self.o['freeze_lever']:
            return super().geometry(observation)
        if self.frozen is None:
            self.frozen = super().geometry(observation)
        return self.frozen

    def hinge(self, observation):
        joints = _obj(observation, 'door_state')
        return np.asarray(joints['leaf_link_pos'][:2], dtype=float)

    def next(self, observation):
        last = observation.get('last_command') or {}
        refused = last.get('status') == 'planner_refused'
        kind = last.get('command', {}).get('type')
        if refused and kind == 'hand_pose' and self.queue and self.queue[0]['type'] == 'hand':
            if self.alt_tucks:                           # the chest pose was refused: the next fallback pose
                return self.alt_tucks.pop(0)
            self.queue.pop(0)                            # none reachable: walk with open hands (arms at the sides)
        if refused and kind == 'walk' and self.stage == 'through':
            self.through_walks -= 1                      # a refused walk does not count
            if not self.opened:                          # the closed hands hold the arms where the planner cannot
                self.opened = True
                return {'type': 'hand', 'left': 'open', 'right': 'open'}
        if self.stage in ('face', 'walk') or (self.stage == 'hand' and self.queue):
            return super().next(observation)
        along, through, side, wrist, top = self.geometry(observation)
        door = _obj(observation, 'door_state')
        pose = lambda xy, z: {'right': {'position': [float(xy[0]), float(xy[1]), float(z)], 'palm': [0., 0., -1.],
                                        'fingers': [float(side*along[0]), float(side*along[1]), 0.]}}
        if self.stage == 'hand':                      # pressed once: wait for the latch
            self.stage = 'check'
            return {'type': 'hand_pose', 'hands': pose(wrist, self.o['press_z']), 'duration_s': self.o['hold_s']}
        if self.stage == 'check':
            if not door.get('latch_unlocked') and not self.retried:
                self.retried = True
                return {'type': 'hand_pose', 'hands': pose(wrist, self.o['retry_z']), 'duration_s': 1.5}
            self.stage = 'lift'
            if not self.o['tuck'] or self.o['lift_first']:   # lift_first: off the lever before the chest pose
                return {'type': 'hand_pose', 'hands': pose(wrist-0.15*through, top+0.10), 'duration_s': 1.0}
        if self.stage == 'lift':
            self.stage = 'through'
            tuck = self.o['tuck']
            if tuck:   # fists in front of the chest (arms held while walking with closed hands), pushing the leaf
                robot = observation['robot']
                yaw = np.radians(robot['heading_deg'])
                fwd, left = np.array([np.cos(yaw), np.sin(yaw)]), np.array([-np.sin(yaw), np.cos(yaw)])
                p = _ground(robot['pelvis'])
                at = lambda k, far: [*map(float, p+(tuck['forward_m']+far*0.08)*fwd+k*(tuck['half_m']+far*0.03)*left),
                                     float(tuck['z'])]
                ahead = lambda far: {'type': 'hand_pose', 'duration_s': 1.5, 'hands': {
                    s: {'position': at(k, far), 'palm': [float(fwd[0]), float(fwd[1]), 0.], 'fingers': [0., 0., 1.]}
                    for s, k in (('left', 1), ('right', -1))}}
                # palm down, fingers toward the midline (the lever's orientation for the right hand)
                inward = lambda far: {'type': 'hand_pose', 'duration_s': 1.5, 'hands': {
                    s: {'position': at(k, far), 'palm': [0., 0., -1.], 'fingers': [float(-k*left[0]), float(-k*left[1]), 0.]}
                    for s, k in (('left', 1), ('right', -1))}}
                # fallbacks when the planner refuses: palm down, then both a little farther out
                self.alt_tucks = [inward(0), ahead(1), inward(1)]
                self.queue = [ahead(0),
                              {'type': 'hand', 'left': 'close', 'right': 'close'}]
                return self.queue.pop(0)
        if self.queue:
            return self.queue.pop(0)
        if self.stage == 'through':
            robot = observation['robot']
            line = _obj(observation, 'doorway')
            hinge = self.hinge(observation)
            # the walking line: ``line_m`` from the hinge along the doorway, toward the latch side
            toward = np.sign(np.dot(np.asarray(line['to'][:2])+np.asarray(line['from'][:2])-2*hinge, along)) or 1.
            goal_a = np.dot(hinge, along)+toward*self.o['line_m']
            goal_t = np.dot(line['from'][:2], through)+self.o['past_m']
            p = _ground(robot['pelvis'])
            d_a, d_t = goal_a-np.dot(p, along), goal_t-np.dot(p, through)
            if d_t > 0.06 and self.through_walks < self.o['max_walks']:
                self.through_walks += 1
                step = min(d_t, self.o['walk_step_m'])
                d = step*through+d_a*along
                yaw = np.radians(robot['heading_deg'])
                fwd, left = np.cos(yaw)*d[0]+np.sin(yaw)*d[1], -np.sin(yaw)*d[0]+np.cos(yaw)*d[1]
                return {'type': 'walk', 'forward_m': float(fwd), 'left_m': float(left)}
        return None
