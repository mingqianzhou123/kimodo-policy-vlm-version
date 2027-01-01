"""Experiment 3-10: the fixed carry of ``simple_carry.py`` (step 3b, 40/40) as commands of the command set, for checking
the SIMPLE bridge (``simple_bridge.py``) end to end. No model: every command is computed from the ground-truth
objects in the observation (``cracker_box``, ``basket``: pose and axis-aligned bounds) and the measured robot.

The same values as ``simple_carry.py`` at 9ce5aa2 with ``--yaw-ref max --yaw-offset-deg 4.7``; what differs is only
what the command set and the loop impose:
  - the left hand is moved aside by naming it in the pre-reach ``hand_pose`` (its wrist where the palm lands at
    ``simple_carry``'s ``--left-aside`` palm point with HITCH's Dex3 palm offset, palm inward, fingers forward);
  - the turn is ``left_deg`` 179 (a 180 is wrapped to -180 by the planner: a turn the other way);
  - walks are relative to the robot (forward, left); the planner plans from the measured root;
  - the loop's start hold (0.6 s) and the planner's hand toggle hold (``hand_toggle_s``) replace the script's stand
    and grip holds; no settle after each motion.
"""
import numpy as np

from kimodo_vla.agent.commands import palm_and_fingers

PALM_OFFSET_LEFT = np.array([0.090, -0.017, 0.0])   # HITCH's Dex3 palm in the left wrist link (hands.py, dex3)


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])


def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1., 0], [-s, 0, c]])


def wrap(a):
    return (a+np.pi) % (2*np.pi)-np.pi


class CarryScript:
    def __init__(self, task='simple_carry', pre=(-0.17, -0.20, 0.07), grasp=(-0.156, -0.129, 0.071), pitch_deg=13.5,
                 yaw_offset_deg=4.7, left_palm=(0.10, 0.30, 0.95), lift_m=0.20, lift_s=1.5, drop_m=0.05,
                 walk_pieces=2, turn_deg=179, pre_s=1.5, reach_s=1.0, lower_s=1.5, retract_s=1.0):
        if task != 'simple_carry':
            raise ValueError(task)
        self.pre, self.grasp = np.array(pre, float), np.array(grasp, float)
        self.pitch, self.yaw_offset = np.radians(pitch_deg), np.radians(yaw_offset_deg)
        self.left_palm = np.array(left_palm, float)
        self.lift_m, self.lift_s, self.drop_m = lift_m, lift_s, drop_m
        self.walk_pieces, self.turn_deg = int(walk_pieces), turn_deg
        self.pre_s, self.reach_s, self.lower_s, self.retract_s = pre_s, reach_s, lower_s, retract_s
        self.steps = self.plan()
        self.index = 0
        self.memory = {}

    def plan(self):
        steps = ['pre_reach', 'reach', 'close', 'lift', 'turn']
        steps += [f'walk_{i}' for i in range(self.walk_pieces)]
        return steps+['lower', 'open', 'retract']

    @staticmethod
    def hand(side, position, rotation):
        palm, fingers = palm_and_fingers(side, rotation)
        return {'position': np.asarray(position, float).round(4).tolist(), 'palm': palm.round(4).tolist(),
                'fingers': fingers.round(4).tolist()}

    def next(self, observation):
        if self.index >= len(self.steps):
            return None
        name = self.steps[self.index]
        self.index += 1
        robot = observation['robot']
        objects = {o['name']: o for o in observation['objects']}
        box, basket = objects['cracker_box'], objects['basket']
        pelvis = np.asarray(robot['pelvis'], float)
        heading = np.radians(robot['heading_deg'])
        right = robot['wrists']['right']
        wrist = np.asarray(right['position'], float)
        palm, fingers = np.asarray(right['palm'], float), np.asarray(right['fingers'], float)
        y = palm                                     # right palm = the link's +y
        x = fingers-(fingers @ y)*y
        x /= np.linalg.norm(x)
        wrist_rotation = np.stack([x, y, np.cross(x, y)], axis=1)
        if name in ('pre_reach', 'reach'):
            if 'Rw' not in self.memory:
                yaw_box = np.radians(box['yaw_deg'])
                from_box = yaw_box+self.yaw_offset
                yaw = heading+max(0., wrap(from_box-heading))
                self.memory.update(Rw=rot_z(yaw) @ rot_y(self.pitch), box_frame=rot_z(yaw_box),
                                   box_pos=np.asarray(box['position'], float))
            local = self.pre if name == 'pre_reach' else self.grasp
            goal = self.memory['box_pos']+self.memory['box_frame'] @ local
            hands = {'right': self.hand('right', goal, self.memory['Rw'])}
            if name == 'pre_reach':
                h = rot_z(heading)
                left = np.r_[pelvis[:2]+(h @ np.r_[self.left_palm[:2], 0.])[:2], self.left_palm[2]]-h @ PALM_OFFSET_LEFT
                hands['left'] = self.hand('left', left, h)    # palm inward (-y of the heading frame), fingers forward
            return {'type': 'hand_pose', 'hands': hands, 'duration_s': self.pre_s if name == 'pre_reach' else self.reach_s}
        if name == 'close':
            return {'type': 'hand', 'right': 'close'}
        if name == 'lift':
            return {'type': 'hand_pose', 'hands': {'right': self.hand('right', wrist+[0, 0, self.lift_m], wrist_rotation)},
                    'duration_s': self.lift_s}
        if name == 'turn':
            return {'type': 'turn', 'left_deg': self.turn_deg}
        if name.startswith('walk_'):
            piece = int(name.split('_')[1])
            if 'pelvis_goal' not in self.memory:
                centre = (np.asarray(basket['min'])[:2]+np.asarray(basket['max'])[:2])/2
                self.memory['pelvis_goal'] = centre-(np.asarray(box['position'], float)[:2]-pelvis[:2])
            d = (self.memory['pelvis_goal']-pelvis[:2])/(self.walk_pieces-piece)
            c, s = np.cos(heading), np.sin(heading)
            return {'type': 'walk', 'forward_m': round(float(c*d[0]+s*d[1]), 4), 'left_m': round(float(-s*d[0]+c*d[1]), 4)}
        if name == 'lower':
            centre = (np.asarray(basket['min'])[:2]+np.asarray(basket['max'])[:2])/2
            box_lo, box_hi = np.asarray(box['min'], float), np.asarray(box['max'], float)
            drop = (basket['min'][2]+0.02+self.drop_m)-box_lo[2]
            goal = wrist+np.r_[centre-(box_lo[:2]+box_hi[:2])/2, drop]
            return {'type': 'hand_pose', 'hands': {'right': self.hand('right', goal, wrist_rotation)}, 'duration_s': self.lower_s}
        if name == 'open':
            return {'type': 'hand', 'right': 'open'}
        if name == 'retract':
            goal = wrist+np.r_[-0.12*np.cos(heading), -0.12*np.sin(heading), 0.08]
            return {'type': 'hand_pose', 'hands': {'right': self.hand('right', goal, wrist_rotation)},
                    'duration_s': self.retract_s}
        raise AssertionError(name)


class PickScript(CarryScript):
    """The pick tasks (2026-12-12): walk the pelvis to where it stood relative to the box in the carry episodes, then
    ``CarryScript``'s pre-reach (left hand aside), reach, close and lift, then ``done`` (the loop holds the last
    reference; the episode ends on the official success or the step limit). No model: ground truth of the box only.

    ``approach``: the pelvis goal behind the box (metres along the heading) and the box's offset to the pelvis's left;
    the carry's start (pelvis x -0.705 m, box centre x about -0.315 m, y 0.02 m to the right) gives (0.39, -0.02)."""

    TASKS = ('simple_xmove_pick', 'simple_bend_pick', 'simple_xmove_bend_pick')

    def __init__(self, task='simple_xmove_pick', approach=(0.39, -0.02), walk_min_m=0.05, pelvis_m=None, **kw):
        if task not in self.TASKS:
            raise ValueError(task)
        self.approach, self.walk_min_m, self.pelvis_m = np.asarray(approach, float), walk_min_m, pelvis_m
        super().__init__(task='simple_carry', **kw)
        self.task = task

    def plan(self):
        return ['walk', 'pelvis', 'pre_reach', 'reach', 'close', 'lift']

    def next(self, observation):
        while self.index < len(self.steps) and self.steps[self.index] in ('walk', 'pelvis'):
            name = self.steps[self.index]
            self.index += 1
            robot = observation['robot']
            if name == 'pelvis' and self.pelvis_m is not None:
                return {'type': 'pelvis_height', 'height_m': self.pelvis_m}
            if name == 'walk':
                box = {o['name']: o for o in observation['objects']}['cracker_box']
                pelvis = np.asarray(robot['pelvis'], float)
                heading = np.radians(robot['heading_deg'])
                c, s = np.cos(heading), np.sin(heading)
                d = np.asarray(box['position'], float)[:2]-pelvis[:2]
                forward, left = c*d[0]+s*d[1]-self.approach[0], -s*d[0]+c*d[1]-self.approach[1]
                if np.hypot(forward, left) >= self.walk_min_m:
                    return {'type': 'walk', 'forward_m': round(float(forward), 4), 'left_m': round(float(left), 4)}
        if self.index >= len(self.steps):
            return None
        observation = {**observation, 'objects': [o for o in observation['objects']]+[{'name': 'basket'}]}
        return super().next(observation)


class FactProbe:
    """Check of the bridge and of the prompt's robot facts (not a task): a sideways walk with both hands open (do the
    hands go to the sides first?), a 90 degree turn, the right hand closed and a walk (are the arms held as they
    were?), the hand opened, then the prompt's pelvis heights 0.40, 0.45 (is the episode stopped?) and 0.79, then done.
    The walks and turn also show the error left after the corrections."""

    def __init__(self, task='simple_carry'):
        self.steps = [{'type': 'walk', 'forward_m': 0., 'left_m': 0.4}, {'type': 'turn', 'left_deg': 90},
                      {'type': 'hand', 'right': 'close'}, {'type': 'walk', 'forward_m': 0.4, 'left_m': 0.},
                      {'type': 'hand', 'right': 'open'}, {'type': 'pelvis_height', 'height_m': 0.40},
                      {'type': 'pelvis_height', 'height_m': 0.45}, {'type': 'pelvis_height', 'height_m': 0.79}]

    def next(self, observation):
        return self.steps.pop(0) if self.steps else None
