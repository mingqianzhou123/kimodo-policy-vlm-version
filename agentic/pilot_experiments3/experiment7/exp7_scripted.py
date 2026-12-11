"""Scripted commanders of experiment 7 (third pilot batch): the low box.

``SquatProbe`` (step 1): in place, no box: lower the pelvis, lean, and reach for an imaginary box ever lower.
``StandStill`` (step 2's scene check): open hands for a while, then done; nothing moves the robot.
Every command is one of the seven the model may send (kimodo_vla/agent/commands.py).
"""
import json
from pathlib import Path

import numpy as np

from kimodo_vla.agent.commands import wrist_rotation
from kimodo_vla.oracle.grasp_policy import face_yaw, waypoints

HERE = Path(__file__).resolve().parent
GRASP_CONFIG = HERE.parents[1]/'configs'/'grasp-loop.json'
# centre heights of the imaginary box, high to low: on a 0.45 / 0.30 / 0.225 / 0.15 / 0.075 m stand, on the floor
PROBE_BOX_Z = (.555, .405, .33, .255, .18, .105)
HOLD = {'type': 'hand', 'left': 'open', 'right': 'open'}   # changes nothing; the body holds hand_toggle_s (0.6 s)


def angle_between(rotation_a, rotation_b):
    r = np.asarray(rotation_a, float).T@np.asarray(rotation_b, float)
    return float(np.degrees(np.arccos(np.clip((np.trace(r)-1.)/2., -1., 1.))))


def wrist_errors(observation, targets):
    """Per side (metres, degrees): measured wrist off its target (position and palm / finger directions)."""
    out = {}
    for side, target in targets.items():
        measured = observation['robot']['wrists'][side]
        distance = float(np.linalg.norm(np.subtract(measured['position'], target['position'])))
        degrees = angle_between(wrist_rotation(side, measured['palm'], measured['fingers']),
                                wrist_rotation(side, target['palm'], target['fingers']))
        out[side] = (distance, degrees)
    return out


PROBE_AHEAD = (.30, .45)   # box centre ahead of the feet: just past the toes; where P&PBox's reference holds it
REST_AHEAD_M, REST_ABOVE_M = .20, .20   # hands-back pose, relative to the pelvis as it is at that moment


class SquatProbe:
    """Step 1. ``height_m``: the pelvis_height of this episode. For each lean in ``pitches_deg``: torso_pitch, then for
    each distance in ``ahead_m`` a ladder: the open hands go to the ``pre`` pose of the first batch's grasp (beside the
    box, palms facing) of an imaginary box whose centre is that far in front of where the pelvis stood at the start
    (= over the feet, which do not move unless the robot steps), its centre at each of ``box_z_m`` in turn, each reach
    followed by a 0.6 s hold. A ladder stops at the first reach the planner refuses or that leaves a wrist more than
    ``arrival_m`` / ``arrival_deg`` off (the frozen judge's link-3 thresholds). After every ladder the hands go back to
    a rest pose near the pelvis (``REST_*``; the planner keeps the last hand targets through a torso_pitch, so a lean
    change with the hands still out is refused). At the end: lean 0, pelvis ``stand_m``, done. It starts with a
    ``collect_m`` walk forward: HITCH refuses a height change of more than 10 cm unless the feet stand flat, parallel
    and side by side (``STANCE_REQUIRED``), and Arena's start stance is staggered; a walk ends with them collected.
    "Where the pelvis stood at the start" is after that walk."""

    def __init__(self, task=None, height_m=.60, pitches_deg=(0, 15, 30, 45), box_z_m=PROBE_BOX_Z, ahead_m=PROBE_AHEAD,
                 arrival_m=.05, arrival_deg=20., stand_m=.76, collect_m=.05):
        self.height_m, self.pitches = float(height_m), [float(p) for p in pitches_deg]
        self.box_z, self.collect_m = [float(z) for z in box_z_m], float(collect_m)
        self.ahead = [float(d) for d in (ahead_m if isinstance(ahead_m, (list, tuple)) else [ahead_m])]
        self.arrival_m, self.arrival_deg, self.stand_m = float(arrival_m), float(arrival_deg), float(stand_m)
        self.grasp = json.loads(GRASP_CONFIG.read_text())['policy']
        self.stage, self.pitch_i, self.dist_i, self.rung, self.lean = 'start', 0, 0, 0, 0.
        self.targets, self.feet, self.log = None, None, []

    def hands(self, centre):
        """``pre`` wrists of a box centred at ``centre`` facing +x (world frame), as hand_pose ``hands``."""
        w = waypoints(centre, [1., 0., 0., 0.], self.feet, self.grasp)
        hands = {}
        for i, side in enumerate(('left', 'right')):
            rotation = np.asarray(w['rotation'][i])
            palm, fingers = (-rotation[:, 1] if side == 'left' else rotation[:, 1]), rotation[:, 0]
            hands[side] = {'position': [float(v) for v in w['pre'][i]], 'palm': palm.tolist(), 'fingers': fingers.tolist()}
        return hands

    def reach(self, k):
        """The imaginary box at rung ``k`` of the current distance (the robot faces +x at the start)."""
        centre = [self.feet[0]+self.ahead[self.dist_i], self.feet[1], self.box_z[k]]
        self.targets = self.hands(centre)
        return {'type': 'hand_pose', 'hands': self.targets, 'duration_s': 1.5}

    def rest(self, observation):
        """Hands back: the same grasp pose, wrists ``REST_AHEAD_M`` ahead of and ``REST_ABOVE_M`` above the pelvis now."""
        self.stage = 'rest'
        pelvis = observation['robot']['pelvis']
        hands = self.hands([self.feet[0], self.feet[1], 0.])
        for side in hands:
            hands[side]['position'] = [pelvis[0]+REST_AHEAD_M, hands[side]['position'][1], pelvis[2]+REST_ABOVE_M]
        self.targets = None
        return {'type': 'hand_pose', 'hands': hands, 'duration_s': 1.5}

    def after_rest(self):
        self.dist_i += 1
        if self.dist_i < len(self.ahead):
            self.stage, self.rung = 'reach', 0
            return self.reach(0)
        self.dist_i = 0
        return self.next_lean()

    def next_lean(self):
        self.pitch_i += 1
        if self.pitch_i < len(self.pitches):
            self.stage = 'lean'
            command = self.lean_command(self.pitches[self.pitch_i])
            if command:
                return command
            self.stage, self.rung = 'reach', 0
            return self.reach(0)
        self.stage = 'unlean'
        return self.lean_command(0.) or self.stand_up()

    def lean_command(self, pitch):
        if abs(pitch-self.lean) < 1e-6:
            return None
        self.lean = pitch
        return {'type': 'torso_pitch', 'pitch_deg': float(pitch)}

    def stand_up(self):
        self.stage = 'end'
        return {'type': 'pelvis_height', 'height_m': self.stand_m}

    def next(self, observation):
        last = observation.get('last_command') or {}
        refused = last.get('status') == 'planner_refused'
        if self.stage == 'start':
            r = observation['robot']
            if abs(((r['heading_deg']+180.) % 360.)-180.) > 5.:
                raise ValueError(f'SquatProbe expects the P&PBox start facing +x, got {r["heading_deg"]:.1f} deg')
            self.stage = 'collect'
            return {'type': 'walk', 'forward_m': self.collect_m, 'left_m': 0.}
        if self.stage == 'collect':
            self.feet = [float(v) for v in observation['robot']['pelvis'][:2]]
            self.stage = 'lower'
            return {'type': 'pelvis_height', 'height_m': self.height_m}
        if self.stage == 'lower':
            self.stage = 'lean'
            command = self.lean_command(self.pitches[0])
            if command:
                return command
        if self.stage == 'lean':
            self.stage, self.rung = 'reach', 0
            return self.reach(0)
        if self.stage == 'reach':
            cell = {'pitch': self.pitches[self.pitch_i], 'ahead': self.ahead[self.dist_i], 'rung': self.rung}
            if refused:
                self.log.append({**cell, 'stop': 'planner_refused'})
                return self.rest(observation)
            self.stage = 'hold'
            return dict(HOLD)
        if self.stage == 'hold':
            errors = wrist_errors(observation, self.targets)
            arrived = all(d <= self.arrival_m and a <= self.arrival_deg for d, a in errors.values())
            self.log.append({'pitch': self.pitches[self.pitch_i], 'ahead': self.ahead[self.dist_i], 'rung': self.rung,
                             'arrived': arrived, 'errors': {s: list(e) for s, e in errors.items()}})
            if arrived and self.rung+1 < len(self.box_z):
                self.rung += 1
                self.stage = 'reach'
                return self.reach(self.rung)
            return self.rest(observation)
        if self.stage == 'rest':   # whatever became of the rest pose, go on (its result is in the log)
            return self.after_rest()
        if self.stage == 'unlean':
            return self.stand_up()
        return None


class StandStill:
    """Step 2's scene check: the hands stay open (each command holds 0.6 s) for ``hold_s``, then done."""

    def __init__(self, task=None, hold_s=10.):
        self.hold_s, self.start = float(hold_s), None

    def next(self, observation):
        t = float(observation['time_s'])
        self.start = t if self.start is None else self.start
        return dict(HOLD) if t-self.start < self.hold_s else None


# ---- step 3: the reference for the low box ------------------------------------------------------------------------
def _exp3_scripted():
    """experiment 3's scripted module (the P&PBox reference), loaded by path: this file is itself loaded by path."""
    import importlib.util
    path = HERE.parents[1]/'pilot_experiments2'/'experiment3'/'exp3_scripted.py'
    spec = importlib.util.spec_from_file_location('exp3_scripted_for_exp7', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


EXP3 = _exp3_scripted()


class LowPickScript(EXP3.TaskScript):
    """P&PBox's reference (``TaskScript`` with ``scripted_hitch_main2``'s options) with only the pick replaced: walk to
    ``low_stance_m`` behind the box centre (box centred between the feet, facing +x), pelvis_height
    ``squat_height_m`` and torso_pitch ``lean_deg`` (order: ``posture_order``), hands over / beside the box as the
    first batch's grasp, close, squeeze, raise the box ``low_lift_m`` with the hands, lean back to 0, pelvis back to
    ``stand_height_m``, tuck, step back; from there the P&PBox reference carries, places and releases unchanged."""

    # defaults = step 1's starting point (README, step 1 result): pelvis 0.45, no lean command, box centre 0.30 m ahead
    def __init__(self, task, squat_height_m=.45, lean_deg=0., low_stance_m=.30, low_lift_m=.08, stand_height_m=.76,
                 posture_order='squat_first', approach_tries=5, stance_tol_m=.04, face_box=False,
                 stand_steps_m=None, approach_back_m=0., open_extra_m=0., clear_m=None, **options):
        super().__init__(task, **options)
        if posture_order not in ('squat_first', 'lean_first'):
            raise ValueError(posture_order)
        self.squat_height_m, self.lean_deg = float(squat_height_m), float(lean_deg)
        self.low_stance_m, self.low_lift_m, self.stand_height_m = float(low_stance_m), float(low_lift_m), float(stand_height_m)
        self.posture_order, self.approach_tries = posture_order, int(approach_tries)
        self.stance_tol_m = float(stance_tol_m)   # walk_to tolerance at the low-pick stance (0.04 = before 12-11 13:20)
        # face_box (12-11, step 3 d1): turn to the box face nearest +x and grasp square to it. Facing +x, a box turned
        # ~45 deg is gripped on its two rear faces; on the 0.10 m column the closing fingers pushed it off (d1 90000).
        self.face_box = bool(face_box)
        # stand_steps_m (12-11, step 3 d3): rise holding the box through these pelvis heights, the held hand targets
        # re-set from the measured wrists after each; one rise 0.50 -> 0.76 was refused at body 0.61 (d2, d3 90000)
        self.stand_steps_m = [float(h) for h in stand_steps_m] if stand_steps_m else None
        # approach_back_m (12-11, step 3 d5 90005): first walk to a point this much farther back on the approach line,
        # then straight in; a diagonal walk to the stance passed 0.25 m from the box centre and a hand knocked it off
        self.approach_back_m, self.lined_up = float(approach_back_m), False
        # open_extra_m (12-11, step 3 d5 90003 / 90006): the open hands this much wider each side above and beside the
        # box; the open left thumb tip pressed the box 12-29 N there and the closing hand flung it off the column
        self.open_extra_m = float(open_extra_m)
        # clear_m (12-11, step 3 d6 90005): approach the box face nearest +x unless its stance or line-up point is
        # closer than this to the table or the shelf (axis-aligned regions); then the next face by the smallest turn.
        # On 90005 the stance in front of the +x face stood 0.12 m from the shelf and the hands and a knee hit it.
        self.clear_m = None if clear_m is None else float(clear_m)
        self.face_turn = None   # chosen face: quarter turns from the face nearest +x, fixed at the first approach

    def approach_yaw(self, box, observation=None):
        """Heading of the low-pick approach, radians: 0, or the yaw of a box face (face_box): the face nearest +x,
        or with ``clear_m`` the first face, by the smallest turn, whose stance and line-up point clear the table and
        the shelf. The face is chosen once; the yaw then follows the box as it turns."""
        if not self.face_box:
            return 0.
        base = face_yaw(box['quat_wxyz'])
        if self.face_turn is None:
            self.face_turn = 0
            if self.clear_m is not None and observation is not None:
                for k in (0, 1, -1, 2):
                    if self.face_clear(base+k*np.pi/2, box, observation):
                        self.face_turn = k
                        break
        return float((base+self.face_turn*np.pi/2+np.pi) % (2*np.pi)-np.pi)

    def face_clear(self, yaw, box, observation):
        u = np.array([np.cos(yaw), np.sin(yaw)])
        b = np.asarray(box['position'][:2], float)
        points = [b-self.low_stance_m*u, b-(self.low_stance_m+self.approach_back_m)*u]
        for name in ('table', 'shelf'):
            region = EXP3.obj(observation, name)
            if not region or 'min' not in region:
                continue
            lo, hi = np.asarray(region['min'][:2], float), np.asarray(region['max'][:2], float)
            for p in points:
                if np.linalg.norm(np.maximum(np.maximum(lo-p, 0.), p-hi)) < self.clear_m:
                    return False
        return True

    def stance_goal(self, box):
        yaw = self.approach_yaw(box)
        return [box['position'][0]-self.low_stance_m*np.cos(yaw), box['position'][1]-self.low_stance_m*np.sin(yaw)]

    def low_waypoints(self, observation):
        box = EXP3.obj(observation, 'box')
        yaw = self.approach_yaw(box)
        if not yaw:
            return waypoints(box['position'], box['quat_wxyz'], observation['robot']['pelvis'][:2], self.grasp)
        # waypoints() assumes the robot faces +x: compute them in a frame turned by the approach yaw, then turn back
        from scipy.spatial.transform import Rotation
        turn = Rotation.from_euler('z', yaw)
        q = box['quat_wxyz']
        box_q = (turn.inv()*Rotation.from_quat([q[1], q[2], q[3], q[0]])).as_quat()
        root = turn.inv().apply(list(observation['robot']['pelvis'][:2])+[0.])
        w = waypoints(turn.inv().apply(box['position']), [box_q[3], *box_q[:3]], root[:2], self.grasp)
        for key in ('via', 'pre', 'squeeze', 'lift'):
            w[key] = turn.apply(np.asarray(w[key], float))
        for key in ('rotation', 'via_rotation'):
            w[key] = np.stack([turn.as_matrix()@r for r in w[key]])
        return w

    def both(self, key, rotation_key='rotation'):
        def command(observation, duration):
            w = self.low_waypoints(observation)
            points = np.asarray(w['pre' if key == 'over' else key], float).copy()
            if key == 'over':   # above the 'pre' pose, as P&PBox's reference comes down beside the box
                points[:, 2] += self.over_m
            if key in ('over', 'pre') and self.open_extra_m:
                out = (points[0]-points[1])*[1, 1, 0]
                out /= max(np.linalg.norm(out), 1e-9)
                points[0] += self.open_extra_m*out
                points[1] -= self.open_extra_m*out
            return {'type': 'hand_pose', 'duration_s': float(duration),
                    'hands': {s: EXP3.pose(s, points[i], w[rotation_key][i]) for i, s in enumerate(('left', 'right'))}}
        return command

    def stand_up(self):
        if not self.stand_steps_m:
            return [{'type': 'pelvis_height', 'height_m': self.stand_height_m}]
        out = []
        for h in self.stand_steps_m:
            out += [{'type': 'pelvis_height', 'height_m': h}, lambda o: self.held_move(o, 0., 0.8)]
        return out[:-1]

    def tuck(self, observation):
        """The held box toward the body (``tuck_m``, never closer than 0.15 m ahead of the pelvis), as P&PBox's tuck."""
        if not self.tuck_m:
            return None
        wrists = observation['robot']['wrists']
        left, right = (np.asarray(wrists[s]['position'], float) for s in ('left', 'right'))
        yaw = EXP3.heading(observation)
        ahead = np.array([np.cos(yaw), np.sin(yaw), 0.])
        forward = float(np.dot((left+right)[:2]/2-np.asarray(observation['robot']['pelvis'][:2]), ahead[:2]))
        back = float(np.clip(forward-.15, 0., self.tuck_m))
        move = self.held_move(observation, 0., 1.2)
        for side in ('left', 'right'):
            move['hands'][side]['position'] = (np.asarray(move['hands'][side]['position'])-ahead*back).tolist()
        return move

    def plan_box(self, observation):
        if self.stage == 'stop':
            self.queue = []
            return
        box = EXP3.obj(observation, 'box')
        if self.stage in ('start', 'approach'):
            if self.stage == 'start':
                self.stage, self.tries = 'approach', 0
            self.approach_yaw(box, observation)   # chooses the face at the first approach
            goal = self.stance_goal(box)
            if self.approach_back_m and not self.lined_up:
                yaw = self.approach_yaw(box)
                line = [goal[0]-self.approach_back_m*np.cos(yaw), goal[1]-self.approach_back_m*np.sin(yaw)]
                step = self.face(observation, float(np.degrees(yaw))) or self.walk_to(observation, line, .10)
                if step and self.tries < 3:
                    self.tries += 1
                    self.queue = [step]
                    return
                self.lined_up, self.tries = True, 0
            step = self.face(observation, float(np.degrees(self.approach_yaw(box)))) or self.walk_to(observation, goal, self.stance_tol_m)
            if step and self.tries < self.approach_tries:
                self.tries += 1
                self.queue = [step]
                return
            posture = [{'type': 'pelvis_height', 'height_m': self.squat_height_m}]
            if self.lean_deg > 0:
                lean = {'type': 'torso_pitch', 'pitch_deg': self.lean_deg}
                posture = posture+[lean] if self.posture_order == 'squat_first' else [lean]+posture
            self.queue = posture+[
                lambda o: self.both('over')(o, self.grasp['advance_s']),
                lambda o: self.both('pre')(o, 1.0),
                {'type': 'hand', 'left': 'close', 'right': 'close'},
                lambda o: self.both('squeeze')(o, self.grasp['squeeze_s']),
                lambda o: self.held_move(o, self.low_lift_m, 1.2)]+(
                [{'type': 'torso_pitch', 'pitch_deg': 0.}] if self.lean_deg > 0 else [])+[
                *self.stand_up(),
                self.tuck,
                {'type': 'walk', 'forward_m': -0.35, 'left_m': 0.0}]
            if self.stop_after == 'hold':
                self.queue = self.queue[:-2]+[{'type': 'hand', 'left': 'close', 'right': 'close'}]*3
                self.stage = 'stop'
                return
            self.stage = 'grasp'
            return
        super().plan_box(observation)


class SquatAtStance(LowPickScript):
    """Step 2's knee check (coordinator, 12-11): walk to the low-pick stance exactly as ``LowPickScript`` does, squat to
    ``squat_height_m`` and hold ``hold_s``, stand back up to ``stand_height_m`` and hold ``hold_s``, done. The hands
    never reach and never close; the readings are what else touches the stand or the box, and whether the box moves."""

    def __init__(self, task, hold_s=2.4, **options):
        super().__init__(task, **options)
        self.holds = max(1, int(round(float(hold_s)/.6)))   # each hand command holds the body 0.6 s

    def plan_box(self, observation):
        if self.stage == 'stop':
            self.queue = []
            return
        box = EXP3.obj(observation, 'box')
        if self.stage == 'start':
            self.stage, self.tries = 'approach', 0
        goal = self.stance_goal(box)
        step = self.face(observation, float(np.degrees(self.approach_yaw(box)))) or self.walk_to(observation, goal, self.stance_tol_m)
        if step and self.tries < self.approach_tries:
            self.tries += 1
            self.queue = [step]
            return
        self.queue = ([{'type': 'pelvis_height', 'height_m': self.squat_height_m}]+[dict(HOLD)]*self.holds+
                      [{'type': 'pelvis_height', 'height_m': self.stand_height_m}]+[dict(HOLD)]*self.holds)
        self.stage = 'stop'
