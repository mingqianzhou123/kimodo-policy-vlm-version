"""Scripted commanders of experiment 7 (third pilot batch): the low box.

``SquatProbe`` (step 1): in place, no box: lower the pelvis, lean, and reach for an imaginary box ever lower.
``StandStill`` (step 2's scene check): open hands for a while, then done; nothing moves the robot.
Every command is one of the seven the model may send (kimodo_vla/agent/commands.py).
"""
import json
from pathlib import Path

import numpy as np

from kimodo_vla.agent.commands import wrist_rotation
from kimodo_vla.oracle.grasp_policy import waypoints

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


class SquatProbe:
    """Step 1. ``height_m``: the pelvis_height of this episode. For each lean in ``pitches_deg``: torso_pitch, then the
    open hands go to the ``pre`` pose of the first batch's grasp (beside the box, palms facing) of an imaginary box
    ``ahead_m`` in front of where the pelvis stood at the start, its centre at each of ``box_z_m`` in turn, each reach
    followed by a 0.6 s hold. The ladder stops at the first reach the planner refuses or that leaves a wrist more than
    ``arrival_m`` / ``arrival_deg`` off (the frozen judge's link-3 thresholds); the hands then go back to the first
    rung before the next lean. At the end: lean 0, pelvis ``stand_m``, done."""

    def __init__(self, task=None, height_m=.60, pitches_deg=(0, 15, 30, 45), box_z_m=PROBE_BOX_Z, ahead_m=.45,
                 arrival_m=.05, arrival_deg=20., stand_m=.76):
        self.height_m, self.pitches = float(height_m), [float(p) for p in pitches_deg]
        self.box_z, self.ahead_m = [float(z) for z in box_z_m], float(ahead_m)
        self.arrival_m, self.arrival_deg, self.stand_m = float(arrival_m), float(arrival_deg), float(stand_m)
        self.grasp = json.loads(GRASP_CONFIG.read_text())['policy']
        self.stage, self.pitch_i, self.rung, self.lean = 'start', 0, 0, 0.
        self.targets, self.feet, self.log = None, None, []

    def reach(self, k):
        """The ``pre`` wrists of the imaginary box at rung ``k`` (world frame; the robot faces +x at the start)."""
        centre = [self.feet[0]+self.ahead_m, self.feet[1], self.box_z[k]]
        w = waypoints(centre, [1., 0., 0., 0.], self.feet, self.grasp)
        hands = {}
        for i, side in enumerate(('left', 'right')):
            rotation = np.asarray(w['rotation'][i])
            palm, fingers = (-rotation[:, 1] if side == 'left' else rotation[:, 1]), rotation[:, 0]
            hands[side] = {'position': [float(v) for v in w['pre'][i]], 'palm': palm.tolist(), 'fingers': fingers.tolist()}
        self.targets = hands
        return {'type': 'hand_pose', 'hands': hands, 'duration_s': 1.5}

    def next_lean(self):
        self.pitch_i += 1
        if self.pitch_i < len(self.pitches):
            self.stage = 'lean'
            return self.lean_command(self.pitches[self.pitch_i])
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
            self.feet = [float(v) for v in r['pelvis'][:2]]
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
            if refused:
                self.log.append({'pitch': self.pitches[self.pitch_i], 'rung': self.rung, 'stop': 'planner_refused'})
                return self.raise_hands()
            self.stage = 'hold'
            return dict(HOLD)
        if self.stage == 'hold':
            errors = wrist_errors(observation, self.targets)
            arrived = all(d <= self.arrival_m and a <= self.arrival_deg for d, a in errors.values())
            self.log.append({'pitch': self.pitches[self.pitch_i], 'rung': self.rung, 'arrived': arrived,
                             'errors': {s: list(e) for s, e in errors.items()}})
            if arrived and self.rung+1 < len(self.box_z):
                self.rung += 1
                self.stage = 'reach'
                return self.reach(self.rung)
            return self.raise_hands()
        if self.stage == 'raise':
            return self.next_lean()
        if self.stage == 'unlean':
            return self.stand_up()
        return None

    def raise_hands(self):
        """Hands back to the first rung before the next lean (nothing to do if the ladder stopped there)."""
        self.stage = 'raise'
        if self.rung == 0:
            return self.next_lean()
        return self.reach(0)


class StandStill:
    """Step 2's scene check: the hands stay open (each command holds 0.6 s) for ``hold_s``, then done."""

    def __init__(self, task=None, hold_s=10.):
        self.hold_s, self.start = float(hold_s), None

    def next(self, observation):
        t = float(observation['time_s'])
        self.start = t if self.start is None else self.start
        return dict(HOLD) if t-self.start < self.hold_s else None
