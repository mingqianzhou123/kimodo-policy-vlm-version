"""Experiment 3-11's two low-level switches, both off by default: what the body does while a hand meets an object.
Neither uses where an object is: only the contact forces on the hands. Nothing extra is shown to the commander.

``ContactGuard`` ("stop on contact", the simulator side: ``simple_bridge.py --contact-guard-n``, Arena's
``KVLA_CONTACT_GUARD_N``): while a ``hand_pose`` command runs, an OPEN hand whose contact force with anything but the
robot itself exceeds the threshold stops where it measurably is: its arm's 7 joints in the reference are replaced by
the measured ones of that control step for the rest of the command. The other hand goes on to its target (or stops
the same way). A closed hand is never stopped. The reference the simulator reports back (``reference_joints``) is
the stopped one, so the next command plans from where the arm stopped. Each stop is logged: time, command, hand,
force, how far the wrist still was from its target and how far it had come from where it was at the command's first
control step.

Armed only after 0.2 s clear (the coordinator's rule of 2026-12-13, in two steps): a hand's guard is ARMED only once
that hand has touched nothing but the robot (force below ``TOUCH_N``) for ``rearm_s`` = 0.2 s of consecutive control
steps (``rearm_steps`` = round(0.2 / dt): 10 steps at 50 Hz); any touch, and a hand going from closed to open, disarms
it and restarts the count. Only an armed hand is stopped, so the guard catches a hand that runs into something NEW
during a command, never one already touching or pressing on something when a command starts (also not right after
being stopped, or right after letting go). Consequence: after a stop, a further hand_pose from the commander is not
stopped while that hand still touches: the rule blocks the first run-in, not a commander who insists on pushing.
History: first (905f951, after the carry script failed 5/10 development scenes with the guard on) only the opening
disarmed; then (after the open-loop replays of the evaluation episodes counted 70 of BendPick's 125 stops at the very
first step of a command, 6e74c92, before any closed-loop model episode had a result) every touch. The stop check uses
the armed state from before the step, so the step on which an armed hand first hits something still stops it.
Logged: ``event`` ``disarmed`` (with ``why``: touching / opened) and ``rearmed``; a stop has ``event`` ``stop``.

The force: per link of the hand (the subtree of ``<side>_wrist_yaw_link``), the vector sum of the contact forces from
everything that is not the robot; the norms are summed over the links (Arena's contact sensor gives the same per-link
net force).

Grip hold (the planner side, ``KinematicPlanner`` setting ``grip_hold``; the helpers below): while both hands are
closed and both touch the same non-robot object that can move (``hand_contact``, reported by the simulator: the
box, never a table), the planner keeps the
two wrists pressed together. At the moment a close command ends, if that holds, both wrists move inward along the
line between them by ``grip_hold_inward_m`` each (experiment 3's carrying rule, ``exp3_scripted.held_move``: the
first batch's squeeze 0.025 + hold_extra 0.01). Every hand_pose while it holds is carried out as a translation of both
wrists together: the commanded displacement (each named hand's target minus its measured position, averaged) added
to the inward-pressed measured positions, measured orientations kept. A command that asks for more than that (the
two displacements differ by more than ``REWRITE_SPREAD_M`` or an orientation change of more than
``REWRITE_TURN_DEG``) is still only translated, and logged as rewritten. One hand holding: no effect.
"""
import json
from pathlib import Path

import numpy as np

from kimodo_vla.core.types import G1_JOINT_NAMES

SIDES = ('left', 'right')
ARM_JOINT_NAMES = {side: tuple(f'{side}_{j}_joint' for j in ('shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow',
                                                              'wrist_roll', 'wrist_pitch', 'wrist_yaw'))
                   for side in SIDES}
TOUCH_N = .05             # a hand touches an object at this force or more (the grasp judge's hand_force_n)
REARM_S = .2              # a hand's guard is armed only after this long touching nothing
GRIP_INWARD_M = .035      # exp3_scripted: grasp squeeze_m 0.025 (configs/grasp-loop.json) + hold_extra_m 0.01
REWRITE_SPREAD_M = .02
REWRITE_TURN_DEG = 20.    # only for the log: an orientation asked for this far from the measured one is "a turn"


def arm_index(joint_names, side):
    names = list(joint_names)
    return [names.index(n) for n in ARM_JOINT_NAMES[side]]


class ContactGuard:
    """Stop on contact. ``active`` is the loop's ``command_loop.active`` of the reply a row came from:
    ``{'index', 'type', 'wrist_targets'}`` or None. ``joint_names`` is the order of the joint vectors passed in."""

    def __init__(self, threshold_n, joint_names=G1_JOINT_NAMES, log_path=None, dt=.02, rearm_s=REARM_S):
        self.threshold = float(threshold_n)
        self.index = {side: arm_index(joint_names, side) for side in SIDES}
        self.log_path = Path(log_path) if log_path is not None else None
        self.command, self.frozen, self.events, self.start = None, {}, [], None
        self.rearm_steps = max(1, int(round(rearm_s/dt)))
        self.was_closed = {side: None for side in SIDES}
        self.armed = {side: False for side in SIDES}
        self.clear = {side: 0 for side in SIDES}
        self.arming = []

    def _sync(self, active):
        if active is None or active.get('type') != 'hand_pose':
            self.command, self.frozen, self.start = None, {}, None
            return False
        if active.get('index') != self.command:
            self.command, self.frozen, self.start = active.get('index'), {}, None
        return True

    def _log(self, events):
        if events and self.log_path is not None:
            with self.log_path.open('a') as f:
                for e in events:
                    f.write(json.dumps(e)+'\n')

    def _arming(self, time, closed, forces):
        """Armed after ``rearm_steps`` control steps in a row touching nothing; a touch or an opening disarms."""
        events = []
        for i, side in enumerate(SIDES):
            c = bool(closed[i])
            opened = bool(self.was_closed[side]) and not c
            if forces[i] >= TOUCH_N or opened:
                self.clear[side] = 0
                if self.armed[side]:
                    self.armed[side] = False
                    events.append({'event': 'disarmed', 'time': float(time), 'side': side,
                                   'why': 'opened' if opened else 'touching', 'force_n': float(forces[i])})
            else:
                self.clear[side] += 1
                if not self.armed[side] and self.clear[side] >= self.rearm_steps:
                    self.armed[side] = True
                    events.append({'event': 'rearmed', 'time': float(time), 'side': side, 'steps': self.rearm_steps})
            self.was_closed[side] = c
        self.arming.extend(events)
        self._log(events)

    def apply(self, active, joints):
        """The reference joints of one row, with each stopped arm held where it stopped."""
        if not self._sync(active) or not self.frozen:
            return joints
        joints = np.array(joints, dtype=float, copy=True)
        for side, q in self.frozen.items():
            joints[self.index[side]] = q
        return joints

    def observe(self, time, active, closed, forces, measured_joints, wrists=None):
        """After a control step: stop each open hand of the running hand_pose that presses harder than the
        threshold. Called after every control step, whatever runs (the arming follows the hands throughout).
        Returns the new stops (dicts)."""
        new = self._stops(time, active, closed, forces, measured_joints, wrists) if self._sync(active) else []
        self._arming(time, closed, forces)   # after the check: this step's touch counts from the next step
        return new

    def _stops(self, time, active, closed, forces, measured_joints, wrists):
        if self.start is None and wrists is not None:
            self.start = np.asarray(wrists, dtype=float).copy()
        new = []
        measured_joints = np.asarray(measured_joints, dtype=float)
        targets = active.get('wrist_targets') or {}
        for i, side in enumerate(SIDES):
            if closed[i] or not self.armed[side] or side in self.frozen or not forces[i] > self.threshold:
                continue
            self.frozen[side] = measured_joints[self.index[side]].copy()
            event = {'event': 'stop', 'time': float(time), 'command': active.get('index'), 'side': side,
                     'force_n': float(forces[i]), 'threshold_n': self.threshold}
            if wrists is not None:
                event['wrist'] = np.asarray(wrists[i], dtype=float).tolist()
                if side in targets:
                    event['to_target_m'] = float(np.linalg.norm(np.subtract(targets[side], wrists[i])))
                if self.start is not None:
                    event['from_start_m'] = float(np.linalg.norm(np.subtract(wrists[i], self.start[i])))
            new.append(event)
        self.events.extend(new)
        self._log(new)
        return new

    def held(self, side):
        """The stopped arm's joints by name."""
        names = ARM_JOINT_NAMES[side]
        return dict(zip(names, self.frozen[side]))

    def hold_frames(self, sides, joints_list, joint_names):
        """Hold the arms just stopped in reference frames already decoded (a tracker that reads the reference some
        steps behind and ahead): each joint vector of ``joints_list`` (in ``joint_names`` order) is changed in place."""
        names = list(joint_names)
        for side in sides:
            for name, value in self.held(side).items():
                k = names.index(name)
                for joints in joints_list:
                    joints[k] = value

    @property
    def stopped(self):
        return sorted(self.frozen)


# ---- grip hold (used by the kinematic planner) -----------------------------------------------------------------
def held_object(hand_contact, closed):
    """The object both closed hands touch, or None."""
    if not hand_contact or not all(closed):
        return None
    both = set(hand_contact['left'].get('objects', [])) & set(hand_contact['right'].get('objects', []))
    return sorted(both)[0] if both else None


def inward(left, right):
    """Unit vector from the left wrist to the right one, horizontal (exp3_scripted's held_move)."""
    v = (np.asarray(right, float)-np.asarray(left, float))*[1, 1, 0]
    return v/max(np.linalg.norm(v), 1e-9)


def pressed(wrist_pos, amount):
    """The measured wrist positions [left, right], each moved ``amount`` toward the other."""
    left, right = (np.asarray(w, float) for w in wrist_pos)
    u = inward(left, right)
    return {'left': left+amount*u, 'right': right-amount*u}


def rotation_deg(a, b):
    c = (np.trace(np.asarray(a, float).T @ np.asarray(b, float))-1)/2
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def translate_both(goals, wrist_pos, wrist_rot, amount):
    """A hand_pose's goals ({side: {position, rotation}}) as one translation of both pressed wrists.
    Returns (new goals for both sides, record)."""
    base = pressed(wrist_pos, amount)
    measured = {side: np.asarray(wrist_pos[i], float) for i, side in enumerate(SIDES)}
    shifts = {side: np.asarray(g['position'], float)-measured[side] for side, g in goals.items()}
    shift = np.mean(list(shifts.values()), axis=0)
    turns = {side: rotation_deg(g['rotation'], wrist_rot[SIDES.index(side)]) for side, g in goals.items()}
    spread = float(np.linalg.norm(shifts['left']-shifts['right'])) if len(shifts) == 2 else 0.
    reasons = ([f'displacements differ by {spread:.3f} m'] if spread > REWRITE_SPREAD_M else []) + \
              [f'{side} orientation change {d:.1f} deg' for side, d in turns.items() if d > REWRITE_TURN_DEG]
    new = {side: {'position': (base[side]+shift).tolist(), 'rotation': np.asarray(wrist_rot[i], float).tolist()}
           for i, side in enumerate(SIDES)}
    record = {'shift_m': shift.tolist(), 'shifts_m': {s: v.tolist() for s, v in shifts.items()}, 'spread_m': spread,
              'turn_deg': turns, 'rewritten': bool(reasons), 'reasons': reasons, 'inward_m': amount}
    return new, record


__all__ = ['ContactGuard', 'held_object', 'pressed', 'translate_both', 'inward', 'arm_index', 'TOUCH_N', 'REARM_S',
           'GRIP_INWARD_M', 'ARM_JOINT_NAMES']
