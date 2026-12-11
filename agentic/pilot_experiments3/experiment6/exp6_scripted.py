"""Experiment 6 (third pilot batch): the scripted reference for DoubleDesk, the hammer into the basket.

A new command source beside experiment 3's (``exp3_scripted.TaskScript`` is not changed). It reuses what carries
over from the P&PBox reference (``scripted_hitch_main2``): walking with the measured-root rule, facing a table
side by side, carrying turns of at most 45 degrees, carrying walks of at most 0.9 m (halved when HITCH refuses), a
refused reach ends the script instead of closing a hand on nothing, and after the release the hand goes up and
off before the robot steps back. What does not carry over is the grasp: DoubleDesk's object is a 0.35 kg hammer
taken with the right hand alone, so the hand pose and its route come from the first batch's hammer grasp
(experiment 1b, ``kimodo_vla/oracle/hammer_policy.grasp_pose`` and ``agentic/configs/hammer-grasp.json``: palm down,
fingers across the handle pitched 40 degrees down, from 8 cm above straight down, closed to 0.6 of Arena's fist by
the commander's ``close_amount``), and the stance rule of that grasp (the wrist 0.25 m ahead of the pelvis, never
nearer the table edge than 0.19 m, then 5 cm back). The place step is new: the held hammer goes over the basket's
centre, its centre of mass ``release_above_m`` above the basket's rim, and the hand opens there.

Every position comes from the ground-truth observation (``agentic/arena/command_loop.py``, task ``dd_basket``:
``hammer``, ``hammer_table``, ``basket``, ``basket_table``, ``basket_goal``). ``next(observation)`` returns one
command dict, or None when the script is done.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]/'pilot_experiments2'/'experiment3'))
from exp3_scripted import from_robot, nearest_face, obj, pose, to_robot, wrap  # noqa: E402
from kimodo_vla.oracle.hammer_policy import grasp_pose  # noqa: E402

HAMMER_CONFIG = HERE.parents[1]/'configs'/'hammer-grasp.json'


def heading_matrix(yaw_deg):
    f = np.radians(yaw_deg)
    c, s = np.cos(f), np.sin(f)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def facing_yaw(region, point):
    """World yaw (degrees) of a robot at ``point`` facing the side of an axis-aligned region nearest to it."""
    normal, _, _ = nearest_face(region, point)
    return float(np.degrees(np.arctan2(-normal[1], -normal[0])))


def near_edge(region, yaw_deg):
    """The forward coordinate (along a robot facing ``yaw_deg``) of the region's side nearest that robot."""
    forward = heading_matrix(yaw_deg)[:2, 0]
    corners = np.array([[x, y] for x in (region['min'][0], region['max'][0]) for y in (region['min'][1], region['max'][1])])
    return float(np.min(corners@forward))


class DeskScript:
    """The fixed rule for DoubleDesk (``task`` 'dd_basket')."""

    def __init__(self, task='dd_basket', stop_after=None, lateral_m=-.20, stance_extra_m=.05, stance_closer_m=0.,
                 min_clearance_m=None, via_up_m=.05, lift_m=None, back_off_m=.30, carry_turn_max_deg=45.,
                 carry_walk_max_m=.9, basket_clearance_m=.19, release_above_m=.06, hand_s=1.2, close_hold_s=.5,
                 carry_clear_m=.05, carry_raise_max_m=.30, hold_after_release_s=6., carry_tolerance_m=.09,
                 basket_margin_m=.12, release_inside_m=.06, closer_min_m=.08, table_min_m=.12):
        """``stop_after`` (staged development runs): 'lift' ends after lifting and holding the hammer 2 s, 'carry' once
        it is over the basket; None runs the whole task.

        ``lateral_m``: where the robot stands along the hammer table's edge, the grip point this far to its left
        (negative: right; the first batch's region was -0.10 to -0.30 m, the middle -0.20). ``stance_extra_m`` /
        ``stance_closer_m``: the first batch's stance rule plus this much further back / closer (its region used 0.05
        back; HITCH judged the P&PBox stance 4-20 cm too far, experiment 3 stood 0.08 m closer). ``min_clearance_m``:
        never nearer the table edge than this (default: the first batch's 0.19 m). ``basket_clearance_m``: at the
        basket table, the pelvis at least this far from its edge; the hand moves the hammer over the basket from there.
        ``carry_clear_m``: before carrying, the held hammer is raised (at most ``carry_raise_max_m``) until its lowest
        point is this far above the basket's top (development 2026-12-11: carried at the lift height, the hammer hit
        the basket's near wall, which juts past the table edge, and threw the robot, 93001). ``hold_after_release_s``:
        after opening and taking the hand off, the robot stands this long (repeated open commands, 0.6 s each) so the
        state 5 s after release is in the log. ``carry_tolerance_m``: the walk to the basket table counts as arrived
        within this distance (above the planner's own 8 cm, under which a walk is not carried out; 93009 asked for six
        5 cm walks that never moved). ``basket_margin_m``: the hammer's centre of mass goes to the point inside the
        basket (as turned, ``oriented``), this far in from its walls, nearest to where the hammer is, not to the
        basket's centre (93009: the centre was out of the arm's reach from 0.19 m off the table edge).
        ``release_inside_m``: before opening, the hammer's centre of mass must be at least this far inside the turned
        basket's walls; if not, the robot walks once toward the drop point by the shortfall (at least
        ``closer_min_m``, the planner's smallest walk; the pelvis never nearer the table edge than ``table_min_m``) and
        the hammer goes over the drop point again (development 2026-12-11, d3 93009: stopped 0.30 m off the edge, the
        arm fell 12 cm short and the hammer, 1 cm outside the near wall, tipped onto the floor; the other releases in
        d3 were 10-15 cm inside)."""
        if task != 'dd_basket' or stop_after not in (None, 'lift', 'carry'):
            raise ValueError((task, stop_after))
        self.stop_after = stop_after
        config = json.loads(HAMMER_CONFIG.read_text())
        self.grip, self.stand = config['policy'], config['stand']
        self.lateral_m, self.stance_extra_m, self.stance_closer_m = float(lateral_m), float(stance_extra_m), float(stance_closer_m)
        self.min_clearance_m = float(self.stand['stance_clearance_m'] if min_clearance_m is None else min_clearance_m)
        self.via_up_m = float(via_up_m)
        self.lift_m = float(self.grip['lift_m'] if lift_m is None else lift_m)
        self.back_off_m, self.carry_turn_max_deg, self.carry_walk_max_m = float(back_off_m), float(carry_turn_max_deg), float(carry_walk_max_m)
        self.basket_clearance_m, self.release_above_m = float(basket_clearance_m), float(release_above_m)
        self.hand_s, self.close_hold_s = float(hand_s), float(close_hold_s)
        self.carry_clear_m, self.carry_raise_max_m = float(carry_clear_m), float(carry_raise_max_m)
        self.hold_after_release_s = float(hold_after_release_s)
        self.carry_tolerance_m, self.basket_margin_m = float(carry_tolerance_m), float(basket_margin_m)
        self.release_inside_m, self.closer_min_m, self.table_min_m = float(release_inside_m), float(closer_min_m), float(table_min_m)
        self.stepped_closer = False
        self.queue, self.stage, self.tries = [], 'start', 0
        self.carry_walk_m = self.carry_walk_max_m

    # ---- helpers ------------------------------------------------------------------------
    def walk_to(self, observation, goal_xy, tolerance=.06, max_m=2.0):
        d = to_robot(observation, goal_xy)
        if np.linalg.norm(d) <= tolerance:
            return None
        scale = min(1., max_m/np.linalg.norm(d))
        return {'type': 'walk', 'forward_m': float(d[0]*scale), 'left_m': float(d[1]*scale)}

    def face(self, observation, yaw_deg, tolerance=4., max_deg=None):
        turn = wrap(yaw_deg-observation['robot']['heading_deg'])
        if abs(turn) <= tolerance:
            return None
        if max_deg:
            turn = float(np.clip(turn, -max_deg, max_deg))
        return {'type': 'turn', 'left_deg': float(turn)}

    def grasp(self, observation, yaw_deg):
        """The first batch's right-hand route over the handle (``grasp_pose``), with the robot facing ``yaw_deg``."""
        hammer = obj(observation, 'hammer')
        return grasp_pose(hammer['link_position'], hammer['quat_wxyz'], heading_matrix(yaw_deg), self.grip)

    def stance(self, observation, yaw_deg):
        """Where the pelvis stands for the grasp: the first batch's rule (``hammer_layout.place``) with the robot's
        place along the edge chosen so the grip point is ``lateral_m`` to its left."""
        table = obj(observation, 'hammer_table')
        g = self.grasp(observation, yaw_deg)
        heading = heading_matrix(yaw_deg)
        forward, left = heading[:2, 0], heading[:2, 1]
        edge = near_edge(table, yaw_deg)
        wrist_ahead = float(g['grip'][:2]@forward)-edge
        root_ahead = min(wrist_ahead-self.stand['stance_reach_m'], -self.min_clearance_m)-self.stance_extra_m+self.stance_closer_m
        root_ahead = min(root_ahead, -self.min_clearance_m)    # closer, but never nearer the edge than min_clearance_m
        across = float(g['grip_point'][:2]@left)-self.lateral_m
        return (edge+root_ahead)*forward+across*left

    def right(self, position, rotation, duration=None):
        return {'type': 'hand_pose', 'duration_s': float(duration or self.hand_s),
                'hands': {'right': pose('right', position, rotation)}}

    # ---- the rule -----------------------------------------------------------------------
    def next(self, observation):
        last = observation.get('last_command') or {}
        if last.get('status') == 'planner_refused' and last.get('command', {}).get('type') == 'hand_pose':
            self.stage, self.queue = 'stop', []   # a reach the planner cannot carry out: stop, never close on nothing
            return None
        if not self.queue:
            self.plan(observation)
        while self.queue:
            item = self.queue.pop(0)
            item = item(observation) if callable(item) else item
            if item is not None:
                return item
            if not self.queue:
                self.plan(observation)
        return None

    def plan(self, observation):
        pelvis = observation['robot']['pelvis'][:2]
        if self.stage == 'stop':
            self.queue = []
            return
        if self.stage == 'start':
            self.table_yaw = facing_yaw(obj(observation, 'hammer_table'), pelvis)
            self.stage, self.tries = 'approach', 0
        if self.stage == 'approach':
            step = self.face(observation, self.table_yaw) or self.walk_to(observation, self.stance(observation, self.table_yaw))
            if step and self.tries < 6:
                self.tries += 1
                self.queue = [step]
                return
            self.stage = 'lifted'
            # the measured heading, not the planned one: the hand's route is laid out for the body as it stands
            g = self.grasp(observation, observation['robot']['heading_deg'])
            table = obj(observation, 'hammer_table')
            heading = heading_matrix(observation['robot']['heading_deg'])
            via = np.asarray(g['pre'], float).copy()
            # first over the table's near edge at the approach height, then over the grip point (experiment 1b's
            # route: from the side up over the edge, across, straight down)
            ahead = float(via[:2]@heading[:2, 0])-near_edge(table, observation['robot']['heading_deg'])
            via[:2] -= max(0., ahead)*heading[:2, 0]
            via[2] += self.via_up_m
            self.queue = [
                {'type': 'hand', 'right': 'open'},
                self.right(via, g['rotation']),
                self.right(g['pre'], g['rotation']),
                self.right(g['grip'], g['rotation']),
                {'type': 'hand', 'right': 'close'},
                self.right(g['grip'], g['rotation'], max(.5, self.close_hold_s)),
                self.right(np.asarray(g['grip'])+[0, 0, self.lift_m], g['rotation'], 1.5)]
            if self.stop_after == 'lift':
                self.queue.append(self.right(np.asarray(g['grip'])+[0, 0, self.lift_m], g['rotation'], 2.0))
                self.stage = 'stop'
                return
            self.queue += [{'type': 'walk', 'forward_m': -self.back_off_m, 'left_m': 0.}, self.raise_for_carry]
            return
        if self.stage == 'lifted':
            self.place_yaw = facing_yaw(obj(observation, 'basket_table'), pelvis)
            self.stage, self.tries = 'carry', 0
        if self.stage == 'carry':
            step = self.face(observation, self.place_yaw, 6., self.carry_turn_max_deg)
            if step is None:
                hammer = obj(observation, 'hammer')
                basket, table = obj(observation, 'basket'), obj(observation, 'basket_table')
                hold = to_robot(observation, hammer['position'][:2])          # hammer centre in the robot's frame
                heading = heading_matrix(self.place_yaw)
                forward, left = heading[:2, 0], heading[:2, 1]
                centre = np.asarray(basket['center'][:2], float)
                stand = centre-hold[0]*forward-hold[1]*left
                closest = near_edge(table, self.place_yaw)-self.basket_clearance_m
                if float(stand@forward) > closest:                            # the table edge first
                    stand = stand+(closest-float(stand@forward))*forward
                if last_refused_walk(observation):
                    self.carry_walk_m = max(.3, self.carry_walk_m/2)
                step = self.walk_to(observation, stand, self.carry_tolerance_m, max_m=self.carry_walk_m)
            if step and self.tries < 12:
                self.tries += 1
                self.queue = [step]
                return
            if self.stop_after == 'carry':
                self.stage, self.queue = 'stop', []
                return
            self.stage = 'placed'
            hold = [{'type': 'hand', 'right': 'open'}]*int(np.ceil(self.hold_after_release_s/.6))
            self.queue = [self.over_basket, self.step_closer, self.over_basket_again, {'type': 'hand', 'right': 'open'}, self.hand_off, *hold,
                          {'type': 'walk', 'forward_m': -self.back_off_m, 'left_m': 0.}]
            return
        self.queue = []

    def raise_for_carry(self, observation):
        """The held hammer up until its lowest point (its box from the observed size and orientation around its centre
        of mass) is ``carry_clear_m`` above the basket's top; None when it already is. The wrist keeps its measured
        orientation."""
        hammer, basket = obj(observation, 'hammer'), obj(observation, 'basket')
        w, x, y, z = hammer['quat_wxyz']
        down = np.abs([2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)])@np.asarray(hammer['size'], float)/2   # half height
        lowest = float(hammer['position'][2])-down
        need = float(basket['max'][2])+self.carry_clear_m-lowest
        if need <= .01:
            return None
        wrist = observation['robot']['wrists']['right']
        return {'type': 'hand_pose', 'duration_s': 1.5, 'hands': {'right': {
            'position': (np.asarray(wrist['position'], float)+[0, 0, min(need, self.carry_raise_max_m)]).tolist()}}}

    @staticmethod
    def basket_frame(observation):
        """The basket's centre on the floor plane, its axes (rows: the basket's x, y) and half sizes; from its turned
        box (``oriented``), else its axis-aligned box."""
        basket = obj(observation, 'basket')
        box = basket.get('oriented') or {'center': basket['center'], 'yaw_deg': 0., 'size': basket['size']}
        c, yaw = np.asarray(box['center'][:2], float), np.radians(box['yaw_deg'])
        axes = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])
        return c, axes, np.asarray(box['size'][:2], float)/2

    def drop_point(self, observation):
        """Where the hammer's centre of mass goes on the floor plane: the point of the turned basket shrunk by
        ``basket_margin_m`` nearest to the hammer (the basket's centre when the basket's turned box is missing)."""
        hammer, basket = obj(observation, 'hammer'), obj(observation, 'basket')
        if not basket.get('oriented'):
            return np.asarray(basket['center'][:2], float)
        c, axes, half = self.basket_frame(observation)
        half = np.maximum(0., half-self.basket_margin_m)
        local = np.clip(axes@(np.asarray(hammer['position'][:2], float)-c), -half, half)
        return c+axes.T@local

    def step_closer(self, observation):
        """Before opening (see ``release_inside_m``): None when the hammer's centre of mass is far enough inside the
        basket's walls, or after one such walk; otherwise a walk toward the drop point by the shortfall."""
        if self.stepped_closer:
            return None
        hammer = np.asarray(obj(observation, 'hammer')['position'][:2], float)
        c, axes, half = self.basket_frame(observation)
        if np.all(half-np.abs(axes@(hammer-c)) >= self.release_inside_m):
            return None
        d = to_robot(observation, np.asarray(observation['robot']['pelvis'][:2], float)+self.drop_point(observation)-hammer)
        length = float(np.linalg.norm(d))
        if length < 1e-6:
            return None
        d = d*max(1., self.closer_min_m/length)
        heading = heading_matrix(observation['robot']['heading_deg'])
        room = near_edge(obj(observation, 'basket_table'), observation['robot']['heading_deg']) \
            - float(np.asarray(observation['robot']['pelvis'][:2], float)@heading[:2, 0])-self.table_min_m
        d[0] = min(d[0], max(0., room))
        if np.linalg.norm(d) < self.closer_min_m-1e-9:
            return None
        self.stepped_closer = True
        return {'type': 'walk', 'forward_m': float(d[0]), 'left_m': float(d[1])}

    def over_basket_again(self, observation):
        """After a walk from ``step_closer``: the hammer over the drop point again; otherwise None."""
        return self.over_basket(observation) if self.stepped_closer else None

    def over_basket(self, observation):
        """The held hammer's centre of mass to the drop point, ``release_above_m`` above the basket's rim: the wrist
        moves by the hammer's remaining offset, keeping its measured orientation."""
        hammer, basket = obj(observation, 'hammer'), obj(observation, 'basket')
        goal = np.r_[self.drop_point(observation), float(basket['max'][2])+self.release_above_m]
        delta = goal-np.asarray(hammer['position'], float)
        wrist = observation['robot']['wrists']['right']
        return {'type': 'hand_pose', 'duration_s': 2.0, 'hands': {'right': {
            'position': (np.asarray(wrist['position'], float)+delta).tolist(), 'palm': wrist['palm'], 'fingers': wrist['fingers']}}}

    def hand_off(self, observation):
        """After opening: the right hand 10 cm up and 10 cm back toward the body, then the robot steps back."""
        wrist = observation['robot']['wrists']['right']
        back = -heading_matrix(observation['robot']['heading_deg'])[:, 0]*.10
        return {'type': 'hand_pose', 'duration_s': 1.0, 'hands': {'right': {
            'position': (np.asarray(wrist['position'], float)+back+[0, 0, .10]).tolist()}}}


def last_refused_walk(observation):
    last = observation.get('last_command') or {}
    return last.get('status') == 'planner_refused' and last.get('command', {}).get('type') == 'walk'


class LookScript:
    """Step 1: stand, record the scene, one 0.3 m walk, a turn toward the hammer table and back, close the right hand
    (to 0.6 of the fist with ``close_amount``) and open it; nothing is grasped."""

    def __init__(self, task='dd_basket'):
        self.step = 0

    def next(self, observation):
        k, self.step = self.step, self.step+1
        if k == 0:
            return {'type': 'walk', 'forward_m': 0.3, 'left_m': 0.0}
        if k == 1:
            return {'type': 'turn', 'left_deg': -90}
        if k == 2:
            return {'type': 'turn', 'left_deg': 90}
        if k == 3:
            return {'type': 'hand', 'right': 'close'}
        if k == 4:
            return {'type': 'hand', 'right': 'open'}
        return None
