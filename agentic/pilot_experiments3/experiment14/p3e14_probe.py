"""Batch 3, experiment 14, cell 1c: scripted probes of the body, no model anywhere (README '探测来源格：怎么量').

One probe episode = the scripted reference of experiment 3 (``scripted_hitch_main2``, built exactly as experiment 3
builds it and stopped after it has lifted the box and held it 2 s: its own ``stop_after='hold'``), then a fixed list of
commands issued by this file. Development layouts only, never 90003-90010 and never an evaluation episode.

``mode`` (the commander's entry in p3e14_probe_harness.json):

- ``press``: the reference's fists are commanded to ``half_width_m`` from the box's centre line when they squeeze the
  box and while they lift it (the reference: 0.130 m; the fist surface touches the box at box_half_m + fist_offset_m
  = 0.155 m, so the commanded press is 0.155 - half_width_m). The replacement of the two wrist targets is experiment
  3-9's (``p3e9_press.pressed``, PR #35, not merged into this branch; the same lines are repeated here). After the
  hold: the box is lowered back onto the table with the reference's own ``held_move``, held 1 s, the hands are opened,
  then the open hands go outward 1 cm at a time (``out_steps`` times).
- ``carry``: the reference's own widths. After the hold: its own step back from the table (0.35 m), then for every
  cell of ``cells`` ([forward of the pelvis m, above the pelvis m] of the point midway between the wrists) the held
  box is moved there (steps of at most ``move_step_m``, the reference's inward squeeze kept) and four commands are
  tried: walk back ``walk_m``, walk forward ``walk_m``, turn left ``turn_deg``, turn right ``turn_deg``. The episode
  ends when the box is no longer held.

Every record carries ``probe`` ({'stage', 'label', ...}); the reading is p3e14_probe_read.py. Records of this file's
own commands are ``budget_exempt`` as the reference's are in experiment 4's ladder.
"""
import json
from pathlib import Path

import numpy as np

from kimodo_vla.agent.commands import CommandError, validate

TOUCH_HW = .155      # box_half_m + fist_offset_m of the reference's grasp configuration
ORIGINAL_HW = .130   # ... - squeeze_m
SIDES = ('left', 'right')


def pressed(original, widths):
    """Experiment 3-9's replacement of the reference's ``waypoints``: the squeeze and lift wrists ``widths()`` =
    (squeeze_hw, lift_hw) from the centre line; at the original width the targets are untouched."""
    def waypoints(box_pos, box_quat, root_xy, cfg):
        w = original(box_pos, box_quat, root_xy, cfg)
        base = float(cfg['box_half_m'])+float(cfg['fist_offset_m'])-float(cfg['squeeze_m'])
        for key, hw in zip(('squeeze', 'lift'), widths()):
            out = float(hw)-base
            if abs(out) < 1e-12:
                continue
            targets = np.array(w[key], dtype=float)
            targets[0, 1] += out     # left wrist (+y side) further out (in, if out < 0)
            targets[1, 1] -= out     # right wrist
            w[key] = targets
        return w
    waypoints.p3e14_original = original
    return waypoints


def obj(observation, name):
    return next((o for o in observation['objects'] if o['name'] == name), None)


def wrists(observation):
    return [np.asarray(observation['robot']['wrists'][s]['position'], float) for s in SIDES]


def refused(observation):
    return (observation.get('last_command') or {}).get('status') == 'planner_refused'


class Probe:
    needs_image = False

    def __init__(self, reference, spec):
        self.ref, self.script, self.limits = reference, reference.script, reference.limits
        self.mode = spec['mode']
        if self.mode not in ('press', 'carry'):
            raise ValueError(self.mode)
        if self.script.task != 'pp_box':
            raise ValueError('Built for P&PBox only')
        self.script.stop_after = 'hold'
        g = self.script.grasp
        if abs(g['box_half_m']+g['fist_offset_m']-TOUCH_HW) > 1e-12 or abs(TOUCH_HW-g['squeeze_m']-ORIGINAL_HW) > 1e-12:
            raise ValueError('The reference grasp is not the one this probe was written for')
        self.half_width = float(spec.get('half_width_m', ORIGINAL_HW))
        if not .10 <= self.half_width <= TOUCH_HW:
            raise ValueError('half_width_m outside 0.10 .. 0.155')
        if self.mode == 'carry' and self.half_width != ORIGINAL_HW:
            raise ValueError('the carry probe keeps the reference widths')
        self.out_steps, self.out_step_m = int(spec.get('out_steps', 12)), float(spec.get('out_step_m', .01))
        self.cells = [tuple(map(float, c)) for c in spec.get('cells', [])]
        self.move_step_m, self.walk_m, self.turn_deg = (float(spec.get(k, v)) for k, v in (
            ('move_step_m', .12), ('walk_m', .20), ('turn_deg', 20.)))
        g_ = self.script.plan_box.__func__.__globals__
        original = getattr(g_['waypoints'], 'p3e14_original', g_['waypoints'])
        g_['waypoints'] = pressed(original, lambda: (self.half_width, self.half_width))
        self.stage, self.steps, self.rest_z, self.loop = 'reference', None, None, None

    def bind(self, loop):
        self.loop = loop
        folder = Path(loop.run)/'loop'
        folder.mkdir(parents=True, exist_ok=True)
        (folder/'p3e14_probe.json').write_text(json.dumps({
            'mode': self.mode, 'half_width_m': self.half_width, 'touch_hw_m': TOUCH_HW, 'original_hw_m': ORIGINAL_HW,
            'commanded_press_m': TOUCH_HW-self.half_width, 'out_steps': self.out_steps, 'out_step_m': self.out_step_m,
            'cells': self.cells, 'move_step_m': self.move_step_m, 'walk_m': self.walk_m, 'turn_deg': self.turn_deg,
            'held_move_inward_m': self.script.grasp['squeeze_m']+self.script.hold_extra_m}, indent=1))
        if hasattr(self.ref, 'bind'):
            self.ref.bind(loop)

    # ---- state ------------------------------------------------------------------------------------
    def held(self, observation):
        box = obj(observation, 'box')
        left, right = wrists(observation)
        closed = all(observation['robot']['hands'][s] != 'open' for s in SIDES)
        return bool(closed and box['position'][2] > self.rest_z+.03
                    and np.linalg.norm((left+right)/2-np.asarray(box['position'], float)) < .29)

    def frame(self, observation):
        yaw = np.radians(observation['robot']['heading_deg'])
        return np.array([np.cos(yaw), np.sin(yaw), 0.]), np.asarray(observation['robot']['pelvis'], float)

    def offset(self, observation):
        """[forward of the pelvis, above the pelvis] of the point midway between the wrists."""
        ahead, pelvis = self.frame(observation)
        left, right = wrists(observation)
        d = (left+right)/2-pelvis
        return float(d @ ahead), float(d[2])

    # ---- this file's commands ---------------------------------------------------------------------
    def held_shift(self, observation, delta, duration_s):
        """The reference's ``held_move`` (measured wrists, its inward squeeze kept) with a shift in all three axes."""
        command = self.script.held_move(observation, 0., duration_s)
        for s in SIDES:
            command['hands'][s]['position'] = (np.asarray(command['hands'][s]['position'])+delta).tolist()
        return command

    def outward(self, observation):
        left, right = wrists(observation)
        out = (left-right)*[1, 1, 0]
        out /= max(np.linalg.norm(out), 1e-9)
        return {'type': 'hand_pose', 'duration_s': .6,
                'hands': {'left': {'position': (left+self.out_step_m*out).tolist()},
                          'right': {'position': (right-self.out_step_m*out).tolist()}}}

    def press_steps(self, o):
        down = self.rest_z-obj(o, 'box')['position'][2]
        o = yield {'label': 'lower', 'dz_m': down}, self.script.held_move(o, down, max(1.5, abs(down)/.1))
        o = yield {'label': 'rest'}, self.script.held_move(o, 0., 1.0)
        o = yield {'label': 'open'}, {'type': 'hand', 'left': 'open', 'right': 'open'}
        for i in range(self.out_steps):
            o = yield {'label': 'out', 'step': i+1}, self.outward(o)

    def carry_steps(self, o):
        o = yield {'label': 'step_back'}, {'type': 'walk', 'forward_m': -.35, 'left_m': 0.}
        for cell in self.cells:
            for k in range(4):
                if not self.held(o):
                    return
                ahead, _ = self.frame(o)
                f, h = self.offset(o)
                delta = (cell[0]-f)*ahead+[0, 0, cell[1]-h]
                if np.linalg.norm(delta) < .02 or (k and refused(o)):
                    break
                delta *= min(1., self.move_step_m/np.linalg.norm(delta))
                o = yield {'label': 'move', 'cell': cell, 'try': k+1}, self.held_shift(o, delta, 1.2)
            for label, command in (('walk_back', {'type': 'walk', 'forward_m': -self.walk_m, 'left_m': 0.}),
                                   ('walk_forward', {'type': 'walk', 'forward_m': self.walk_m, 'left_m': 0.}),
                                   ('turn_left', {'type': 'turn', 'left_deg': self.turn_deg}),
                                   ('turn_right', {'type': 'turn', 'left_deg': -self.turn_deg})):
                if not self.held(o):
                    return
                f, h = self.offset(o)
                o = yield {'label': label, 'cell': cell, 'forward_m': f, 'above_m': h}, command

    # ---- records ----------------------------------------------------------------------------------
    def next(self, observation, image=None, error=None):
        if self.rest_z is None:
            self.rest_z = float(obj(observation, 'box')['position'][2])
        if self.stage == 'reference':
            record = self.ref.next(observation, image, error)
            if (record.get('command') or {}).get('type') != 'done':
                record['probe'] = {'stage': 'reference'}
                return record
            if not self.held(observation):
                record['probe'] = {'stage': 'end', 'note': 'the reference did not end holding the lifted box'}
                return record
            self.stage = 'probe'
            self.steps = (self.press_steps if self.mode == 'press' else self.carry_steps)(observation)
            first = True
        else:
            first = False
        record = {'source': 'probe', 'raw': None, 'command': None, 'error': None, 'budget_exempt': True}
        try:
            note, raw = next(self.steps) if first else self.steps.send(observation)
        except StopIteration:
            record.update(command={'type': 'done', 'reason': 'probe finished'},
                          probe={'stage': 'end', 'held': self.held(observation)})
            return record
        record.update(raw=raw, probe={'stage': 'probe', **note})
        try:
            record['command'] = validate(raw, self.limits, observation['robot']['pelvis'])
        except CommandError as exc:
            record['error'] = str(exc)
        return record


def make_commander(spec, config, make, task):
    """Built by serve_oracle.py for a commander of kind 'ladder' (the hook through which a module builds its commander
    from another one and is handed the loop on bind)."""
    if task != 'pp_box':
        raise ValueError('Built for P&PBox only')
    return Probe(make(config['commanders'][spec['reference']]), spec)
