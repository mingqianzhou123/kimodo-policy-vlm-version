"""Third pilot batch, experiment 9: the scripted reference (experiment 3's ``scripted_hitch_main2``, daad190) with a
different press depth when it closes on the box and while it lifts. Rules in experiment9/README.md.

The reference is built exactly as experiment 3 builds it (``make(config['commanders'][reference])``: same file, same
options, read from experiment 3's harness at run time). Only one function of that private copy of the reference's
module is replaced: ``waypoints`` (``kimodo_vla.oracle.grasp_policy``), which the reference calls for the grasp. The
replacement calls the original and moves two of its wrist targets along the line between the jaws (world y, the
robot facing +x when it grasps):

- ``squeeze`` (the closed fists pressed onto the box): each wrist ``squeeze_m - press_m`` further out than the
  original (the original puts each wrist ``box_half_m + fist_offset_m - squeeze_m`` = 0.105 + 0.05 - 0.025 = 0.130 m
  from the box centre: 2.5 cm inside the line where the fists would just touch the box faces);
- ``lift`` (the same, 0.22 m higher) by ``squeeze_m - lift_press_m``; the reference's tuck is computed from ``lift``,
  so it follows.

With ``press_m`` = ``lift_press_m`` = ``squeeze_m`` (0.025) every target is the original's to the last bit. Every other
command is the reference's own: approach, opening, closing, walk back, carry, the carrying moves (``held_move``:
measured wrists plus squeeze_m + hold_extra_m = 3.5 cm inward each, not changed here), placing and release.
"""
import json
from pathlib import Path

import numpy as np


def pressed(original, press_m, lift_press_m):
    """``waypoints`` with the squeeze at ``press_m`` and the lift at ``lift_press_m`` inside the touching line."""
    def waypoints(box_pos, box_quat, root_xy, cfg):
        w = original(box_pos, box_quat, root_xy, cfg)
        for key, press in (('squeeze', press_m), ('lift', lift_press_m)):
            out = float(cfg['squeeze_m'])-float(press)
            if out == 0.:
                continue
            targets = np.array(w[key], dtype=float)
            targets[0, 1] += out     # left wrist (index 0, +y side) further out
            targets[1, 1] -= out     # right wrist (index 1, -y side)
            w[key] = targets
        w['p3e9'] = {'press_m': float(press_m), 'lift_press_m': float(lift_press_m)}
        return w
    waypoints.p3e9_original = original
    return waypoints


def install(script, press_m, lift_press_m):
    """Replace ``waypoints`` in the script's own module (the copy ScriptedCommander.from_file loaded for this
    commander alone)."""
    module = script.plan_box.__func__.__globals__
    original = getattr(module['waypoints'], 'p3e9_original', module['waypoints'])
    module['waypoints'] = pressed(original, press_m, lift_press_m)
    return module['waypoints']


class PressReference:
    """The reference commander with the press depth replaced; writes ``loop/p3e9_press.json`` on bind and adds a
    ``p3e9`` field to each call's record."""
    needs_image = False

    def __init__(self, reference, press_m, lift_press_m):
        self.ref, self.script = reference, reference.script
        self.press_m, self.lift_press_m = float(press_m), float(lift_press_m)
        squeeze_m = float(self.script.grasp['squeeze_m'])
        if not (-.03 <= self.press_m <= .06 and -.03 <= self.lift_press_m <= .06):
            raise ValueError('press depths out of the range this experiment allows')
        self.info = {'press_m': self.press_m, 'lift_press_m': self.lift_press_m, 'reference_squeeze_m': squeeze_m,
                     'squeeze_half_width_m': self.script.grasp['box_half_m']+self.script.grasp['fist_offset_m']-self.press_m,
                     'lift_half_width_m': self.script.grasp['box_half_m']+self.script.grasp['fist_offset_m']-self.lift_press_m,
                     'held_move_inward_m': squeeze_m+self.script.hold_extra_m}
        install(self.script, self.press_m, self.lift_press_m)

    def bind(self, loop):
        folder = Path(loop.run)/'loop'
        folder.mkdir(parents=True, exist_ok=True)
        (folder/'p3e9_press.json').write_text(json.dumps(self.info, indent=1))
        if hasattr(self.ref, 'bind'):
            self.ref.bind(loop)

    def next(self, observation, image=None, error=None):
        record = self.ref.next(observation, image, error)
        record['p3e9'] = {'press_m': self.press_m, 'lift_press_m': self.lift_press_m}
        return record


def make_commander(spec, config, make, task):
    """Built by serve_oracle.py for a commander of kind 'ladder' (only the hook through which a module builds its
    commander from another one): the reference named in ``reference``, built exactly as experiment 3 builds it."""
    if task != 'pp_box':
        raise ValueError('Built for P&PBox only')
    reference = make(config['commanders'][spec['reference']])
    return PressReference(reference, spec['press_m'], spec['lift_press_m'])
