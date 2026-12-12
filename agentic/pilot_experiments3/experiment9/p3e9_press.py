"""Third pilot batch, experiment 9: the scripted reference (experiment 3's ``scripted_hitch_main2``, daad190) with its
fists commanded to a different width when it closes on the box (squeeze) and while it lifts. Rules in
experiment9/README.md.

The reference is built exactly as experiment 3 builds it (``make(config['commanders'][reference])``: same file, same
options, read from experiment 3's harness at run time). Only one function of that private copy of the reference's
module is replaced: ``waypoints`` (``kimodo_vla.oracle.grasp_policy``), which the reference calls for the grasp. The
replacement calls the original and moves two of its wrist targets along the line between the jaws (world y, the
robot facing +x when it grasps), symmetrically about the original's centre:

- ``squeeze`` (the closed fists pressed onto the box): each wrist ``squeeze_hw`` from the centre line (the original:
  ``box_half_m + fist_offset_m - squeeze_m`` = 0.105 + 0.05 - 0.025 = 0.130 m);
- ``lift`` (the same, 0.22 m higher): ``lift_hw``; the reference's tuck is computed from ``lift``, so it follows.

A half-width is a number (metres), ``'touch'`` (this episode's entry of the touch table: half the wrists' measured
y distance at the end of the squeeze in the original condition on the same layout, i.e. where the box held the
wrists apart) or ``'mid'`` (halfway between the original 0.130 m and ``'touch'``). The touch table is a JSON file
``{"<episode seed>": half_width_m, ...}`` in the runs folder (``KVLA_AGENTIC_RUNS``), named by ``touch_table``; the
episode seed comes from the run folder's ``episodes.json`` on ``bind``. With 0.130 / 0.130 every target is the
original's to the last bit. Every other command is the reference's own: approach, opening, closing, walk back,
carry, the carrying moves (``held_move``: measured wrists plus squeeze_m + hold_extra_m = 3.5 cm inward each, not
changed here), placing and release.
"""
import json
import os
from pathlib import Path

import numpy as np

ORIGINAL_HW = .130


def episode_seed_of(run):
    """Arena's episode seed of the run folder (episodes.json; run.json as a fallback), or None."""
    run = Path(run)
    for name, get in (('episodes.json', lambda d: d['episodes'][0]['episode_seed']), ('run.json', lambda d: d['episode_seed'])):
        try:
            return int(get(json.loads((run/name).read_text())))
        except (OSError, ValueError, KeyError, IndexError, TypeError):
            pass
    return None


def touch_path(name):
    runs = os.environ.get('KVLA_AGENTIC_RUNS')
    if not runs:
        raise RuntimeError('KVLA_AGENTIC_RUNS is not set: the touch table lives in the runs folder')
    return Path(runs)/name


def pressed(original, widths):
    """``waypoints`` with the squeeze and lift wrists ``widths()`` = (squeeze_hw, lift_hw) from the centre line."""
    def waypoints(box_pos, box_quat, root_xy, cfg):
        w = original(box_pos, box_quat, root_xy, cfg)
        base = float(cfg['box_half_m'])+float(cfg['fist_offset_m'])-float(cfg['squeeze_m'])
        for key, hw in zip(('squeeze', 'lift'), widths()):
            out = float(hw)-base
            if abs(out) < 1e-12:   # the original's width: its targets untouched, to the last bit
                continue
            targets = np.array(w[key], dtype=float)
            targets[0, 1] += out     # left wrist (index 0, +y side) further out (in, if out < 0)
            targets[1, 1] -= out     # right wrist (index 1, -y side)
            w[key] = targets
        return w
    waypoints.p3e9_original = original
    return waypoints


class PressReference:
    """The reference commander with the squeeze / lift widths replaced; writes ``loop/p3e9_press.json`` on bind and
    adds a ``p3e9`` field to each call's record."""
    needs_image = False

    def __init__(self, reference, squeeze_hw, lift_hw, touch_table=None, episode_seed=None, table=None):
        self.ref, self.script = reference, reference.script
        g = self.script.grasp
        if abs(g['box_half_m']+g['fist_offset_m']-g['squeeze_m']-ORIGINAL_HW) > 1e-12:
            raise ValueError('The reference grasp is not the one this experiment was written for')
        self.spec = {'squeeze_hw': squeeze_hw, 'lift_hw': lift_hw}
        self.touch_table = touch_table
        needs = any(isinstance(v, str) for v in self.spec.values())
        for v in self.spec.values():
            if isinstance(v, str) and v not in ('touch', 'mid'):
                raise ValueError(f'Unknown width {v!r}')
            if not isinstance(v, str) and not .08 <= float(v) <= .22:
                raise ValueError('half-width out of the range this experiment allows')
        if needs and touch_table is None and table is None:
            raise ValueError("'touch' / 'mid' need a touch table")
        self.table = table
        self.episode_seed, self.touch, self.fallback = None, None, False
        self.loop = None
        g_ = self.script.plan_box.__func__.__globals__
        original = getattr(g_['waypoints'], 'p3e9_original', g_['waypoints'])
        g_['waypoints'] = pressed(original, self.widths)
        if episode_seed is not None:
            self.set_episode(episode_seed)

    def set_episode(self, episode_seed):
        self.episode_seed = int(episode_seed)
        if not any(isinstance(v, str) for v in self.spec.values()):
            return
        if self.table is None:
            self.table = {str(k): float(v) for k, v in json.loads(touch_path(self.touch_table).read_text()).items()
                          if not str(k).startswith('_')}
        if str(self.episode_seed) in self.table:
            self.touch = self.table[str(self.episode_seed)]
        else:   # README: no measurement in the original on this layout -> the median of the table
            self.touch, self.fallback = float(np.median(list(self.table.values()))), True

    def width(self, v):
        if v == 'touch':
            return self.touch
        if v == 'mid':
            return (ORIGINAL_HW+self.touch)/2
        return float(v)

    def widths(self):
        if any(isinstance(v, str) for v in self.spec.values()) and self.touch is None:
            raise RuntimeError('Touch width used before the episode seed is known (bind)')
        return self.width(self.spec['squeeze_hw']), self.width(self.spec['lift_hw'])

    def record(self):
        hw = self.widths() if (self.touch is not None or not any(isinstance(v, str) for v in self.spec.values())) else (None, None)
        g = self.script.grasp
        return {**self.spec, 'touch_table': self.touch_table, 'episode_seed': self.episode_seed, 'touch_hw_m': self.touch,
                'touch_fallback_median': self.fallback, 'squeeze_hw_m': hw[0], 'lift_hw_m': hw[1],
                'original_hw_m': ORIGINAL_HW, 'held_move_inward_m': g['squeeze_m']+self.script.hold_extra_m}

    def bind(self, loop):
        self.loop = loop
        if self.episode_seed is None:
            seed = episode_seed_of(loop.run)
            if seed is None and any(isinstance(v, str) for v in self.spec.values()):
                raise RuntimeError(f'No episode seed in {loop.run}: the touch width needs it')
            if seed is not None:
                self.set_episode(seed)
        folder = Path(loop.run)/'loop'
        folder.mkdir(parents=True, exist_ok=True)
        (folder/'p3e9_press.json').write_text(json.dumps(self.record(), indent=1))
        if hasattr(self.ref, 'bind'):
            self.ref.bind(loop)

    def next(self, observation, image=None, error=None):
        s, l = self.widths()
        record = self.ref.next(observation, image, error)
        record['p3e9'] = {'squeeze_hw_m': s, 'lift_hw_m': l}
        return record


def make_commander(spec, config, make, task):
    """Built by serve_oracle.py for a commander of kind 'ladder' (only the hook through which a module builds its
    commander from another one and is handed the loop on bind): the reference named in ``reference``, built exactly as
    experiment 3 builds it."""
    if task != 'pp_box':
        raise ValueError('Built for P&PBox only')
    reference = make(config['commanders'][spec['reference']])
    return PressReference(reference, spec['squeeze_hw'], spec['lift_hw'], spec.get('touch_table'))
