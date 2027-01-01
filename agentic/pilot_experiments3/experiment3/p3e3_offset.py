"""Third pilot batch, experiment 3: the scripted reference (experiment 3's ``scripted_hitch_main2``, daad190) reading a
box position that is off by a fixed horizontal offset. Rules in experiment3/README.md.

The reference itself is built exactly as experiment 3 builds it (``make(config['commanders'][reference])``, same file,
same options); this wrapper only changes the observation it is handed:

- ``box_offset_m``: the box's position (and any min / max / centre it carries) moves by this much horizontally, in a
  direction drawn once per episode, in the world frame, for every observation of the episode (a fixed perception bias,
  also while the box is held and set down);
- ``box_yaw_deg``: the box's orientation turns by this much about the vertical, sign drawn once per episode;
- ``shelf_offset_m``: the shelf and its target layer move by this much horizontally, in their own direction drawn once
  per episode.

All default to 0: then the reference sees the observation unchanged. The simulator, Arena's checks and the judge keep the
true poses. The draws: ``numpy.random.default_rng([noise_seed, episode_seed])``, always in the same order (box direction
angle, yaw sign, shelf direction angle), so an episode's box direction is the same at every offset size. The episode
seed is Arena's (run folder's episodes.json, written by run_oracle.py before the policy server starts).
"""
import copy
import json
from pathlib import Path

import numpy as np

from kimodo_vla.agent.commander import ScriptedCommander  # noqa: F401  (the reference's type, for readers)


def draws(noise_seed, episode_seed):
    """(unit box direction, yaw sign, unit shelf direction) for one episode."""
    rng = np.random.default_rng([int(noise_seed), int(episode_seed)])
    box_angle = rng.uniform(0., 2*np.pi)
    yaw_sign = float(rng.choice([-1., 1.]))
    shelf_angle = rng.uniform(0., 2*np.pi)
    unit = lambda a: np.array([np.cos(a), np.sin(a)])
    return unit(box_angle), yaw_sign, unit(shelf_angle)


def shift(entry, dxy):
    """Every horizontal coordinate an object entry carries, moved by ``dxy`` (in place)."""
    for key in ('position', 'center', 'min', 'max'):
        if entry.get(key) is not None:
            entry[key] = [float(entry[key][0]+dxy[0]), float(entry[key][1]+dxy[1]), *entry[key][2:]]
    if isinstance(entry.get('oriented'), dict):
        shift(entry['oriented'], dxy)


def turn(entry, deg):
    """The entry's orientation turned ``deg`` about the world vertical (quat_wxyz and yaw_deg)."""
    if entry.get('quat_wxyz') is not None:
        w, x, y, z = (float(v) for v in entry['quat_wxyz'])
        h = np.radians(deg)/2
        cw, sz = np.cos(h), np.sin(h)    # q_z(deg) * q
        entry['quat_wxyz'] = [cw*w-sz*z, cw*x-sz*y, cw*y+sz*x, cw*z+sz*w]
    if entry.get('yaw_deg') is not None:
        entry['yaw_deg'] = float((entry['yaw_deg']+deg+180.) % 360.-180.)


def perturb(observation, box_dxy=(0., 0.), box_yaw_deg=0., shelf_dxy=(0., 0.)):
    """A copy of the observation with the box (and shelf) moved as given; the original is not touched. With all zero
    the copy equals the original."""
    seen = copy.deepcopy(observation)
    for entry in seen.get('objects', []):
        if entry.get('name') == 'box':
            if any(box_dxy):
                shift(entry, box_dxy)
            if box_yaw_deg:
                turn(entry, box_yaw_deg)
        elif entry.get('name') in ('shelf', 'shelf_target_layer') and any(shelf_dxy):
            shift(entry, shelf_dxy)
    return seen


def episode_seed_of(run):
    """Arena's episode seed of the run folder (episodes.json; run.json as a fallback), or None."""
    run = Path(run)
    try:
        return int(json.loads((run/'episodes.json').read_text())['episodes'][0]['episode_seed'])
    except (OSError, ValueError, KeyError, IndexError):
        pass
    try:
        return int(json.loads((run/'run.json').read_text())['episode_seed'])
    except (OSError, ValueError, KeyError):
        return None


class OffsetReference:
    """The reference commander, handed a perturbed observation. ``episode_seed`` comes from the run folder on ``bind``
    (or is given, in tests)."""
    needs_image = False

    def __init__(self, reference, box_offset_m=0., noise_seed=20261211, box_yaw_deg=0., shelf_offset_m=0.,
                 episode_seed=None):
        self.ref = reference
        self.script = reference.script
        self.box_offset_m, self.box_yaw_deg, self.shelf_offset_m = float(box_offset_m), float(box_yaw_deg), float(shelf_offset_m)
        if min(self.box_offset_m, self.box_yaw_deg, self.shelf_offset_m) < 0:
            raise ValueError('Offsets are sizes (>= 0); the direction is drawn per episode')
        self.noise_seed = int(noise_seed)
        self.episode_seed = None
        self.loop = None
        if episode_seed is not None:
            self.set_episode(episode_seed)

    @property
    def active(self):
        return bool(self.box_offset_m or self.box_yaw_deg or self.shelf_offset_m)

    def set_episode(self, episode_seed):
        self.episode_seed = int(episode_seed)
        box_dir, yaw_sign, shelf_dir = draws(self.noise_seed, self.episode_seed)
        self.box_dxy = (self.box_offset_m*box_dir).tolist()
        self.yaw = yaw_sign*self.box_yaw_deg
        self.shelf_dxy = (self.shelf_offset_m*shelf_dir).tolist()

    def record(self):
        return {'noise_seed': self.noise_seed, 'episode_seed': self.episode_seed, 'box_offset_m': self.box_offset_m,
                'box_dxy': getattr(self, 'box_dxy', None), 'box_yaw_deg': getattr(self, 'yaw', None),
                'shelf_offset_m': self.shelf_offset_m, 'shelf_dxy': getattr(self, 'shelf_dxy', None)}

    def bind(self, loop):
        self.loop = loop
        if self.episode_seed is None:
            seed = episode_seed_of(loop.run)
            if seed is None:
                raise RuntimeError(f'No episode seed in {loop.run} (episodes.json / run.json): the offset direction needs it')
            self.set_episode(seed)
        folder = Path(loop.run)/'loop'
        folder.mkdir(parents=True, exist_ok=True)
        (folder/'p3e3_offset.json').write_text(json.dumps(self.record(), indent=1))
        if hasattr(self.ref, 'bind'):
            self.ref.bind(loop)

    def next(self, observation, image=None, error=None):
        if self.episode_seed is None:
            raise RuntimeError('OffsetReference used before its episode seed is known (bind)')
        seen = perturb(observation, self.box_dxy, self.yaw, self.shelf_dxy) if self.active else observation
        record = self.ref.next(seen, image, error)
        box = next((o for o in seen.get('objects', []) if o.get('name') == 'box'), None)
        record['p3e3'] = {'box_dxy': self.box_dxy, 'box_yaw_deg': self.yaw, 'shelf_dxy': self.shelf_dxy,
                          'seen_box_position': None if box is None else box.get('position'),
                          'seen_box_quat_wxyz': None if box is None else box.get('quat_wxyz')}
        return record


def make_commander(spec, config, make, task):
    """Built by serve_oracle.py for a commander of kind 'ladder' (the hook that hands over the loop on bind): the
    reference named in ``reference`` built exactly as experiment 3 builds it, wrapped."""
    if task != 'pp_box':
        raise ValueError('Built for P&PBox only')
    reference = make(config['commanders'][spec['reference']])
    return OffsetReference(reference, spec.get('box_offset_m', 0.), spec.get('noise_seed', 20261211),
                           spec.get('box_yaw_deg', 0.), spec.get('shelf_offset_m', 0.))
