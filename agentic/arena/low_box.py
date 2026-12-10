"""Third pilot batch, experiment 7: the P&PBox box moved low (on a fixed stand, or on the floor).

Arena places the box and the shelf as for any episode (its seeded reset, official evaluation episodes included);
then, before the robot settles, this moves the box ``shift_m`` toward the robot (-x: the robot starts on the -x side of
the table and faces +x), keeps its y and orientation, and sets its bottom on a square stand whose top is
``stand_top_m`` (0: on the floor), ``stand_side_m`` wide (default 0.30; narrower than the box leaves it overhanging).
The stand is a kinematic box added to the scene (collision on); nothing of
Arena's source, assets or configuration changes. Off unless ``KVLA_LOW_BOX`` is set
(``run_oracle.py --low-box STAND_TOP_M SHIFT_M``). What was moved where goes to ``<run>/low-box.json``.

Arena's success check only looks at the box against the shelf's target board (mdp/rewards.py), not at where the
box started, so it is the same check as for the official task.
"""
import json
import os
from pathlib import Path

import numpy as np

ENV = 'KVLA_LOW_BOX'
STAND_KEY = 'low_stand'
STAND_SIDE_M = .30     # a box turned 45 degrees reaches 0.148 m from its centre: fully on the stand
STAND_SIDE_MIN_M = .05  # step 2, second round (coordinator 12-11): a 0.10 m column under the box, the box overhanging it
DROP_M = .002          # the box bottom starts this far above the stand top (or the floor)
TABLE_EDGE_X_M = -.641  # PackingTable near edge (grasp-loop.json scene.table_edge_x_m)


def check_spec(spec):
    """Normalized spec, or ValueError."""
    top, shift = float(spec['stand_top_m']), float(spec['shift_m'])
    side = float(spec.get('stand_side_m', STAND_SIDE_M))
    if not 0. <= top <= .60:
        raise ValueError(f'stand_top_m {top} outside [0, 0.60]')
    if not 0. <= shift <= 1.:
        raise ValueError(f'shift_m {shift} outside [0, 1]')
    if not STAND_SIDE_MIN_M <= side <= .60:
        raise ValueError(f'stand_side_m {side} outside [{STAND_SIDE_MIN_M}, 0.60]')
    return {'stand_top_m': top, 'shift_m': shift, 'stand_side_m': side}


def spec_from_env():
    raw = os.environ.get(ENV)
    return check_spec(json.loads(raw)) if raw else None


def moved_origin(origin, spec):
    """New world position of the box asset's origin (on its bottom face) from where Arena put it."""
    origin = np.asarray(origin, dtype=float)
    return [float(origin[0]-spec['shift_m']), float(origin[1]), float(spec['stand_top_m']+DROP_M)]


def stand_pose(origin, spec):
    """Centre of the stand under the moved box (axis-aligned), or None on the floor."""
    if spec['stand_top_m'] <= 0.:
        return None
    return [float(origin[0]), float(origin[1]), float(spec['stand_top_m']/2)]


def stand_bounds(centre, spec):
    half = np.array([spec['stand_side_m']/2, spec['stand_side_m']/2, spec['stand_top_m']/2])
    c = np.asarray(centre, dtype=float)
    return (c-half).tolist(), (c+half).tolist()


def ground_gap(low, high, other_low, other_high):
    """Ground-plane distance between two axis-aligned footprints (0 when they overlap)."""
    d = np.maximum(0., np.maximum(np.asarray(other_low[:2])-np.asarray(high[:2]), np.asarray(low[:2])-np.asarray(other_high[:2])))
    return float(np.linalg.norm(d))


def install_low_box_scene(spec):
    """Add the stand to the scene configuration before the scene is built (no stand on the floor)."""
    if spec['stand_top_m'] <= 0.:
        return
    import isaaclab.sim as sim_utils
    from isaaclab.assets import RigidObjectCfg
    from isaaclab.scene import InteractiveScene
    original = InteractiveScene.__init__
    side, top = spec['stand_side_m'], spec['stand_top_m']

    def init(scene, cfg, *args, **kwargs):
        setattr(cfg, STAND_KEY, RigidObjectCfg(
            prim_path='{ENV_REGEX_NS}/LowStand',
            init_state=RigidObjectCfg.InitialStateCfg(pos=(-1.0, -4.8, top/2), rot=(1., 0., 0., 0.)),
            spawn=sim_utils.CuboidCfg(
                size=(side, side, top),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
                mass_props=sim_utils.MassPropertiesCfg(mass=20.),
                collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.45, 0.35, 0.25)))))
        original(scene, cfg, *args, **kwargs)

    InteractiveScene.__init__ = init


def place_low_box(env, spec=None):
    """``settled_start``'s ``before`` hook: move the box (and the stand under it) and record it."""
    spec = spec or spec_from_env()
    box = env.scene['box']
    state = box.data.root_state_w.clone()
    before = {'origin': state[0, :3].tolist(), 'quat_wxyz': state[0, 3:7].tolist(),
              'com': box.data.root_com_pos_w[0].tolist()}
    origin = moved_origin(before['origin'], spec)
    state[0, 0], state[0, 1], state[0, 2] = origin
    state[0, 7:] = 0.
    box.write_root_pose_to_sim(state[:, :7])
    box.write_root_velocity_to_sim(state[:, 7:])
    record = {'spec': spec, 'arena_placed': before, 'moved_origin': origin, 'stand': None}
    centre = stand_pose(origin, spec)
    if centre is not None:
        stand = env.scene[STAND_KEY]
        pose = stand.data.root_state_w.clone()
        pose[0, 0], pose[0, 1], pose[0, 2] = centre
        pose[0, 3:7] = pose.new_tensor([1., 0., 0., 0.])
        pose[0, 7:] = 0.
        stand.write_root_pose_to_sim(pose[:, :7])
        stand.write_root_velocity_to_sim(pose[:, 7:])
        low, high = stand_bounds(centre, spec)
        record['stand'] = {'centre': centre, 'min': low, 'max': high, 'top_z': spec['stand_top_m'],
                           'side_m': spec['stand_side_m'], 'table_gap_m': float(TABLE_EDGE_X_M-high[0])}
        try:   # the shelf's axis-aligned box, for the record (a stand overlapping it would be reported here)
            from pxr import Usd, UsdGeom
            import omni.usd
            prim = omni.usd.get_context().get_stage().GetPrimAtPath('/World/envs/env_0/Shelf')
            cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy])
            span = cache.ComputeWorldBound(prim).ComputeAlignedRange()
            record['stand']['shelf_gap_m'] = ground_gap(low, high, list(span.GetMin()), list(span.GetMax()))
        except Exception as error:
            record['stand']['shelf_gap_error'] = repr(error)
    (Path(os.environ['ORACLE_RUN'])/'low-box.json').write_text(json.dumps(record, indent=1))
    return record
