"""OpenDoor (third pilot batch, experiment 8): what the command loop reads about the door. Read-only.

Arena's task (``tasks/g1_tasks/move_open_door_g1_29dof_dex3_wholebody``): a push door whose leaf is held by a very
stiff drive until the handle joint has turned past ``OPEN_DOOR_HANDLE_UNLOCK_ANGLE_DEG`` (default -20 degrees) from
where it started; after that the leaf swings with no stiffness, damping or friction. Its success
(``mdp/rewards.py compute_success_mask``), each control step:

  standing  root height >= 0.45 m and the root's up axis z >= 0.60
  strict    (default) standing, latch unlocked, |leaf angle| >= 60 degrees; the doorway geometry only if
            ``OPEN_DOOR_STRICT_REQUIRE_GEOMETRY`` is set (off by default)
  legacy    (``OPEN_DOOR_STRICT_SUCCESS=0``) standing, |x_local| <= 0.55 m and y_local > 0.02 m, where (x_local,
            y_local) is the root in the door's frame (the door's yaw is fixed, so this is the world offset)

Everything here goes through the task's own readers: the door pose as the reward resolves it
(``_resolve_door_root_pose_w``), the handle / leaf angles and the latch as the reward's diagnostics give them
(``env.cfg.get_open_door_reward_diagnostics``), and the door's link poses from the articulation view the task built
for its latch (``env.cfg._get_open_door_tensor_proxy_handles``). Nothing is written to the stage or the simulation.
"""
import math
import os

import numpy as np

DOOR = '/World/envs/env_0/Door'
LEAF, HANDLE, FRAME = 'E_leaf_2', 'E_handle_4', 'E_bodyM1_1'
# the reward's constants (mdp/rewards.py), copied for the record; the success itself is computed by Arena's function
HALF_WIDTH_M, LEGACY_CLEARANCE_M, STRICT_CLEARANCE_M, LEAF_OPEN_DEG = .55, .02, .55, 60.
STAND_HEIGHT_M, STAND_UP_Z = .45, .60
ENV_KEYS = ('OPEN_DOOR_SCENE_AS_ARTICULATION', 'OPEN_DOOR_LATCH_DISABLE', 'OPEN_DOOR_LATCH_ENABLE', 'OPEN_DOOR_DOOR_ASSET_VARIANT',
            'OPEN_DOOR_STRICT_SUCCESS', 'OPEN_DOOR_STRICT_REQUIRE_GEOMETRY', 'OPEN_DOOR_STRICT_REQUIRE_LATCH_UNLOCKED',
            'OPEN_DOOR_STRICT_REQUIRE_LEAF_OPEN', 'OPEN_DOOR_SUCCESS_HALF_WIDTH', 'OPEN_DOOR_SUCCESS_LEAF_ANGLE_DEG',
            'OPEN_DOOR_HANDLE_UNLOCK_ANGLE_DEG', 'OPEN_DOOR_TENSOR_PROXY_ENABLE', 'OPEN_DOOR_TENSOR_PROXY_DISABLE')


def quat_xyzw_to_matrix(q):
    x, y, z, w = (float(v) for v in q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def corners(low, high):
    return np.array([[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])], dtype=float)


def door_frame_coords(root_xy, door_xy, door_yaw_rad):
    """(x_local, y_local) of a floor point in the door's frame, as the reward computes them."""
    d = np.asarray(root_xy, dtype=float)-np.asarray(door_xy, dtype=float)
    c, s = math.cos(door_yaw_rad), math.sin(door_yaw_rad)
    return float(c*d[0]+s*d[1]), float(-s*d[0]+c*d[1])


def success_parts(root_pos, root_quat_wxyz, door_xy, door_yaw_rad, latch_unlocked, leaf_deg):
    """Each part of Arena's two success rules, recomputed from the same quantities (for the record; the episode's
    success is Arena's own ``compute_success_mask``)."""
    w, x, y, z = (float(v) for v in root_quat_wxyz)
    n = math.sqrt(w*w+x*x+y*y+z*z) or 1.
    x, y = x/n, y/n
    up_z = 1.-2.*(x*x+y*y)
    standing = bool(root_pos[2] >= STAND_HEIGHT_M and up_z >= STAND_UP_Z)
    xl, yl = door_frame_coords(root_pos[:2], door_xy, door_yaw_rad)
    inside = abs(xl) <= HALF_WIDTH_M
    leaf_open = leaf_deg is not None and not math.isnan(leaf_deg) and abs(leaf_deg) >= LEAF_OPEN_DEG
    return {'standing': standing, 'up_z': up_z, 'x_local': xl, 'y_local': yl, 'inside_frame': bool(inside),
            'passed_legacy': bool(yl > LEGACY_CLEARANCE_M), 'passed_strict_clearance': bool(yl > STRICT_CLEARANCE_M),
            'latch_unlocked': bool(latch_unlocked), 'leaf_open': bool(leaf_open),
            'strict': bool(standing and latch_unlocked and leaf_open),
            'legacy': bool(standing and inside and yl > LEGACY_CLEARANCE_M)}


class DoorReader:
    """Reads the door of env 0. ``static()`` once after the reset placed the door; ``state()`` every step."""

    def __init__(self, env, rewards):
        self.env, self.rewards = env, rewards
        self.local = {}          # link name -> corners of its prim's bounds, in the link's frame (at reset)
        self.links = None

    # ---- the door's own pieces ------------------------------------------------------------
    def pose(self):
        """The door's root pose as the reward resolves it: position [3], yaw (rad), and where it came from."""
        pos, quat = self.rewards._resolve_door_root_pose_w(self.env)
        quat = quat[0:1]
        yaw = float(self.rewards._yaw_from_quat_wxyz(quat)[0].item())
        return (pos[0].detach().cpu().numpy().astype(float), yaw,
                getattr(self.rewards, '_LAST_DOOR_POSE_SOURCE', None), getattr(self.rewards, '_LAST_DOOR_POSE_DETAIL', None))

    def diagnostics(self):
        d = self.env.cfg.get_open_door_reward_diagnostics(self.env)
        val = lambda t: float(t[0].item()) if hasattr(t, 'shape') else float(t)
        source = d.get('angle_source')
        return {'latch_enabled': bool(d.get('latch_enabled')), 'latch_unlocked': bool(d['latch_unlocked'][0].item()),
                'handle_deg': val(d['handle_angle_deg']), 'leaf_deg': val(d['leaf_angle_deg']),
                'angle_source': source[0] if isinstance(source, (list, tuple)) and source else source}

    def view(self):
        """The task's articulation view of the door (built for its latch), its link names; None when it has none."""
        get = getattr(self.env.cfg, '_get_open_door_tensor_proxy_handles', None)
        handles = get(self.env) if callable(get) else None
        if not handles:
            return None, []
        view = handles['view']
        if self.links is None:
            self.links = [str(n) for n in (getattr(view.shared_metatype, 'link_names', None) or [])]
        return view, self.links

    def link_poses(self):
        """World pose (position [3], rotation [3, 3]) of each door link, from the physics view."""
        view, names = self.view()
        if view is None:
            return {}
        tf = view.get_link_transforms()
        if hasattr(tf, 'detach'):          # torch (the view's backend is on the GPU)
            tf = tf.detach().cpu().numpy()
        elif hasattr(tf, 'numpy'):         # warp
            tf = tf.numpy()
        tf = np.asarray(tf, dtype=float).reshape(-1, len(names), 7)[0]
        return {n: (tf[i, :3], quat_xyzw_to_matrix(tf[i, 3:7])) for i, n in enumerate(names)}

    def dof_props(self):
        """The door joints' drive and friction values as the physics engine holds them now (the latch changes them)."""
        view, _ = self.view()
        if view is None:
            return {}
        names = [str(n).rsplit('/', 1)[-1] for n in (getattr(view.shared_metatype, 'dof_names', None) or [])]
        out = {}
        for key, getter in (('stiffness', 'get_dof_stiffnesses'), ('damping', 'get_dof_dampings'),
                            ('max_force', 'get_dof_max_forces'), ('friction', 'get_dof_friction_coefficients'),
                            ('position_rad', 'get_dof_positions'), ('limits_rad', 'get_dof_limits')):
            try:
                v = getattr(view, getter)()
                v = v.detach().cpu().numpy() if hasattr(v, 'detach') else np.asarray(v)
                v = np.asarray(v, dtype=float)[0]
                out[key] = {n: v[i].tolist() for i, n in enumerate(names)}
            except Exception as error:     # a getter this engine version lacks
                out[key] = repr(error)[:200]
        return out

    @staticmethod
    def link_key(names, wanted):
        return next((n for n in names if n == wanted or n.endswith('/'+wanted)), None)

    def static(self, stage_bounds, parts):
        """Objects (regions) and record fields at the start: the door frame, leaf and handle boxes, the hinge and handle
        joints, the pose the reward uses, the environment switches, and each link's box in its own frame."""
        objects, extra = [], {}
        pos, yaw, source, detail = self.pose()
        extra['door_pose'] = {'position': pos.tolist(), 'yaw_deg': math.degrees(yaw), 'source': source, 'detail': detail}
        extra['door_env'] = {k: os.environ.get(k) for k in ENV_KEYS}
        extra['door_success_rule'] = {'half_width_m': HALF_WIDTH_M, 'legacy_clearance_m': LEGACY_CLEARANCE_M,
                                      'strict_clearance_m': STRICT_CLEARANCE_M, 'leaf_open_deg': LEAF_OPEN_DEG,
                                      'stand_height_m': STAND_HEIGHT_M, 'stand_up_z': STAND_UP_Z,
                                      'unlock_deg': getattr(self.env.cfg, '_open_door_handle_unlock_angle_deg', None)}
        extra['door_parts'] = parts(DOOR)
        extra['door_joints'] = self.joints()
        poses = self.link_poses()
        names = list(poses)
        extra['door_links'] = names
        extra['door_dof_props'] = self.dof_props()
        for piece in (LEAF, HANDLE, FRAME):
            box = stage_bounds(f'{DOOR}/{piece}')
            if box is None:
                continue
            key = {LEAF: 'door_leaf', HANDLE: 'door_handle', FRAME: 'door_frame_body'}[piece]
            objects.append(_region(key, *box, note={'door_leaf': 'the leaf at the start (it swings; see door_state)',
                                                    'door_handle': 'the handle at the start (see door_state for now)',
                                                    'door_frame_body': 'the fixed frame of the door'}[key]))
            link = self.link_key(names, piece)
            if link is not None:
                p, r = poses[link]
                self.local[piece] = (corners(*box)-p)@r     # corners in the link's frame (row vectors)
        # the doorway as Arena's legacy rule sees it: |x_local| <= 0.55 m around the door's root, crossing at y_local
        c, s = math.cos(yaw), math.sin(yaw)
        ex, ey = np.array([c, s]), np.array([-s, c])
        a, b = pos[:2]-HALF_WIDTH_M*ex, pos[:2]+HALF_WIDTH_M*ex
        objects.append({'name': 'doorway', 'kind': 'line', 'from': [*a.tolist(), 0.], 'to': [*b.tolist(), 0.],
                        'through': [*ey.tolist(), 0.],
                        'note': 'Arena counts the robot through the door once its root is past this line by 0.02 m '
                                'along "through" and within the line\'s ends'})
        return objects, extra

    def joints(self):
        """Every revolute joint under the door: bodies, axis, frames, limits, and the joint's world position."""
        import omni.usd
        from pxr import Usd, UsdGeom, UsdPhysics
        stage = omni.usd.get_context().get_stage()
        top = stage.GetPrimAtPath(DOOR)
        out = []
        if not top or not top.IsValid():
            return out
        cache = UsdGeom.XformCache(Usd.TimeCode.Default())
        for prim in Usd.PrimRange(top):
            if not prim.IsA(UsdPhysics.RevoluteJoint):
                continue
            j = UsdPhysics.RevoluteJoint(prim)
            b0 = [str(t) for t in j.GetBody0Rel().GetTargets()]
            b1 = [str(t) for t in j.GetBody1Rel().GetTargets()]
            local0 = j.GetLocalPos0Attr().Get()
            entry = {'path': str(prim.GetPath()), 'body0': b0, 'body1': b1, 'axis': str(j.GetAxisAttr().Get()),
                     'local_pos0': list(local0) if local0 is not None else None,
                     'local_rot0': str(j.GetLocalRot0Attr().Get()),
                     'lower_deg': j.GetLowerLimitAttr().Get(), 'upper_deg': j.GetUpperLimitAttr().Get()}
            if b0 and local0 is not None:
                body = stage.GetPrimAtPath(b0[0])
                if body and body.IsValid():
                    m = cache.GetLocalToWorldTransform(body)
                    entry['world_pos'] = list(m.Transform(local0))
            out.append(entry)
        return out

    def state(self):
        """Every step: angles and latch as Arena reads them, the leaf and handle as they are now."""
        out = self.diagnostics()
        props = self.dof_props()
        out['dof'] = {k: props.get(k) for k in ('stiffness', 'damping', 'max_force')}
        poses = self.link_poses()
        names = list(poses)
        for piece, key in ((LEAF, 'leaf'), (HANDLE, 'handle')):
            link = self.link_key(names, piece)
            if link is None:
                continue
            p, r = poses[link]
            out[f'{key}_link_pos'] = p.tolist()
            if piece in self.local:
                world = self.local[piece]@r.T+p
                out[f'{key}_box_center'] = ((world.min(0)+world.max(0))/2).tolist()
                out[f'{key}_box_min'], out[f'{key}_box_max'] = world.min(0).tolist(), world.max(0).tolist()
        return out


def _region(name, low, high, **extra):
    low, high = np.asarray(low, dtype=float), np.asarray(high, dtype=float)
    return {'name': name, 'kind': 'region', 'min': low.tolist(), 'max': high.tolist(),
            'center': ((low+high)/2).tolist(), 'size': (high-low).tolist(), **extra}
