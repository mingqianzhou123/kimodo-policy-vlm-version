"""Simulator side of the command loop (``kimodo_vla/agent/loop.py``), for P&PBox, SitSofa and VisionNavi.

Installed inside the oracle bridge, so every request still carries the measured history. On each
request it adds the ground-truth objects (``scene_truth``, world frame: x, y on the floor, z up,
metres) and, when the previous reply asked for one, a camera capture of this instant
(``vision``). After every control step it appends one row to ``loop/steps.jsonl``: measured root
and wrists, hand command, object poses, contact forces and Arena's own success check. When a
reply says ``end`` it stops the episode the way the grasp loop does. Nothing here changes mass,
friction, geometry or any shared asset; the box only gains a contact report (``grasp_scene``).

DoubleDesk (``dd_basket``, third pilot batch, experiment 6): the hammer (scene key ``object_l``, centre of mass as
Arena reads it), the basket as turned, Arena's own goal box, the two tables found by height; the hammer's contact
forces by source (``hammer_scene``'s report); Arena's success as its reward computes it (the hammer's centre of mass
in the goal box and not on the floor). ``COMMAND_CLOSE_AMOUNT`` (set by the launcher only for a commander with
``close_amount``, e.g. {"right": 0.6}): a closed hand goes that fraction of the way from Arena's open pose to its fist,
as the first batch's hammer grasp (Arena's full fist squeezed the handle out, experiment 1b).

Experiment 4's step 4 (``COMMAND_ATTACH``, set by the launcher only for a commander with ``attach_box``): when both
hands become closed with both measured wrists inside the box's graspable region (the five-link judge's link-2
position ranges, in the robot-aligned box frame), the box is fixed to the hands: before every control step its pose
is written as it was relative to the wrists' midpoint in the body's heading frame, with zero velocity, until either
hand opens. Each attach and release goes to ``loop/attach.jsonl``; ``steps.jsonl`` rows carry ``attached``.

Experiment 3-11 (off by default; the server must run with the same switches, checked at /reset):
``KVLA_CONTACT_GUARD_N=<newtons>`` stop on contact (``kimodo_vla/agent/contact_guard.ContactGuard``; needs the HEFT
tracker, ``arena/heft_bridge.py`` applies it to the decoded frames); ``KVLA_GRIP_HOLD=1`` reports each hand's contacts
to the loop (``hand_contact``; the planner's grip hold reads it). A hand's force is the sum of the norms of the contact
sensor's net forces on its links (``<side>_hand_*`` and ``<side>_wrist_yaw_link``; the robot does not collide with
itself here); the object it touches is the box when the box report gives that hand at least ``TOUCH_N``.
``KVLA_HAND_FORCE_LOG=1`` only logs the forces. With any of them, ``steps.jsonl`` rows carry ``hand_force_n`` and
``guard_stopped``; the stops go to ``loop/contact-guard.jsonl``.
"""
from collections import deque
import importlib
import json
import os
from pathlib import Path

import numpy as np

from kimodo_vla.oracle.geometry import rotation_wxyz

TASK_MODULES = {'pp_box': 'tasks.g1_tasks.move_pickplace_box_g1_29dof_dex3_wholebody.mdp.rewards',
                'sit_sofa': 'tasks.g1_tasks.move_sit_sofa_g1_29dof_dex3_wholebody.mdp.rewards',
                'vision_navi': 'tasks.g1_tasks.move_small_warehouse_vision_navigation_g1_29dof_dex3_wholebody.mdp.rewards',
                # third pilot batch, experiment 6: DoubleDesk, the hammer from one table into the basket on the other
                'dd_basket': 'tasks.g1_tasks.move_pickplace_doubledesk_g1_29dof_dex3_wholebody.mdp.rewards'}
NAVI_OBSTACLES = ('Obstacle01_A', 'Obstacle01_B', 'Obstacle01_C', 'Obstacle02_A', 'Obstacle02_B', 'Obstacle02_C')
# Arena's own list of bodies that count as sitting (move_sit_sofa .../mdp/rewards.py), read here as the hip contact.
HIP_BODIES = ('pelvis', 'pelvis_contour_link', 'imu_in_pelvis', 'waist_yaw_link', 'waist_roll_link', 'waist_pitch_link',
              'torso_link', 'left_hip_pitch_link', 'right_hip_pitch_link', 'left_hip_roll_link', 'right_hip_roll_link',
              'left_hip_yaw_link', 'right_hip_yaw_link')
SUPPORT_BODIES = ('ankle', 'foot')     # touching the floor is expected
CONTACT_FLOOR_N = 5.
SUCCESS_EVERY = 5                      # Arena's success check every this many control steps (it walks the stage)
FALL_HEIGHT_M, FALL_TILT_DEG = .40, 60.


def yaw_deg(quat_wxyz):
    r = rotation_wxyz(quat_wxyz)
    return float(np.degrees(np.arctan2(r[1, 0], r[0, 0])))


def matrix_to_wxyz(m):
    """Rotation matrix -> unit quaternion (w, x, y, z)."""
    m = np.asarray(m, dtype=float)
    w = np.sqrt(max(0., 1.+m[0, 0]+m[1, 1]+m[2, 2]))/2
    x = np.copysign(np.sqrt(max(0., 1.+m[0, 0]-m[1, 1]-m[2, 2]))/2, m[2, 1]-m[1, 2])
    y = np.copysign(np.sqrt(max(0., 1.-m[0, 0]+m[1, 1]-m[2, 2]))/2, m[0, 2]-m[2, 0])
    z = np.copysign(np.sqrt(max(0., 1.-m[0, 0]-m[1, 1]+m[2, 2]))/2, m[1, 0]-m[0, 1])
    q = np.array([w, x, y, z])
    return (q/np.linalg.norm(q)).tolist()


def region(name, low, high, **extra):
    low, high = np.asarray(low, dtype=float), np.asarray(high, dtype=float)
    return {'name': name, 'kind': 'region', 'min': low.tolist(), 'max': high.tolist(),
            'center': ((low+high)/2).tolist(), 'size': (high-low).tolist(), **extra}


def classify_contacts(names, forces, floor=CONTACT_FLOOR_N):
    """Robot contact forces by body: hip/pelvis bodies, and every other non-foot body pressing at least ``floor``."""
    norms = np.linalg.norm(np.asarray(forces, dtype=float), axis=-1)
    hip = float(sum(f for n, f in zip(names, norms) if n in HIP_BODIES))
    other = {n: round(float(f), 1) for n, f in zip(names, norms)
             if f >= floor and n not in HIP_BODIES and not any(s in n for s in SUPPORT_BODIES)}
    return hip, other


class Hooks:
    def __init__(self, env, provider, run, task):
        self.env, self.provider, self.run, self.task = env, provider, Path(run), task
        (self.run/'loop').mkdir(parents=True, exist_ok=True)
        self.steps = (self.run/'loop'/'steps.jsonl').open('a', buffering=1)
        self.capture_next, self.captures, self.static, self.count = False, 0, None, 0
        self.rewards = importlib.import_module(TASK_MODULES[task])
        robot = env.scene['robot']
        self.body_names = list(robot.body_names)
        self.wrist_ids = [self.body_names.index(f'{s}_wrist_yaw_link') for s in ('left', 'right')]
        sensor = env.scene.sensors['contact_forces']
        self.sensor_names = list(sensor.body_names)
        self.last_success = None
        self.attach_rule = json.loads(os.environ.get('COMMAND_ATTACH') or 'null')
        self.attached, self.were_closed = None, False
        # experiment 3-11 (off by default)
        guard_n = float(os.environ.get('KVLA_CONTACT_GUARD_N') or 0)
        self.switches = {k: v for k, v in {'contact_guard_n': guard_n or None,
                                            'grip_hold': os.environ.get('KVLA_GRIP_HOLD') == '1'}.items() if v}
        self.contacts_on = bool(self.switches) or os.environ.get('KVLA_HAND_FORCE_LOG') == '1'
        self.hand_links = [[k for k, n in enumerate(self.sensor_names) if n.startswith(f'{s}_hand') or n == f'{s}_wrist_yaw_link']
                           for s in ('left', 'right')]
        self.guard = None
        if guard_n:
            from kimodo_vla.agent.contact_guard import ContactGuard
            names = list(robot.joint_names)
            order = [names[i] for i in provider._sonic_idx.detach().cpu().numpy().tolist()]
            self.guard = ContactGuard(guard_n, order, self.run/'loop'/'contact-guard.jsonl',
                                      dt=float(getattr(env, 'step_dt', .02)))   # after_step runs once per env step
            provider._kvla_guard, provider._kvla_guard_tags, provider._kvla_active = self.guard, deque(), None

    def hand_forces(self):
        net = self.env.scene.sensors['contact_forces'].data.net_forces_w[0].detach().cpu().numpy()
        return [float(sum(np.linalg.norm(net[k]) for k in links)) for links in self.hand_links]

    def hand_contact(self):
        """Each hand's contact force and the objects it touches (the box only: the one contact report)."""
        from kimodo_vla.agent.contact_guard import TOUCH_N
        forces = self.hand_forces()
        box = None
        if self.task == 'pp_box':
            from arena.grasp_scene import read_contact
            box = read_contact(self.env)
        return {side: {'force_n': forces[i],
                       'objects': ['box'] if box is not None and box[f'{side}_n'] >= TOUCH_N else []}
                for i, side in enumerate(('left', 'right'))}

    # ---- objects --------------------------------------------------------------------------
    def stage_bounds(self, path):
        import omni.usd
        from pxr import Usd, UsdGeom
        stage = omni.usd.get_context().get_stage()
        prim = stage.GetPrimAtPath(path)
        if not prim or not prim.IsValid():
            return None
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy])
        box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        return np.array(box.GetMin(), dtype=float), np.array(box.GetMax(), dtype=float)

    def oriented_bounds(self, path):
        """A prim's own box in the world: centre, yaw (degrees, of its x axis) and edge lengths along its own axes.
        The stage's axis-aligned box of a turned prim is larger than the prim: Arena turns the shelf by up to
        +-15 degrees per layout (deterministic_object_resets, yaw +-0.2618 rad), so the axis-aligned face is up to
        L/2 sin 15 = 0.25 m off the real one at the shelf's ends."""
        import omni.usd
        from pxr import Usd, UsdGeom
        prim = omni.usd.get_context().get_stage().GetPrimAtPath(path)
        if not prim or not prim.IsValid():
            return None
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy])
        bound = cache.ComputeWorldBound(prim)
        span = bound.GetRange()
        if span.IsEmpty():
            return None
        matrix = np.array(bound.GetMatrix(), dtype=float)   # row vectors: rows 0-2 are the prim's axes in the world
        low, high = np.array(span.GetMin(), dtype=float), np.array(span.GetMax(), dtype=float)
        axes = matrix[:3, :3]
        centre = ((low+high)/2)@axes+matrix[3, :3]
        size = (high-low)*np.linalg.norm(axes, axis=1)
        return {'center': centre.tolist(), 'yaw_deg': float(np.degrees(np.arctan2(axes[0, 1], axes[0, 0]))),
                'size': size.tolist()}

    def turned_box(self, path):
        """A prim's own box in the world (experiment 6, the DoubleDesk basket), from the world positions of its mesh
        points: the smallest-area rectangle around them on the floor plane (angles searched every 0.25 degrees, then
        refined to 0.01), with the height range. Centre, yaw of the rectangle's first edge (degrees, in [-45, 45)),
        edge lengths, and the axis-aligned box of the points (``axis_aligned``, to check against the stage's). Arena
        turns the basket by up to +-45 degrees per layout; the turn is not all on the basket prim's own transform."""
        import omni.usd
        from pxr import Usd, UsdGeom
        prim = omni.usd.get_context().get_stage().GetPrimAtPath(path)
        if not prim or not prim.IsValid():
            return None
        cache, points = UsdGeom.XformCache(Usd.TimeCode.Default()), []
        for part in Usd.PrimRange(prim):
            if not part.IsA(UsdGeom.Mesh) or UsdGeom.Imageable(part).ComputeVisibility() == UsdGeom.Tokens.invisible:
                continue
            local = UsdGeom.Mesh(part).GetPointsAttr().Get()
            if not local:
                continue
            matrix = np.array(cache.GetLocalToWorldTransform(part), dtype=float)
            local = np.asarray(local, dtype=float)
            points.append(local@matrix[:3, :3]+matrix[3, :3])
        if not points:
            return None
        points = np.concatenate(points)
        xy = points[:, :2]

        def area(deg):
            c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
            u, v = xy@[c, s], xy@[-s, c]
            return (u.max()-u.min())*(v.max()-v.min())
        best = min(np.arange(-45., 45., .25), key=area)
        best = float(min(np.arange(best-.25, best+.25, .01), key=area))
        c, s = np.cos(np.radians(best)), np.sin(np.radians(best))
        u, v = xy@[c, s], xy@[-s, c]
        mid_u, mid_v = (u.max()+u.min())/2, (v.max()+v.min())/2
        centre = [mid_u*c-mid_v*s, mid_u*s+mid_v*c, float((points[:, 2].max()+points[:, 2].min())/2)]
        return {'center': [float(centre[0]), float(centre[1]), centre[2]], 'yaw_deg': best,
                'size': [float(u.max()-u.min()), float(v.max()-v.min()), float(points[:, 2].max()-points[:, 2].min())],
                'axis_aligned': [points.min(0).tolist(), points.max(0).tolist()], 'points': int(len(points))}

    def board_levels(self, path, gap_m=.05):
        """World heights (bottom, top) of the slabs of a mesh made of horizontal boards (the shelf's boards are one
        mesh), from its vertices: consecutive vertex heights more than ``gap_m`` apart separate two slabs."""
        import omni.usd
        from pxr import Usd, UsdGeom
        prim = omni.usd.get_context().get_stage().GetPrimAtPath(path)
        if not prim or not prim.IsValid() or not prim.IsA(UsdGeom.Mesh):
            return []
        points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float)
        world = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()), dtype=float)
        z = np.sort((points@world[:3, :3]+world[3, :3])[:, 2])
        cuts = np.where(np.diff(z) > gap_m)[0]
        starts, ends = np.r_[0, cuts+1], np.r_[cuts, len(z)-1]
        return [[float(z[a]), float(z[b])] for a, b in zip(starts, ends)]

    def turned_box_sizes(self, paths):
        """Edge lengths of turned box-shaped prims that share one asset (VisionNavi's three slabs, three crates).

        The stage reports a turned prim's axis-aligned world box, larger than the prim: a slab of 2.0 x 0.4 m
        turned -42.5 degrees reads 1.74 x 1.65 m. That box is the slab turned by the prim's own world yaw, so
        (a, b) = (L|c| + W|s|, L|s| + W|c|) is solved for (L, W) on the prim whose yaw separates them best
        (|c^2 - s^2| largest), and the result applies to every prim of the asset. Near 45 degrees the two cannot
        be told apart; if no prim is better than that the world boxes are kept (conservative)."""
        import omni.usd
        from pxr import Usd, UsdGeom
        stage = omni.usd.get_context().get_stage()
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy])
        boxes, best = {}, None
        for path in paths:
            prim = stage.GetPrimAtPath(path)
            if not prim or not prim.IsValid():
                continue
            box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
            size = np.array(box.GetMax(), dtype=float)-np.array(box.GetMin(), dtype=float)
            world = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()), dtype=float)
            yaw = float(np.arctan2(world[0, 1], world[0, 0]))       # row vectors: the first row is the prim's x axis
            c, s_ = abs(np.cos(yaw)), abs(np.sin(yaw))
            boxes[path] = {'world_box_m': size.tolist(), 'stage_yaw_deg': float(np.degrees(yaw))}
            if best is None or abs(c*c-s_*s_) > best[0]:
                best = (abs(c*c-s_*s_), c, s_, size)
        if best is None:
            return {}, boxes
        if best[0] < .3:
            return {p: b['world_box_m'] for p, b in boxes.items()}, boxes
        _, c, s_, (a, b, h) = best
        length, width = (a*c-b*s_)/(c*c-s_*s_), (b*c-a*s_)/(c*c-s_*s_)
        if not (0. < width <= length <= max(a, b)+1e-6):
            return {p: b_['world_box_m'] for p, b_ in boxes.items()}, boxes
        return {p: [float(length), float(width), float(h)] for p in boxes}, boxes

    def parts(self, root, depth=None):
        """Axis-aligned bounds of every prim under ``root`` (``depth`` levels down only, if given), and whether it has
        physics collision applied (``collision``; its approximation when it does)."""
        import omni.usd
        from pxr import Usd, UsdGeom, UsdPhysics
        stage = omni.usd.get_context().get_stage()
        top = stage.GetPrimAtPath(root)
        if not top or not top.IsValid():
            return []
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy])
        out, base = [], str(top.GetPath()).count('/')
        for prim in Usd.PrimRange(top):
            level = str(prim.GetPath()).count('/')-base
            if level == 0 or (depth is not None and level > depth):
                continue
            box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
            if box.IsEmpty():
                continue
            low, high = np.array(box.GetMin(), dtype=float), np.array(box.GetMax(), dtype=float)
            entry = {'path': str(prim.GetPath()), 'name': prim.GetName(), 'min': low.tolist(), 'max': high.tolist(),
                     'collision': bool(prim.HasAPI(UsdPhysics.CollisionAPI))}
            if entry['collision'] and prim.HasAPI(UsdPhysics.MeshCollisionAPI):
                entry['approximation'] = str(UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get())
            if entry['collision']:
                enabled = UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
                entry['collision_enabled'] = None if enabled is None else bool(enabled)
            out.append(entry)
        return out

    def static_objects(self):
        """Fixed scenery, read once after the episode's reset placed it."""
        if self.static is not None:
            return self.static
        objects, extra = [], {'room_assets': self.parts('/World/envs/env_0/Room/Assets', depth=1)}
        # Where Arena's own seeding put the objects, read with the recorder's function (recorder's frame), so an
        # official evaluation episode can be checked against experiment 2's layout-applied.json read-back.
        try:
            from common_env_objects import collect_recordable_env_object_states, get_current_episode_object_seed_info
            states = collect_recordable_env_object_states(self.env, self.env.cfg)
            extra['layout_readback'] = {k: {'position': np.asarray(v['position'], dtype=float).reshape(-1)[:3].tolist(),
                                            'orientation': np.asarray(v['orientation'], dtype=float).reshape(-1)[:4].tolist()}
                                        for k, v in states.items() if v is not None}
            extra['object_seed_info'] = json.loads(json.dumps(get_current_episode_object_seed_info(self.env.cfg), default=str))
        except Exception as error:   # recorder helpers missing: the run goes on without the read-back
            extra['layout_readback_error'] = repr(error)
        if self.task == 'pp_box':
            scene = json.loads((self.run/'grasp-scene.json').read_text())
            table = next(c for c in scene['colliders_near_box'] if 'PackingTable' in c['path'])
            objects.append(region('table', table['min'], table['max'], top_z=table['max'][2]))
            surfaces = self.rewards._get_shelf_support_surfaces_world(self.env)[0]
            base = min(s[4] for s in surfaces)
            target_top = base+self.rewards._SHELF_ACTIVE_LAYER_Z_FROM_BASE_M
            widest = max(surfaces, key=lambda s: (s[1]-s[0])*(s[3]-s[2]))
            parts = self.parts('/World/envs/env_0/Shelf')
            # The shelf asset's frame and its boards (one mesh with every board): their own turned boxes, and how
            # much room there is between the target board and the underside of the board above it.
            frame = next((p['path'] for p in parts if p['name'].endswith('_Frame') and p['collision']), None)
            boards = next((p['path'] for p in parts if p['name'].endswith('_Shelf') and p['collision']), None)
            above = [b for b, _ in (self.board_levels(boards) if boards else []) if b > target_top+.01]
            shelf = self.stage_bounds('/World/envs/env_0/Shelf')
            if shelf is not None:
                objects.append(region('shelf', *shelf, oriented=self.oriented_bounds(frame) if frame else None,
                                      note='oriented: the frame as turned in the world; boxes go in through its long sides'))
            objects.append(region('shelf_target_layer', [widest[0], widest[2], target_top], [widest[1], widest[3], target_top],
                note='place the box so that its centre is over this area and its bottom rests at top z',
                oriented=self.oriented_bounds(boards) if boards else None,
                clear_height_m=(min(above)-target_top) if above else None))
            extra.update({'shelf_parts': parts,
                          'shelf_board_levels': self.board_levels(boards) if boards else [],
                     'shelf_support_surfaces': [list(s) for s in surfaces], 'shelf_base_top_z': base,
                     'shelf_target_top_z': target_top, 'box_size_m': list(self.rewards._BOX_SIZE_M)})
        elif self.task == 'vision_navi':
            # Arena's own target region (the yellow box, else the target sign's ring) and the six laid-out obstacles.
            region_kind, values = self.rewards._get_stage_target_regions_world(
                self.env, self.rewards._get_target_positions(self.env))[0]
            if region_kind == 'circle':
                cx, cy, r = values
                objects.append(region('target', [cx-r, cy-r, 0.], [cx+r, cy+r, 0.], shape='circle', radius=r,
                                      note='stand with both feet inside this circle'))
            else:
                x0, x1, y0, y1 = values[:4]
                objects.append(region('target', [x0, y0, 0.], [x1, y1, 0.], shape='box', note='stand with both feet inside this area'))
            # The obstacles are rigid bodies placed by the episode's layout through physics, so the stage's boxes are
            # stale: only their sizes are taken from the stage, their poses come with the moving objects (movable()).
            sizes, raw = {}, {}
            for asset in ('Obstacle01', 'Obstacle02'):
                paths = [f'/World/envs/env_0/{name}' for name in NAVI_OBSTACLES if name.startswith(asset)]
                solved, seen = self.turned_box_sizes(paths)
                for path, size in solved.items():
                    name = path.rsplit('/', 1)[1]
                    key = 'obstacle_'+name[8:10]+'_'+name[-1].lower()
                    sizes[key], raw[key] = size, seen[path]
            extra.update({'target_region': [region_kind, list(values)], 'obstacle_sizes_m': sizes,
                          'obstacle_stage_boxes': raw})
        elif self.task == 'dd_basket':
            self.desk_objects(objects, extra)
        else:
            seat = self.rewards._get_sofa_seat_boxes_world(self.env)[0]
            if seat is None:
                raise RuntimeError('Arena found no sofa seat on the stage')
            x0, x1, y0, y1, z0, z1 = seat
            objects.append(region('sofa_seat', [x0, y0, z0], [x1, y1, z1], top_z=z1))
            extra.update({'seat_box_world': list(seat), 'sit_bodies': list(HIP_BODIES)})
            # Furniture within 3 m of the seat, as obstacles (names from the scene file).
            centre = np.array([(x0+x1)/2, (y0+y1)/2])
            for part in extra['room_assets']:
                low, high = np.array(part['min']), np.array(part['max'])
                size = high-low
                if np.linalg.norm((low[:2]+high[:2])/2-centre) <= 3. and size[2] > .1 and max(size[:2]) < 4.:
                    objects.append(region(part['name'], low, high, kind_of='furniture'))
            for key in ('carton_obstacle_01', 'carton_obstacle_02'):
                bounds = self.stage_bounds(f'/World/envs/env_0/{"CartonObstacle0" + key[-1]}')
                if bounds is not None:
                    extra[f'{key}_size_m'] = (bounds[1]-bounds[0]).tolist()
        # The walls: the baseboard runs along them, so its box is the walkable floor (VisionNavi 92000: a route
        # that ignored it squeezed between an obstacle and the east wall, and the right hand kept hitting the wall).
        board = next((p for p in extra['room_assets'] if p['name'] == 'baseboard'), None)
        if board is not None:
            objects.append(region('room_floor', board['min'][:2]+[0.], board['max'][:2]+[0.], kind_of='walls',
                                  note='the walls run along the edges of this area; the robot must stay inside it'))
        self.static = (objects, extra)
        return self.static

    # ---- DoubleDesk (experiment 6) ------------------------------------------------------------
    def desk_objects(self, objects, extra):
        """The basket (as turned), Arena's goal box(es), and the two tables: every collision prim of the room whose top
        is at table height (0.70-0.80 m) with a footprint of at least 0.4 m each way, the one under (or nearest) the
        hammer named hammer_table and the one under the basket basket_table. Read once, after the reset placed them."""
        from pxr import Usd, UsdPhysics
        import omni.usd
        origin = self.env.scene.env_origins[0].detach().cpu().numpy().astype(float)
        goals = [list(map(float, b)) for b in self.rewards._get_goal_boxes_local(self.env)]
        for i, (x0, x1, y0, y1, z0, z1) in enumerate(goals):
            objects.append(region('basket_goal' if i == 0 else f'basket_goal_{i}', origin+[x0, y0, z0], origin+[x1, y1, z1],
                                  note='Arena counts the task done while the hammer centre of mass is inside this box'))
        basket = self.stage_bounds('/World/envs/env_0/Basket')
        # oriented_bounds read the basket as not turned (0 degrees, the axis-aligned size) on the first runs
        # (2026-12-11), while its axis-aligned box grew with Arena's turn; turned_box reads it from the mesh points.
        oriented, extra['basket_oriented_bounds'] = self.turned_box('/World/envs/env_0/Basket'), self.oriented_bounds('/World/envs/env_0/Basket')
        if oriented is not None and basket is not None:
            extra['basket_turned_check'] = {'axis_aligned_from_turned_box': oriented.pop('axis_aligned'), 'mesh_points': oriented.pop('points'),
                                            'stage_axis_aligned': [list(basket[0]), list(basket[1])]}
        if basket is not None:
            objects.append(region('basket', *basket, oriented=oriented,
                                  note='oriented: the basket as turned in the world (centre, yaw of its x axis, edge lengths)'))
        tables, room = [], self.parts('/World/envs/env_0/Room')
        # development 2026-12-11: carrying, the robot sagged and lunged near pelvis y -1.6 between the tables in three
        # runs; record every room part with collision below 0.5 m that reaches into the floor between the tables
        extra['corridor_parts'] = [{k: part[k] for k in ('path', 'min', 'max', 'collision', 'approximation', 'collision_enabled')
                                    if k in part} for part in room
                                   if part['collision'] and part['min'][2] < .5 and part['min'][0] < -1.2 and part['max'][0] > -3.9
                                   and part['min'][1] < -.35 and part['max'][1] > -2.95][:80]
        for part in room:
            low, high = np.asarray(part['min']), np.asarray(part['max'])
            size = high-low
            if part['collision'] and .70 <= high[2] <= .80 and size[2] > .4 and min(size[:2]) >= .4 and max(size[:2]) < 4.:
                tables.append(part)
        # nested prims of one table: keep the largest footprint among those that overlap
        tables.sort(key=lambda t: -(t['max'][0]-t['min'][0])*(t['max'][1]-t['min'][1]))
        kept = []
        for t in tables:
            if not any(t['min'][0] >= k['min'][0]-.01 and t['max'][0] <= k['max'][0]+.01 and t['min'][1] >= k['min'][1]-.01
                       and t['max'][1] <= k['max'][1]+.01 for k in kept):
                kept.append(t)
        hammer = self.env.scene['object_l'].data.root_com_pos_w[0].detach().cpu().numpy().astype(float)
        centre = (np.asarray(basket[0])+np.asarray(basket[1]))/2 if basket is not None else None
        named = {}
        for name, point in (('hammer_table', hammer), ('basket_table', centre)):
            if point is None or not kept:
                continue
            gap = lambda t: float(np.linalg.norm(np.maximum(0., np.maximum(np.asarray(t['min'][:2])-point[:2],
                                                                            point[:2]-np.asarray(t['max'][:2])))))
            best = min(kept, key=gap)
            named[name] = best
            objects.append(region(name, best['min'], best['max'], top_z=best['max'][2], path=best['path']))
        stage = omni.usd.get_context().get_stage()
        rigid = [str(q.GetPath()) for q in Usd.PrimRange(stage.GetPrimAtPath('/World/envs/env_0/Basket'))
                 if q.HasAPI(UsdPhysics.RigidBodyAPI)]
        scene = json.loads((self.run/'hammer-scene.json').read_text()) if (self.run/'hammer-scene.json').exists() else {}
        extra.update({'goal_boxes_local': goals, 'goal_source': getattr(self.env, '_ppdd_goal_boxes_source', None),
                      'env_origin': origin.tolist(), 'table_candidates': kept, 'basket_rigid_bodies': rigid,
                      'ground_drop_z': float(self.rewards._DEFAULT_TABLE_SURFACE_Z-.30),
                      'hammer_local_bounds': scene.get('hammer_local_bounds'), 'hammer_body': scene.get('hammer_body')})

    def hammer(self):
        """The hammer: centre of mass as Arena reads it ('position'), the body frame ('link_position'), its turn."""
        data = self.env.scene['object_l'].data
        cpu = lambda x: x[0].detach().cpu().numpy().astype(float)
        quat = cpu(data.root_quat_w)
        bounds = self.static_objects()[1].get('hammer_local_bounds') if self.static is not None else None
        size = (np.asarray(bounds[1])-np.asarray(bounds[0])).tolist() if bounds else None
        return [{'name': 'hammer', 'kind': 'object', 'position': cpu(data.root_com_pos_w).tolist(),
                 'link_position': cpu(data.root_pos_w).tolist(), 'yaw_deg': yaw_deg(quat), 'quat_wxyz': quat.tolist(),
                 'size': size, 'note': 'size: along its own x, y (the handle runs along +y, head at +y), z'}]

    def dd_success(self):
        """Arena's DoubleDesk success as its reward computes it (mdp/rewards.py compute_reward, default margin): the
        hammer's centre of mass inside a goal box and not below the table top by more than 0.30 m."""
        r = self.rewards
        com = self.env.scene['object_l'].data.root_com_pos_w
        inside = r._in_any_goal_region(self.env, com[:, 0], com[:, 1], com[:, 2], goal_boxes_local=r._get_goal_boxes_local(self.env))
        ground = com[:, 2] < (r._DEFAULT_TABLE_SURFACE_Z-.30)
        return bool((inside & ~ground)[0].item())

    def movable(self):
        if self.task == 'dd_basket':
            return self.hammer()
        out = []
        keys = {'pp_box': ['box'], 'sit_sofa': ['carton_obstacle_01', 'carton_obstacle_02'],
                'vision_navi': [f'obstacle_0{i}_{c}' for i in (1, 2) for c in 'abc']}.get(self.task, [])
        for key in keys:
            if key not in self.env.scene.keys():
                continue
            data = self.env.scene[key].data
            pos = data.root_com_pos_w[0].detach().cpu().numpy() if key == 'box' else data.root_pos_w[0].detach().cpu().numpy()
            quat = data.root_quat_w[0].detach().cpu().numpy()
            extra = self.static_objects()[1]
            size = (list(self.rewards._BOX_SIZE_M) if key == 'box'
                    else extra.get(f'{key}_size_m') or extra.get('obstacle_sizes_m', {}).get(key))
            entry = {'name': key, 'kind': 'object', 'position': pos.tolist(), 'yaw_deg': yaw_deg(quat),
                     'quat_wxyz': quat.tolist(), 'size': size}
            if key.startswith('obstacle_') and size is not None:
                # Conservative axis-aligned box whatever the yaw, so a route planner can test height and footprint.
                half = np.array([max(size[:2])/2, max(size[:2])/2, size[2]/2])
                entry.update(min=(pos-half).tolist(), max=(pos+half).tolist())
            out.append(entry)
        return out

    def truth(self):
        objects, extra = self.static_objects()
        truth = {'frame': 'world: x, y on the floor, z up, metres; yaw counter-clockwise from +x',
                 'time': float(self.env.sim.current_time), 'objects': self.movable()+objects}
        if not (self.run/'loop'/'scene.json').exists():
            (self.run/'loop'/'scene.json').write_text(json.dumps({'task': self.task, **truth, **extra}, indent=1))
        return truth

    # ---- camera ---------------------------------------------------------------------------
    def capture(self):
        """One RGB image of this paused instant (``arena/vlm_capture`` without the depth image, which this
        mode does not enable), with the camera's pose; one file per decision."""
        name = os.environ.get('COMMAND_CAMERA', 'front_camera')
        camera = self.env.scene[name]
        camera.cfg.update_latest_camera_pose = True
        self.env.sim.forward()
        for _ in range(6):
            self.env.sim.render()
        camera.reset()
        camera.update(0., force_recompute=True)
        data = camera.data
        cpu = lambda x: x[0].detach().cpu().numpy().copy()
        path = self.run/'loop'/f'capture-{self.captures:03d}.npz'
        now = float(self.env.sim.current_time)
        extra = self.vision_extras(camera, data, cpu) if os.environ.get('COMMAND_VISION') == '1' else {}
        np.savez_compressed(path, rgb=cpu(data.output['rgb'])[..., :3], K=cpu(data.intrinsic_matrices),
                            camera_position=cpu(data.pos_w), camera_rotation=rotation_wxyz(cpu(data.quat_w_ros)),
                            time=now, camera_name=name, camera_convention='ros_optical', **extra)
        self.captures += 1
        return {'capture_path': str(path), 'time': now, 'camera_name': name}

    def vision_extras(self, camera, data, cpu):
        """Experiment 5's "see the positions yourself" cell (``COMMAND_VISION=1``, set by the launcher only for a
        commander with ``vision``): the depth image and the camera's pose at this instant. The pose the camera itself
        reports (``pos_w`` / ``quat_w_ros``) stays at the spawn pose while the robot moves (seen in the logs; see also
        ``pointing_capture.camera_mount``), so the pose here is the measured pose of the body the camera hangs on
        (``d435_link``, else ``torso_link``) times the camera's fixed offset from that body, read once from the scene
        description (both prims at the same instant, so the ratio is the mount). Only the robot's own state is used."""
        robot = self.env.scene['robot']
        if getattr(self, 'camera_mount', None) is None:
            import omni.usd
            from pxr import Usd, UsdGeom
            stage = omni.usd.get_context().get_stage()
            body = 'd435_link' if 'd435_link' in self.body_names else 'torso_link'
            cache = UsdGeom.XformCache(Usd.TimeCode.Default())
            world = lambda p: np.array(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(p)), dtype=float).T
            T_body = world(f'/World/envs/env_0/Robot/{body}')
            T_cam = world(camera.cfg.prim_path.replace('env_.*', 'env_0'))
            for T in (T_body, T_cam):          # drop any scale
                T[:3, :3] /= np.linalg.norm(T[:3, :3], axis=0, keepdims=True)
            rel = np.linalg.inv(T_body) @ T_cam
            # USD cameras look along -z with +y up; ROS optical: +z forward, +y down, +x right.
            rel[:3, :3] = rel[:3, :3] @ np.diag([1., -1., -1.])
            self.camera_mount = {'body': body, 'index': self.body_names.index(body), 'relative': rel}
            (self.run/'loop'/'camera_mount.json').write_text(json.dumps(
                {'body': body, 'relative': rel.tolist(), 'camera_prim': camera.cfg.prim_path}, indent=1))
        m = self.camera_mount
        state = robot.data.body_state_w[0, m['index'], :7].detach().cpu().numpy().astype(float)
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = rotation_wxyz(state[3:7]), state[:3]
        live = T @ m['relative']
        out = {'camera_position_live': live[:3, 3], 'camera_rotation_live': live[:3, :3],
               'camera_pose_body': m['body']}
        if 'distance_to_image_plane' in data.output:
            out.update(depth=cpu(data.output['distance_to_image_plane']).squeeze(-1).astype(np.float32),
                       depth_kind='distance_to_image_plane')
        return out

    # ---- step 4: the box fixed to the hands --------------------------------------------------
    def attach_state(self):
        data = self.env.scene['robot'].data
        root = data.root_state_w[0].detach().cpu().numpy()
        wrists = data.body_pos_w[0, self.wrist_ids].detach().cpu().numpy()
        box = self.env.scene['box'].data
        cpu = lambda x: x[0].detach().cpu().numpy().astype(float)
        # the centre (root_com_pos_w, as movable() reports it and the judge reads it) for the region; the link frame
        # (root_pos_w, which the pose write sets) for the fixed offset
        return root, wrists, cpu(box.root_com_pos_w), cpu(box.root_pos_w), cpu(box.root_quat_w)

    def in_grasp_region(self, wrists, box_pos, box_quat, heading_deg):
        """Each measured wrist against the judge's link-2 position ranges (kimodo_vla/agent/judge.py judge_box)."""
        from kimodo_vla.agent.judge import wrist_in_box_frame
        rule = self.attach_rule
        half = rule['box_size_m']/2
        relative = np.radians(((yaw_deg(box_quat)-heading_deg)+45.) % 90.-45.)
        extent = half*(abs(np.cos(relative))+abs(np.sin(relative)))
        checks = {}
        for side, wrist, sign in (('left', wrists[0], 1.), ('right', wrists[1], -1.)):
            p = wrist_in_box_frame(wrist, box_pos, heading_deg)
            checks[side] = {'face_gap_m': float(sign*p[1]-extent), 'along_m': float(p[0]), 'height_m': float(p[2])}
        ok = all(rule['grasp_face_gap_m'][0] <= c['face_gap_m'] <= rule['grasp_face_gap_m'][1]
                 and rule['grasp_forward_m'][0] <= c['along_m'] <= rule['grasp_forward_m'][1]
                 and rule['grasp_height_m'][0] <= c['height_m'] <= rule['grasp_height_m'][1] for c in checks.values())
        return ok, checks

    def attach_log(self, row):
        with (self.run/'loop'/'attach.jsonl').open('a') as f:
            f.write(json.dumps({'time': float(self.env.sim.current_time), **row})+'\n')

    def apply_attach(self):
        if self.attach_rule is None:
            return
        closed = bool(self.provider._left_hand_binary_state) and bool(self.provider._right_hand_binary_state)
        root, wrists, box_centre, box_pos, box_quat = self.attach_state()
        heading = yaw_deg(root[3:7])
        yaw = rotation_wxyz(root[3:7])
        c, s_ = yaw[0, 0], yaw[1, 0]
        norm = max(np.hypot(c, s_), 1e-9)
        turn = np.array([[c/norm, -s_/norm, 0.], [s_/norm, c/norm, 0.], [0., 0., 1.]])   # heading only
        middle = wrists.mean(axis=0)
        if self.attached is not None and not closed:
            self.attached = None
            self.attach_log({'event': 'released', 'box_position': box_centre.tolist()})
        if self.attached is None and closed and not self.were_closed:
            ok, checks = self.in_grasp_region(wrists, box_centre, box_quat, heading)
            self.attach_log({'event': 'attached' if ok else 'closed outside the region', 'checks': checks,
                             'box_position': box_centre.tolist(), 'wrists': wrists.tolist()})
            if ok:
                self.attached = {'offset': turn.T@(box_pos-middle), 'rotation': turn.T@rotation_wxyz(box_quat)}
        self.were_closed = closed
        if self.attached is not None:
            import torch
            position = middle+turn@self.attached['offset']
            quat = matrix_to_wxyz(turn@self.attached['rotation'])
            box = self.env.scene['box']
            device = box.data.root_pos_w.device
            pose = torch.tensor([[*position, *quat]], dtype=torch.float32, device=device)
            write_pose = getattr(box, 'write_root_link_pose_to_sim', None) or box.write_root_pose_to_sim
            write_velocity = getattr(box, 'write_root_com_velocity_to_sim', None) or box.write_root_velocity_to_sim
            write_pose(pose)
            write_velocity(torch.zeros((1, 6), dtype=torch.float32, device=device))

    # ---- every control step ---------------------------------------------------------------
    def after_step(self):
        env = self.env
        data = env.scene['robot'].data
        root = data.root_state_w[0].detach().cpu().numpy()
        tilt = float(np.degrees(np.arccos(np.clip(rotation_wxyz(root[3:7])[2, 2], -1, 1))))
        sensor = env.scene.sensors['contact_forces']
        hip, other = classify_contacts(self.sensor_names, sensor.data.net_forces_w[0].detach().cpu().numpy())
        row = {'time': float(env.sim.current_time), 'root_pos': root[:3].tolist(), 'root_quat': root[3:7].tolist(),
               'tilt_deg': tilt, 'fallen': bool(root[2] < FALL_HEIGHT_M or tilt > FALL_TILT_DEG),
               'wrist_pos': data.body_pos_w[0, self.wrist_ids].detach().cpu().numpy().tolist(),
               'wrist_quat': data.body_quat_w[0, self.wrist_ids].detach().cpu().numpy().tolist(),
               'hands_closed': [bool(self.provider._left_hand_binary_state), bool(self.provider._right_hand_binary_state)],
               'hip_contact_n': hip, 'other_contacts_n': other,
               'objects': [{k: o[k] for k in ('name', 'position', 'yaw_deg', 'quat_wxyz')} for o in self.movable()]}
        if self.task == 'pp_box':
            from arena.grasp_scene import read_contact
            box = read_contact(env)
            row['box_contact'] = {k: box[k] for k in ('left_n', 'right_n', 'robot_other_n', 'external_n')}
            if self.attach_rule is not None:
                row['attached'] = self.attached is not None
        if self.task == 'dd_basket':
            from arena.hammer_scene import read_contact as read_hammer
            hammer = read_hammer(env)
            row['hammer_contact'] = {k: hammer[k] for k in ('left_n', 'right_n', 'robot_other_n', 'external_n')}
            from arena.hammer_scene import read_bar
            bar = read_bar(env)
            if bar is not None:
                row['bar_contact'] = bar
        if self.contacts_on:
            forces = self.hand_forces()
            row['hand_force_n'] = forces
            if self.guard is not None:
                provider = self.provider
                closed = [bool(provider._left_hand_binary_state), bool(provider._right_hand_binary_state)]
                measured = data.joint_pos[0, provider._sonic_idx].detach().cpu().numpy()
                stops = self.guard.observe(row['time'], provider._kvla_active, closed, forces, measured, row['wrist_pos'])
                if stops:
                    # HEFT tracks a frame some steps behind: hold the arm in the frames already decoded, and in the
                    # reference reported back (the next command plans from where the arm stopped)
                    sides = [e['side'] for e in stops]
                    frames = list(getattr(provider, '_heft_frames', []))
                    first = max(0, len(frames)-1-getattr(provider, '_heft_lag', 0))
                    held = [f[2] for f in frames[first:]]
                    for payload in (provider._raw_pose_payload, provider._latest_pose_payload):
                        if isinstance(payload, dict) and 'joint_pos' in payload:
                            joints = np.array(payload['joint_pos'], dtype=np.float32).reshape(-1)
                            self.guard.hold_frames(sides, [joints], self.guard_names())
                            payload['joint_pos'] = joints.reshape(np.shape(payload['joint_pos']))
                    self.guard.hold_frames(sides, held, self.guard_names())
                row['guard_stopped'] = self.guard.stopped
        if self.count % SUCCESS_EVERY == 0:
            self.last_success = (self.dd_success() if self.task == 'dd_basket'
                                 else bool(self.rewards.compute_success_mask(env)[0].item()))
            row['arena_success'] = self.last_success
        self.count += 1
        self.steps.write(json.dumps(row)+'\n')

    def guard_names(self):
        names = list(self.env.scene['robot'].joint_names)
        return [names[i] for i in self.provider._sonic_idx.detach().cpu().numpy().tolist()]

    def stop(self):
        controller = getattr(self.env, 'kvla_controller', None)
        if controller is not None:
            controller.is_running = False


def install_close_amount(provider, amounts):
    """``COMMAND_CLOSE_AMOUNT``: a closed hand goes ``amounts[side]`` of the way from Arena's open pose to its fist."""
    apply = provider._apply_hand_binary_targets

    def partial(left_closed, right_closed):
        apply(left_closed, right_closed)
        for side, closed in (('left', left_closed), ('right', right_closed)):
            amount = amounts.get(side)
            if closed and amount is not None and float(amount) != 1.:
                opened = np.asarray(provider._get_hand_pose_from_binary(side, False))
                fist = np.asarray(provider._get_hand_pose_from_binary(side, True))
                getattr(provider, f'_{side}_hand_target')[:] = opened+float(amount)*(fist-opened)
    provider._apply_hand_binary_targets = partial


def install_command_hooks():
    """Wrap the bridge's provider: objects and captures on requests, one record per step, stop on 'end'."""
    task = os.environ['COMMAND_TASK']
    factory = importlib.import_module('action_provider.create_action_provider')
    inner = factory.create_action_provider

    def create(env, args):
        provider = inner(env, args)
        amounts = json.loads(os.environ.get('COMMAND_CLOSE_AMOUNT') or 'null')
        if amounts:
            install_close_amount(provider, amounts)
        hooks = Hooks(env, provider, Path(os.environ['ORACLE_RUN']), task)
        client = provider._lerobot_http_client
        post, get_action = client._post_json, provider.get_action

        def wrapped_post(path, payload):
            if path == '/infer':
                payload['observation']['scene_truth'] = hooks.truth()
                if hooks.switches:
                    payload['observation']['hand_contact'] = hooks.hand_contact()
                if hooks.capture_next:
                    payload['observation']['vision'] = hooks.capture()
                    hooks.capture_next = False
            response = post(path, payload)
            if path == '/reset' and (response.get('switches') or {}) != hooks.switches:
                raise SystemExit(f"the loop's switches {response.get('switches')} differ from the simulator's {hooks.switches}")
            if path == '/infer' and hooks.guard is not None:
                # the command each row of this chunk belongs to, read off as HEFT decodes the rows (heft_bridge.py)
                provider._kvla_guard_tags.extend([(response.get('command_loop') or {}).get('active')]*len(response['action_chunk']))
            if path == '/infer':
                loop = response.get('command_loop') or {}
                hooks.capture_next = bool(loop.get('capture'))
                if loop.get('end'):
                    hooks.stop()
            return response

        def act(current_env):
            action = get_action(current_env)
            hooks.after_step()
            hooks.apply_attach()    # step 4 only (COMMAND_ATTACH); before the step the action is applied in
            return action

        client._post_json, provider.get_action = wrapped_post, act
        return provider
    factory.create_action_provider = create
    # The evaluation loop runs while its controller does; remember it so the loop's 'end' can stop it.
    control = importlib.import_module('layeredcontrol.robot_control_system')
    set_provider = control.RobotController.set_action_provider

    def remember(controller, provider):
        controller.env.kvla_controller = controller
        return set_provider(controller, provider)
    control.RobotController.set_action_provider = remember
