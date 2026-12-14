"""Experiment 3-10: SIMPLE's side of the command loop (``kimodo_vla/agent/loop.py``), as Arena's bridge is.

Runs in SIMPLE's environment (its ``.venv``), pure MuJoCo (Isaac Sim never imported), against a command-loop server
started separately in the policy environment:

    serve_oracle.py --command-loop exp10_harness.json --commander <name> --command-task simple_carry --tracker heft \\
        --run <run> --port <port> ...
    MUJOCO_GL=egl KVLA_HEFT_CHECKPOINT=<G1_Harness> <SIMPLE>/.venv/bin/python simple_bridge.py \\
        --data-dir <SIMPLE-eval task level dir> --episode N --run <run> --port <port>

The loop does what it does on Arena: the commander issues one of the seven commands at a time, the planner (HITCH,
``KinematicPlanner``) turns it into 40-d reference rows, and this process plays them. What this file does, step for
step as Arena's provider + ``arena/oracle_bridge.py`` + ``arena/heft_bridge.py`` + ``arena/command_loop.py`` do there:

  request   when the rows of the last reply are used up, POST /infer with every measured sample since the previous
            request (``oracle_history``: measured root, joints in G1 order, wrists, feet, the reference last decoded,
            the hand bits applied), the ground-truth objects (``scene_truth``) and, when the last reply asked for one,
            a head-camera capture of this instant (``vision``). The simulator waits for the reply (paused while the
            planner or the commander thinks).
  decode    each row as Arena's runtime (``vla_robot_current_local_runtime_v3.step``): root rotation = the episode's
            start heading x the row's 6-D rotation; root xy integrated from the robot's xy at the first row by the
            row's body-frame step (its z component from the height change); joints in G1 order; hand bits.
  track     HEFT tracks the frame decoded ``LAG`` = 8 control steps ago and reads the newer ones as its future (as
            ``heft_bridge``); joint PD at every physics step through SIMPLE's own ``decoupled_wbc`` action, HEFT's gains.
  hands     a hand bit >= 0.5 closes that Dex3 hand to the grip of ``simple_carry.CLOSED`` (the official demos'
            commanded grip); the left hand's grip is the right one mirrored (every sign flipped, as the joint ranges
            are; untested so far). Below 0.5 the hand opens (all 0).
  stop      the environment's own success check (``terminated``) or ``--max-steps`` control steps. A fall (pelvis
            below 0.4 m or the pelvis tilted more than 60 degrees, as Arena's command loop records it) is recorded with
            its first step, not a stop: the official evaluation has no such rule, and the prompt allows a pelvis height
            of 0.40 m (until 2026-12-12 a pelvis below 0.4 m stopped the episode). The official limit is 1200 (24 s); with a larger ``--max-steps`` the summary reports both
            readings (success by 1200 and by the larger limit). After the loop ends (``done`` or a budget) the
            reference is held and the episode runs on until one of these.

``--truth commander`` (default) puts the cracker box and the basket (pose and axis-aligned bounds) in ``scene_truth``,
which the loop shows the commander (the scripted check uses them). ``--truth log`` sends no objects, for a commander
that must see for itself; the poses still go to the step log.

Capture (``vision``): MuJoCo's own render of SIMPLE's head camera (``head_stereo_left``, on the torso link), RGB and
depth, ``--capture-size`` pixels, with the intrinsics and the camera pose (ROS optical convention, as Arena's
captures). With ``--isaac`` (the model cell, 2026-12-12): the colour image is Isaac's render of the same camera
(SIMPLE's ``mujoco_isaac`` mode, physics in MuJoCo; Isaac syncs and renders only at a capture), 640 x 360 with Isaac's
intrinsics, and MuJoCo renders the depth at the same size from Isaac's camera position (SIMPLE's USD robot mounts the
camera 1 cm lower than its MJCF; at the first capture MuJoCo's camera is moved there, a render-only setting); the
reported pose is that one.

Other SIMPLE tasks (``--env-id``, 2026-12-12): the three pick tasks (``G1WholebodyXMovePickTeleop-v0``, ...) run through
the same loop; there is no basket, so ``scene_truth`` has only the cracker box. Their official limit is the task's
``max_episode_steps`` (800) and the success rule the task's own (box lifted by ``success_criteria`` x 0.1 m); the
summary also reports when the box first rose 5 cm above where it started (the paper's wording, ``lift_5cm_step``).

Experiment 3-11 (all off by default; with all off nothing differs from before):
  ``--contact-guard-n N``  stop on contact (``kimodo_vla/agent/contact_guard.ContactGuard``): during a hand_pose an open
                    hand pressing on anything but the robot with more than N newtons keeps its arm where it measurably
                    is for the rest of the command; stops in ``loop/contact-guard.jsonl``. The server must run with the
                    same ``--contact-guard-n`` (checked at /reset).
  ``--grip-hold``   reports each hand's contacts to the loop (``hand_contact`` in the request; the planner's grip hold
                    reads it, never the commander). The server must run with ``--grip-hold``.
  ``--hand-force-log``  only logs each hand's contact force per step (no switch), for setting the threshold.
  With any of these, every ``bridge-steps.jsonl`` row has ``hand_force_n`` [left, right], ``hand_touch`` (the bodies each
  hand touches, the world body included) and ``guard_stopped`` (hands stopped by the guard). The loop's ``hand_contact``
  names only bodies that can move (a free joint: the box), so the grip hold never takes the table for a held object
  (2026-12-13: replaying the development episode BendPick demo 144, both closed fists on the table read as "holding"). The force of a hand: for each link under
  ``<side>_wrist_yaw_link``, the vector sum of its contact forces with bodies not of the robot (the floor and the tables
  are the world body), the norms summed over the links.
  ``--blank-capture``   a capture writes a 1 x 1 black image and no render (for a commander that needs the capture
                    hold but no image: the replay of experiment 3-11).
  ``--stop-after-loop-end-s S``  also stop S simulated seconds after the loop ended.

Writes in ``--run``: ``bridge-steps.jsonl`` (one row per control step), ``bridge-summary.json``; the loop's own log is
in ``<run>/loop/`` (written by the server).
"""
import argparse
import json
import os
import sys
import time
import urllib.request
from collections import deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import simple_heft as sh  # noqa: E402
from simple_carry import CLOSED  # noqa: E402
from kimodo_vla.controllers.heft import CHECKPOINT_ENV, HeftTracker, Reference, reorder  # noqa: E402
from kimodo_vla.core.types import G1_JOINT_NAMES  # noqa: E402

LAG = 8
SIDES = ('left', 'right')
FALL_M, FALL_TILT_DEG = 0.4, 60.
OFFICIAL_STEPS = 1200


def quat_to_matrix(q):
    w, x, y, z = np.asarray(q, float)/np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
                     [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
                     [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])


def matrix_to_quat(r):
    import mujoco
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(r, float).ravel())
    return q


def yaw_matrix(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])


def rot6d(a):
    """Rotation from the row's two first columns (indices 3:9, row-major [3, 2]), as ``demo_walks.rot6d_rows``."""
    a = np.asarray(a, float).reshape(3, 2)
    x = a[:, 0]/np.linalg.norm(a[:, 0])
    y = a[:, 1]-(x @ a[:, 1])*x
    y /= np.linalg.norm(y)
    return np.stack([x, y, np.cross(x, y)], axis=1)


class Decoder:
    """40-d rows -> world reference frames, as Arena's runtime integrates them."""

    def __init__(self):
        self.xy = self.z = self.heading = None

    def step(self, row, measured_xy, measured_quat):
        row = np.asarray(row, float)
        if self.xy is None:
            self.xy = np.asarray(measured_xy, float).copy()
            self.heading = yaw_matrix(sh.heading(measured_quat))
        rotation = self.heading @ rot6d(row[3:9])
        z = float(row[2])
        prev_z = z if self.z is None else self.z
        local = np.array([row[0], row[1], 0.])
        if abs(rotation[2, 2]) > 1e-6:
            local[2] = (z-prev_z-rotation[2, 0]*local[0]-rotation[2, 1]*local[1])/rotation[2, 2]
        self.xy = self.xy+(rotation @ local)[:2]
        self.z = z
        return np.r_[self.xy, z], matrix_to_quat(rotation), row[9:38].copy(), row[38:40].copy()


NO_PROXY = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def post(port, path, payload, timeout=900):
    data = json.dumps(payload).encode()
    request = urllib.request.Request(f'http://127.0.0.1:{port}{path}', data=data,
                                     headers={'Content-Type': 'application/json'})
    with NO_PROXY.open(request, timeout=timeout) as reply:   # the server is local: never through the box's proxy
        return json.loads(reply.read())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data-dir', help='SIMPLE-eval/<task>/dr-level-N (an official evaluation episode)')
    p.add_argument('--demo-dir', help="instead: the official demos' dataset (--episode = a demo's episode index)")
    p.add_argument('--episode', type=int, default=0)
    p.add_argument('--random-layout', type=int, default=None, metavar='SEED',
                   help="instead: a layout the task's own randomizer draws with this seed (development scenes for a "
                        'task with no demos)')
    p.add_argument('--run', type=Path, required=True, help='the run folder (the same as the server\'s --run)')
    p.add_argument('--port', type=int, required=True)
    p.add_argument('--seed', type=int, default=None, help='sent with /reset (the loop records it)')
    p.add_argument('--env-id', default=sh.ENV_ID, help='the SIMPLE environment (default: the cross-table carry)')
    p.add_argument('--max-steps', type=int, default=None, help="default: the task's official limit (1200 for the carry)")
    p.add_argument('--truth', choices=['commander', 'log'], default='commander')
    p.add_argument('--camera', default='head_stereo_left')
    p.add_argument('--capture-size', type=int, nargs=2, default=[640, 360], metavar=('W', 'H'))
    p.add_argument('--isaac', action='store_true', help='colour from Isaac (OMNI_KIT_ACCEPT_EULA, KVLA_RENDER_GPU)')
    p.add_argument('--contact-guard-n', type=float, default=None, help='experiment 3-11: stop on contact (newtons)')
    p.add_argument('--grip-hold', action='store_true', help='experiment 3-11: report hand contacts for the grip hold')
    p.add_argument('--hand-force-log', action='store_true', help='log the hands\' contact forces only')
    p.add_argument('--blank-capture', action='store_true', help='captures without an image (the replay)')
    p.add_argument('--stop-after-loop-end-s', type=float, default=None)
    a = p.parse_args()
    switches = {k: v for k, v in {'contact_guard_n': a.contact_guard_n, 'grip_hold': a.grip_hold}.items() if v}
    contacts_on = bool(switches) or a.hand_force_log
    if 'isaacsim' in sys.modules and not a.isaac:
        raise SystemExit('Isaac Sim is imported')
    os.environ.setdefault('MUJOCO_GL', 'egl')

    import gymnasium as gym
    import mujoco
    import simple.envs  # noqa: F401
    from simple.core.action import ActionCmd
    import restored_tasks
    if a.env_id == restored_tasks.ENV_ID:
        print('restored task', restored_tasks.ENV_ID, 'sha256', restored_tasks.register(), flush=True)

    if a.isaac:
        # Kit renders on the Vulkan device it picks, whatever CUDA_VISIBLE_DEVICES says: pin the physical card
        import simple.engines.isaac_app as isaac_app
        create = isaac_app.create_simulation_app

        def pinned(simulation_app, **kw):
            def make_app(app_cfg):
                return simulation_app({**app_cfg, 'active_gpu': int(os.environ['KVLA_RENDER_GPU']), 'multi_gpu': False})
            return create(make_app, **kw)
        isaac_app.create_simulation_app = pinned
    cfg = sh.sonic_config()
    if a.demo_dir:
        from simple.cli.render_decoupled_wbc import _load_episode_configs
        conf = _load_episode_configs(a.demo_dir)[a.episode]
        task_uid = gym.spec(a.env_id).kwargs['task']
        if conf.get('uid') != task_uid:
            raise ValueError(f"demo {a.episode} is not a {task_uid} episode ({conf.get('uid')})")
        fps = sh.RATE
    elif a.random_layout is not None:
        conf, fps = None, sh.RATE
    else:
        conf, fps = sh.load_episode(a.data_dir, a.episode)
    env = gym.make(a.env_id, sim_mode='mujoco_isaac' if a.isaac else 'mujoco', render_hz=fps, headless=True,
                   sonic_config=cfg)
    raw = env.unwrapped
    if conf is None:
        raw.reset(seed=a.random_layout)
    else:
        raw.reset(options={'state_dict': conf})
    if a.isaac:
        raw.render_isaac = False                # step MuJoCo only; Isaac syncs and renders at a capture
    official_steps = OFFICIAL_STEPS if a.env_id == sh.ENV_ID else int(raw.task.metadata['max_episode_steps'])
    if a.max_steps is None:
        a.max_steps = official_steps
    robot = raw.task.robot
    m, d = raw.mujoco.mjModel, raw.mujoco.mjData
    body_names = [m.joint(int(i)).name for i in robot.body_joint_index]
    tracker = HeftTracker(os.environ[CHECKPOINT_ENV], threads=2)
    spec = tracker.spec
    if spec.horizon != LAG or spec.control_hz != sh.RATE:
        raise ValueError(f'checkpoint horizon {spec.horizon} / rate {spec.control_hz} differ from the bridge')
    heft_names = list(spec.joint_names)
    cfg['MOTOR_KP'] = reorder(spec.kps, heft_names, body_names).tolist()
    cfg['MOTOR_KD'] = reorder(spec.kds, heft_names, body_names).tolist()
    if robot.sonic_config is not cfg:
        raise AssertionError('the robot holds another sonic_config')
    qadr = np.array([m.jnt_qposadr[m.joint(n).id] for n in heft_names])
    vadr = np.array([m.jnt_dofadr[m.joint(n).id] for n in heft_names])
    to_body = [heft_names.index(n) for n in body_names]
    g1_from_heft = [heft_names.index(n) for n in G1_JOINT_NAMES]
    heft_from_g1 = [list(G1_JOINT_NAMES).index(n) for n in heft_names]
    grips = {}
    for side in SIDES:
        names = [m.joint(int(i)).name for i in getattr(robot, f'{side}_hand_index')]
        lo, hi = m.jnt_range[[m.joint(n).id for n in names]].T
        sign = 1. if side == 'right' else -1.
        grips[side] = np.clip([sign*CLOSED[n.replace('left_', 'right_')] for n in names], lo, hi)
    wrist_ids = [m.body(f'{s}_wrist_yaw_link').id for s in SIDES]
    foot_ids = [m.body(f'{s}_ankle_roll_link').id for s in SIDES]
    box_id = m.body('cracker_box').id
    basket_id = m.body('brasket').id if a.env_id == sh.ENV_ID else None
    hand_bodies = {i for i in range(m.nbody) if 'hand' in m.body(i).name}
    robot_root = int(m.body_rootid[m.body('pelvis').id])

    def subtree(top):
        out = set()
        for i in range(m.nbody):
            j = i
            while j > 0 and j != top:
                j = int(m.body_parentid[j])
            if j == top:
                out.add(i)
        return out
    hand_trees = [subtree(m.body(f'{s}_wrist_yaw_link').id) for s in SIDES]
    movable = {m.body(b).name for b in range(1, m.nbody) if m.body_rootid[b] == b and m.body_jntnum[b] > 0
               and m.jnt_type[m.body_jntadr[b]] == mujoco.mjtJoint.mjJNT_FREE and b != robot_root}
    force6 = np.zeros(6)
    from kimodo_vla.agent.contact_guard import TOUCH_N, ContactGuard
    guard = (ContactGuard(a.contact_guard_n, G1_JOINT_NAMES, a.run/'loop'/'contact-guard.jsonl', dt=1/sh.RATE)
             if a.contact_guard_n else None)

    def hand_contact_state():
        """[left, right] contact force (N) with non-robot bodies, and the objects (root body names) each touches."""
        per = [{}, {}]
        objs = [{}, {}]
        for k in range(d.ncon):
            c = d.contact[k]
            b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
            for i in range(2):
                if b1 in hand_trees[i] and m.body_rootid[b2] != robot_root:
                    mine, other, sign = b1, b2, -1.
                elif b2 in hand_trees[i] and m.body_rootid[b1] != robot_root:
                    mine, other, sign = b2, b1, 1.
                else:
                    continue
                mujoco.mj_contactForce(m, d, k, force6)
                world = np.asarray(c.frame).reshape(3, 3).T @ force6[:3]
                per[i][mine] = per[i].get(mine, 0.)+sign*world
                name = m.body(int(m.body_rootid[other])).name or 'world'
                objs[i][name] = objs[i].get(name, 0.)+abs(float(force6[0]))
        forces = [float(sum(np.linalg.norm(v) for v in per[i].values())) for i in range(2)]
        touched = [sorted(n for n, f in objs[i].items() if f >= TOUCH_N) for i in range(2)]
        touch = {side: {'force_n': forces[i], 'objects': [n for n in touched[i] if n in movable], 'all': touched[i]}
                 for i, side in enumerate(SIDES)}
        return forces, touch
    camera_id = m.camera(a.camera).id
    mujoco.mj_forward(m, d)

    def aabb(root):
        lo_, hi_ = np.full(3, 1e9), np.full(3, -1e9)
        for g in range(m.ngeom):
            if m.body_rootid[m.geom_bodyid[g]] != root:
                continue
            c, hh = m.geom_aabb[g][:3], m.geom_aabb[g][3:]
            corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])*hh+c
            w = corners @ d.geom_xmat[g].reshape(3, 3).T+d.geom_xpos[g]
            lo_, hi_ = np.minimum(lo_, w.min(0)), np.maximum(hi_, w.max(0))
        return lo_, hi_

    def obj(name, body):
        lo_, hi_ = aabb(body)
        rotation = d.xmat[body].reshape(3, 3)
        return {'name': name, 'kind': 'object', 'position': d.xpos[body].tolist(),
                'yaw_deg': float(np.degrees(np.arctan2(rotation[1, 0], rotation[0, 0]))),
                'quat_wxyz': d.xquat[body].tolist(), 'min': lo_.tolist(), 'max': hi_.tolist()}

    def objects():
        return [obj('cracker_box', box_id)]+([obj('basket', basket_id)] if basket_id is not None else [])

    def hand_contacts():
        names = []
        for c in d.contact[:d.ncon]:
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if b1 in hand_bodies and m.body_rootid[b2] == box_id:
                names.append(m.body(b1).name)
            elif b2 in hand_bodies and m.body_rootid[b1] == box_id:
                names.append(m.body(b2).name)
        return sorted(set(names))

    renderer = None
    run = a.run
    (run/'loop').mkdir(parents=True, exist_ok=True)
    captures = []
    cam_shift = {}

    def capture(now):
        nonlocal renderer
        if a.blank_capture:
            path = run/'loop'/f'capture-{len(captures):03d}.npz'
            np.savez_compressed(path, rgb=np.zeros((1, 1, 3), np.uint8), time=now, camera_name=a.camera, renderer='blank')
            captures.append(str(path))
            return {'capture_path': str(path), 'time': now, 'camera_name': a.camera}
        width, height = a.capture_size
        if renderer is None:
            renderer = mujoco.Renderer(m, height, width)
        if a.isaac:
            raw.isaac.step(raw.mujoco)
            rgb = np.asarray(raw.isaac.render()[a.camera])[..., :3].copy()
            if rgb.shape[:2] != (height, width):
                raise ValueError(f'Isaac image {rgb.shape[:2]} is not {height} x {width}')
            if 'shift' not in cam_shift:
                isaac_cam = raw.isaac.cameras[a.camera]
                position, _ = isaac_cam.get_world_pose(camera_axes='ros')
                mujoco.mj_forward(m, d)
                torso = d.xmat[m.cam_bodyid[camera_id]].reshape(3, 3)
                cam_shift['shift'] = (torso.T @ (np.asarray(position, float)-d.cam_xpos[camera_id])).tolist()
                cam_shift['isaac_K'] = np.asarray(isaac_cam.get_intrinsics_matrix(), float).tolist()
                m.cam_pos[camera_id] += np.asarray(cam_shift['shift'])
                mujoco.mj_forward(m, d)
        else:
            renderer.update_scene(d, camera=camera_id)
            rgb = renderer.render().copy()
        renderer.enable_depth_rendering()
        renderer.update_scene(d, camera=camera_id)
        depth = renderer.render().astype(np.float32).copy()
        renderer.disable_depth_rendering()
        f = 0.5*height/np.tan(np.radians(m.cam_fovy[camera_id])/2)
        K = np.array([[f, 0, width/2], [0, f, height/2], [0, 0, 1.]])
        if a.isaac and not np.allclose(K, cam_shift['isaac_K'], atol=0.05):
            raise ValueError(f"intrinsics differ from Isaac's: {K.tolist()} vs {cam_shift['isaac_K']}")
        # MuJoCo cameras look along -z with y up; ROS optical: z forward, y down
        rotation = d.cam_xmat[camera_id].reshape(3, 3) @ np.diag([1., -1., -1.])
        path = run/'loop'/f'capture-{len(captures):03d}.npz'
        position = d.cam_xpos[camera_id].copy()
        # *_live: the names experiment 5's vision commander reads (there the camera's own reported pose stayed at
        # spawn); here the simulator's camera pose at this instant, the same values
        np.savez_compressed(path, rgb=rgb, depth=depth, K=K, camera_position=position, camera_rotation=rotation,
                            camera_position_live=position, camera_rotation_live=rotation, time=now, camera_name=a.camera,
                            camera_convention='ros_optical',
                            renderer='isaac rgb, mujoco depth' if a.isaac else 'mujoco')
        captures.append(str(path))
        return {'capture_path': str(path), 'time': now, 'camera_name': a.camera}

    decoder = Decoder()
    frames = deque(maxlen=LAG+1+spec.history)
    queue = deque()
    pending = []
    newest = None                       # (root pos, root quat, joints in G1 order): the reference last decoded
    hands = np.zeros(2)
    box_z0 = float(d.xpos[box_id][2])
    state = {'steps': 0, 'success_step': None, 'lift_5cm_step': None, 'max_lift': 0., 'min_z': 9., 'max_tilt': 0., 'fall_step': None, 'loop_end_step': None,
             'capture_next': False}
    timing, waits = [], []
    t0 = d.time
    steps_log = (run/'bridge-steps.jsonl').open('w')

    def sample():
        q = d.qpos[qadr].copy()
        joints = q[g1_from_heft]
        ref = newest or (d.qpos[:3].copy(), d.qpos[3:7].copy(), joints)
        return {'time': round(state['steps']/sh.RATE, 6), 'root_pos': d.qpos[:3].tolist(), 'root_quat': d.qpos[3:7].tolist(),
                'joints': joints.tolist(),
                'wrist_pos': d.xpos[wrist_ids].tolist(), 'wrist_rot': d.xmat[wrist_ids].reshape(2, 3, 3).tolist(),
                'foot_pos': d.xpos[foot_ids].tolist(), 'foot_rot': d.xmat[foot_ids].reshape(2, 3, 3).tolist(),
                'reference_root_pos': np.asarray(ref[0]).tolist(), 'reference_root_quat': np.asarray(ref[1]).tolist(),
                'reference_joints': np.asarray(ref[2]).tolist(),
                'box_pos': d.xpos[box_id].tolist(), 'box_quat': d.xquat[box_id].tolist(),
                'gripper_command': [int(h >= .5) for h in hands]}

    told = post(a.port, '/reset', {'seed': a.seed})
    if (told.get('switches') or {}) != switches:
        raise SystemExit(f"the loop's switches {told.get('switches')} differ from the bridge's {switches}")
    contact = hand_contact_state() if contacts_on else None
    requests = 0
    while True:
        s = sample()
        pending.append(s)
        if not queue:
            truth = {'frame': 'world: x, y on the floor, z up, metres; yaw counter-clockwise from +x', 'time': s['time'],
                     'objects': objects() if a.truth == 'commander' else []}
            payload = {'observation': {'oracle_history': pending.copy(), 'scene_truth': truth}}
            if switches:
                payload['observation']['hand_contact'] = contact[1]
            if state['capture_next']:
                payload['observation']['vision'] = capture(s['time'])
            begin = time.perf_counter()
            response = post(a.port, '/infer', payload)
            waits.append(time.perf_counter()-begin)
            requests += 1
            pending.clear()
            loop = response.get('command_loop') or {}
            state['capture_next'] = bool(loop.get('capture'))
            if loop.get('end') and state['loop_end_step'] is None:
                state['loop_end_step'] = state['steps']
            queue.extend((row, loop.get('active')) for row in response['action_chunk'])
        begin = time.perf_counter()
        row, active = queue.popleft()
        root, quat, joints_g1, bits = decoder.step(row, d.qpos[:2], d.qpos[3:7])
        if guard is not None:
            joints_g1 = guard.apply(active, joints_g1)
        newest = (root, quat, joints_g1)
        frames.append((root, quat, joints_g1[heft_from_g1]))
        ref = Reference(*(np.array([f[k] for f in frames]) for k in range(3)))
        ref.cursor = max(0, len(frames)-1-LAG)
        target = tracker.act(tracker.observe(ref, d.qpos[qadr].copy(), d.qvel[vadr].copy(), d.qpos[3:7].copy(),
                                             d.qvel[3:6].copy()))
        hands = np.asarray(bits, float)
        left_q, right_q = (grips[side] if h >= .5 else np.zeros_like(grips[side]) for side, h in zip(SIDES, hands))
        _, reward, terminated, _, _ = raw.step(ActionCmd('decoupled_wbc', target_q=target[to_body],
                                                         left_hand_q=left_q, right_hand_q=right_q))
        timing.append(time.perf_counter()-begin)
        state['steps'] += 1
        if contacts_on:
            contact = hand_contact_state()
            if guard is not None:
                stops = guard.observe(state['steps']/sh.RATE, active, [h >= .5 for h in hands], contact[0],
                                      d.qpos[qadr][g1_from_heft], d.xpos[wrist_ids])
                if stops:   # HEFT tracks the frame LAG steps back: hold the arm in the frames already decoded too
                    first = max(0, len(frames)-1-LAG)
                    guard.hold_frames([e['side'] for e in stops], [frames[k][2] for k in range(first, len(frames))],
                                      heft_names)
                    guard.hold_frames([e['side'] for e in stops], [newest[2]], G1_JOINT_NAMES)
        state['min_z'] = min(state['min_z'], float(d.qpos[2]))
        tilt = float(np.degrees(np.arccos(np.clip(quat_to_matrix(d.qpos[3:7])[2, 2], -1, 1))))
        state['max_tilt'] = max(state['max_tilt'], tilt)
        if state['fall_step'] is None and (d.qpos[2] < FALL_M or tilt > FALL_TILT_DEG):
            state['fall_step'] = state['steps']
        lift = float(d.xpos[box_id][2])-box_z0
        state['max_lift'] = max(state['max_lift'], lift)
        if lift >= 0.05 and state['lift_5cm_step'] is None:
            state['lift_5cm_step'] = state['steps']
        if terminated and state['success_step'] is None:
            state['success_step'] = state['steps']
        r = ref.cursor
        steps_log.write(json.dumps({
            'step': state['steps'], 'time': round(state['steps']/sh.RATE, 3), 'root': d.qpos[:7].round(4).tolist(),
            'tracked_root': np.r_[ref.root_pos[r], ref.root_quat[r]].round(4).tolist(), 'hands': hands.tolist(),
            'box': d.xpos[box_id].round(4).tolist(), 'box_quat': d.xquat[box_id].round(4).tolist(),
            'wrists': d.xpos[wrist_ids].round(4).tolist(), 'hand_box_contacts': hand_contacts(),
            'reward': round(float(reward), 4), 'success': bool(terminated),
            **({'hand_force_n': [round(f, 3) for f in contact[0]],
                'hand_touch': {side: contact[1][side]['all'] for side in SIDES},
                'guard_stopped': guard.stopped if guard is not None else []} if contacts_on else {})})+'\n')
        if state['success_step'] is not None or state['steps'] >= a.max_steps:
            break
        if (a.stop_after_loop_end_s is not None and state['loop_end_step'] is not None
                and state['steps'] >= state['loop_end_step']+a.stop_after_loop_end_s*sh.RATE):
            break
    steps_log.close()
    loop_summary = run/'loop'/'summary.json'
    commands = run/'loop'/'commands.jsonl'
    success = state['success_step']
    out = {'env_id': a.env_id, 'official_max_steps': official_steps,
           'success_by_official_max': success is not None and success <= official_steps,
           'lift_5cm_step': state['lift_5cm_step'], 'max_box_lift_m': state['max_lift'],
           'lift_5cm_by_official_max': state['lift_5cm_step'] is not None and state['lift_5cm_step'] <= official_steps, 'episode': a.episode, 'data_dir': a.data_dir, 'demo_dir': a.demo_dir,
           'args': {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()},
           'steps': state['steps'], 'sim_time_s': state['steps']/sh.RATE, 'sim_clock_s': float(d.time-t0),
           'official_success': success is not None, 'success_step': success,
           'success_by_1200': success is not None and success <= OFFICIAL_STEPS,
           f'success_by_{a.max_steps}': success is not None and success <= a.max_steps,
           'max_steps': a.max_steps, 'fell': state['fall_step'] is not None, 'fall_step': state['fall_step'],
           'min_pelvis_z_m': state['min_z'], 'max_tilt_deg': state['max_tilt'],
           'loop_end_step': state['loop_end_step'],
           'loop_summary': json.loads(loop_summary.read_text()) if loop_summary.exists() else None,
           'commands_started': sum(1 for line in commands.open() if '"kind": "start"' in line) if commands.exists() else None,
           'requests': requests, 'wall_s_per_control_step': float(np.mean(timing)),
           'wall_s_waiting_on_loop_total': float(np.sum(waits)), 'captures': len(captures),
           'grips': {k: v.tolist() for k, v in grips.items()}, 'isaacsim_imported': 'isaacsim' in sys.modules,
           'isaac_camera_shift_in_torso_m': cam_shift.get('shift'), 'isaac_K': cam_shift.get('isaac_K'),
           **({'switches': switches, 'guard_stops': len(guard.events) if guard is not None else 0} if contacts_on else {})}
    (run/'bridge-summary.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out), flush=True)
    env.close()


if __name__ == '__main__':
    main()
