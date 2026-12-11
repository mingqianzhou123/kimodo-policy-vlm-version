"""Experiment 3-10 step 3b: the cross-table carry by a fixed script, HITCH plans + HEFT, in SIMPLE's own MuJoCo.

Same setting as ``simple_heft.py`` (official environment, ``sim_mode='mujoco'``, Isaac Sim never imported, SIMPLE's
own ``decoupled_wbc`` action path with HEFT's gains, robot model as loaded unless ``--params heft``). No model: the
commands are written here and use the ground-truth poses of the cracker box and the basket (a capability check of
the chain, not a result). Each command is one HITCH request planned from the reference tail, as ``simple_heft.py``
plans; targets are corrected by the measured root's offset from that tail (as ``KinematicPlanner.plan_walk`` does).

Script (the official demos' grasp, read from replays of demos 440-442: the right Dex3 hand from the box's right
side, fingers forward and pitched down ~13 degrees, a fingertip pinch of thumb_2 against index_1 / middle_1 around the
box's right edge):

  stand        hold the start for ``--stand-s``
  pre_reach    right wrist to the box-frame point ``--pre``
  reach        right wrist to ``--grasp`` (default: demo 440 at its first touch), yaw by ``--yaw-ref``
  close        right Dex3 hand to the demos' commanded grip (``CLOSED``), the body holds ``--grip-s``
  lift         the wrist up ``--lift-m`` in ``--lift-s``
  turn         180 degrees in place (normal timing; ``--slower-carry`` for HITCH's slower one)
  walk_N       the pelvis to where the held box is above the basket centre, in ``--walk-pieces`` requests (HITCH
               refuses the whole 1.4 m at the slower timing as over its budget)
  lower        the wrist down until the box bottom is ``--drop-m`` above the basket floor
  open         the hand opens, the body holds
  retract      the wrist back 0.12 m and up 0.08 m (no hand on the box: the official check needs that)
  wait         hold until the official check reports success or the episode's 1200 steps are used

Every control step goes through the environment's own ``step`` (its reward and success check). The run stops at the
official success. Writes ``<out>/simple-carry-<episode>.json``: per command the planner reply, frames, the measured
wrist error to the target, hand-box contacts, box height, pelvis, fall; and the totals (steps, sim time, success,
step of success).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import simple_heft as sh  # noqa: E402
from kimodo_vla.controllers.heft import CHECKPOINT_ENV, HeftTracker, Reference, reorder  # noqa: E402

# Right Dex3 closed grip, by joint name: the official demos' commanded grip (the ``action`` column of demos 440-442,
# the same in all three, 2026-12-11). The fingers stop on the box well short of it (index_1 ~1.17, middle_1 ~1.06 at
# the lift), so the hand's PD keeps squeezing.
CLOSED = {'right_hand_thumb_0_joint': -0.5, 'right_hand_thumb_1_joint': -0.7, 'right_hand_thumb_2_joint': -0.7,
          'right_hand_index_0_joint': 1.5, 'right_hand_index_1_joint': 1.5,
          'right_hand_middle_0_joint': 0.6, 'right_hand_middle_1_joint': 1.5}
MAX_STEPS = 1200


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])


def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1., 0], [-s, 0, c]])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data-dir', help='SIMPLE-eval/<task>/dr-level-N (an official evaluation episode)')
    p.add_argument('--demo-dir', help="instead: the official demos' dataset; --episode is then a demo's episode index "
                                      '(440-538 for this task): its layout, for developing the script off the evaluation set')
    p.add_argument('--episode', type=int, default=0)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--params', choices=['simple', 'heft'], default='simple')
    p.add_argument('--hitch-xml', type=Path)
    p.add_argument('--stand-s', type=float, default=0.5)
    p.add_argument('--pitch-deg', type=float, default=13.5, help='fingers pitched down (demo 440 at first touch: 13.5)')
    p.add_argument('--pre', type=float, nargs=3, default=[-0.17, -0.20, 0.07], help='pre-reach wrist, box frame')
    p.add_argument('--grasp', type=float, nargs=3, default=[-0.156, -0.129, 0.071],
                   help='grasp wrist, box frame (demo 440 at first touch: -0.156, -0.129, +0.071; fingertip pinch of '
                        'thumb_2 against index_1 / middle_1 around the box right edge)')
    p.add_argument('--yaw-ref', choices=['heading', 'box', 'max'], default='heading',
                   help="the wrist's yaw: the robot's heading (the demo: wrist ~5 deg off the box, ~0 off the heading), the "
                        "box's (+ --yaw-offset-deg), or the larger (more to the left) of the two")
    p.add_argument('--yaw-offset-deg', type=float, default=0.,
                   help="added to the wrist's yaw (with --yaw-ref box, 4.7 keeps demo 440's wrist-to-box angle)")
    p.add_argument('--slower-carry', action='store_true', help="HITCH's slower timing for the turn and walk")
    p.add_argument('--left-aside', type=float, nargs=3, default=[0.10, 0.30, 0.95],
                   help="with the pre-reach, the open left palm to [forward, left, height] from the pelvis (KinematicPlanner's "
                        "walk_palms; plan frame on the ground below the pelvis): left in front, it held up the released box (13 of 99 demo layouts)")
    p.add_argument('--no-left-aside', action='store_true')
    p.add_argument('--walk-pieces', type=int, default=2, help='the walk to table 2 in this many equal requests')
    p.add_argument('--lift-m', type=float, default=0.20)
    p.add_argument('--drop-m', type=float, default=0.05)
    p.add_argument('--settle-s', type=float, default=0.3, help='hold after each planned motion')
    p.add_argument('--grip-s', type=float, default=1.0)
    p.add_argument('--lift-s', type=float, default=1.5)
    a = p.parse_args()
    if os.environ.get('OMNI_KIT_ACCEPT_EULA') or os.environ.get('ACCEPT_EULA'):
        raise SystemExit('refusing to run with an Isaac Sim EULA variable set (not accepted yet)')
    os.environ.setdefault('MUJOCO_GL', 'egl')

    import gymnasium as gym
    import mujoco
    import simple.envs  # noqa: F401
    from simple.core.action import ActionCmd

    cfg = sh.sonic_config()
    if a.demo_dir:
        from simple.cli.render_decoupled_wbc import _load_episode_configs
        conf, fps = _load_episode_configs(a.demo_dir)[a.episode], 50
        if conf.get('uid') != 'g1_wholebody_locomotion_pick_between_tables_teleop':
            raise ValueError(f"demo {a.episode} is not a cross-table episode ({conf.get('uid')})")
    else:
        conf, fps = sh.load_episode(a.data_dir, a.episode)
    env = gym.make(sh.ENV_ID, sim_mode='mujoco', render_hz=fps, headless=True, sonic_config=cfg)
    raw = env.unwrapped
    raw.reset(options={'state_dict': conf})
    robot = raw.task.robot
    m, d = raw.mujoco.mjModel, raw.mujoco.mjData
    body_names = [m.joint(int(i)).name for i in robot.body_joint_index]
    tracker = HeftTracker(os.environ[CHECKPOINT_ENV], threads=2)
    heft_names = tracker.spec.joint_names
    cfg['MOTOR_KP'] = reorder(tracker.spec.kps, heft_names, body_names).tolist()
    cfg['MOTOR_KD'] = reorder(tracker.spec.kds, heft_names, body_names).tolist()
    if robot.sonic_config is not cfg:
        raise AssertionError('the robot holds another sonic_config')
    dof = [int(m.jnt_dofadr[m.joint(n).id]) for n in body_names]
    if a.params == 'heft':
        h = sh.hitch_dynamics(a.hitch_xml, body_names)
        m.dof_armature[dof], m.dof_damping[dof], m.dof_frictionloss[dof] = h['armature'], h['damping'], h['frictionloss']
        robot.torque_limit[robot.body_joint_index-1] = h['torque']
    qadr = np.array([m.jnt_qposadr[m.joint(n).id] for n in heft_names])
    vadr = np.array([m.jnt_dofadr[m.joint(n).id] for n in heft_names])
    to_body = [list(heft_names).index(n) for n in body_names]
    to_hitch = [list(heft_names).index(n) for n in sh.HITCH_JOINTS]
    from_hitch = [list(sh.HITCH_JOINTS).index(n) for n in heft_names]
    rh_names = [m.joint(int(i)).name for i in robot.right_hand_index]   # the order right_hand_q is applied in
    if sorted(rh_names) != sorted(CLOSED):
        raise ValueError(f'right hand joints differ: {rh_names}')
    lo, hi = m.jnt_range[[m.joint(n).id for n in rh_names]].T
    closed = np.clip([CLOSED[n] for n in rh_names], lo, hi)
    wrist_id, box_id, basket_id = m.body('right_wrist_yaw_link').id, m.body('cracker_box').id, m.body('brasket').id
    hand_bodies = {i for i in range(m.nbody) if 'hand' in m.body(i).name}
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

    box_lo0, box_hi0 = aabb(box_id)
    basket_lo, basket_hi = aabb(basket_id)
    box_rest_z = float(d.xpos[box_id][2])

    def contact_bodies():
        names = []
        for c in d.contact[:d.ncon]:
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if b1 in hand_bodies and m.body_rootid[b2] == box_id:
                names.append(m.body(b1).name)
            elif b2 in hand_bodies and m.body_rootid[b1] == box_id:
                names.append(m.body(b2).name)
        return names

    def contacts():
        return len(contact_bodies())

    rh_adr = robot.right_hand_index+robot.qpos_offset-1

    q0 = d.qpos[qadr].copy()
    ref = Reference(d.qpos[:3].copy(), d.qpos[3:7].copy(), q0)
    horizon = tracker.spec.horizon
    state = {'steps': 0, 'success_step': None, 'hand': np.zeros(7), 'torso': [0, 0], 'min_z': 9., 'reward': 0.}
    timing = []
    hand_open = np.zeros(7)

    def control(n):
        for _ in range(n):
            if state['steps'] >= MAX_STEPS or state['success_step'] is not None:
                return
            t0 = time.perf_counter()
            target = tracker.step(ref, d.qpos[qadr].copy(), d.qvel[vadr].copy(), d.qpos[3:7].copy(), d.qvel[3:6].copy())
            _, reward, terminated, _, _ = raw.step(ActionCmd('decoupled_wbc', target_q=target[to_body],
                                                             left_hand_q=hand_open, right_hand_q=state['hand']))
            timing.append(time.perf_counter()-t0)
            state['steps'] += 1
            state['reward'] = float(reward)
            state['min_z'] = min(state['min_z'], float(d.qpos[2]))
            if terminated:
                state['success_step'] = state['steps']

    def append(frames):
        remaining = len(ref)-1-ref.cursor
        tail = np.r_[ref.root_pos[-1], ref.root_quat[-1], ref.joints[-1]]
        frames = np.vstack([np.repeat(tail[None], max(0, horizon+1-remaining), 0), frames])
        ref.append(frames[:, :3], frames[:, 3:7], frames[:, 7:])

    def hold(seconds):
        n = int(round(seconds*sh.RATE))
        tail = np.r_[ref.root_pos[-1], ref.root_quat[-1], ref.joints[-1]]
        append(np.repeat(tail[None], n, 0))
        control(n)

    def offset():
        """reference tail minus measured root (xy): plans start from the tail, targets are for the measured robot"""
        return np.r_[ref.root_pos[-1][:2]-d.qpos[:2], 0.]

    client = sh.HitchClient(os.environ.get('HITCH_PYTHON'), 'dex3')

    def plan(request, wrists=None, slower=False):
        tail = np.r_[ref.root_pos[-1], ref.root_quat[-1], ref.joints[-1][to_hitch]]
        frame = [float(tail[0]), float(tail[1]), sh.heading(ref.root_quat[-1])]
        msg = {'request': request, 'start_pose': tail.tolist(), 'frame': frame, 'torso': list(state['torso']),
               'hands': None, 'wrist_targets': wrists, 'slower': slower}
        tries = []
        reply = client.plan(msg)
        tries.append({k: reply.get(k) for k in ('ok', 'passed', 'error', 'code')})
        if (not reply.get('ok') and reply.get('code') == 'PLAN_REJECTED') or (reply.get('ok') and not reply.get('passed')):
            reply = client.plan({**msg, 'slower': True})
            tries.append({k: reply.get(k) for k in ('ok', 'passed', 'error', 'code')})
        if not reply.get('ok') and wrists and 'needs' in str(reply.get('error')):
            import re
            sec = min(8., float(re.search(r'needs ([0-9.]+) s', reply['error']).group(1))*1.05)
            msg['wrist_targets'] = {s: {**w, 'duration_s': sec} for s, w in wrists.items()}
            reply = client.plan(msg)
            tries.append({k: reply.get(k) for k in ('ok', 'passed', 'error', 'code')})
        if not reply.get('ok') and wrists:
            for lean in (10, 20):
                r2 = client.plan({**msg, 'request': {**request, 'torso': {'pitch_deg': lean, 'yaw_deg': 0}}})
                tries.append({'lean': lean, **{k: r2.get(k) for k in ('ok', 'passed', 'error', 'code')}})
                if r2.get('ok') and r2.get('passed'):
                    reply = r2
                    break
        if not (reply.get('ok') and reply.get('passed')):
            return None, tries
        state['torso'] = list(reply.get('end_torso') or state['torso'])
        world = np.asarray(reply['world'], float)
        append(np.c_[world[1:, :7], world[1:, 7:][:, from_hitch]])
        return world, tries

    def wrist_world():
        return d.xpos[wrist_id].copy(), d.xmat[wrist_id].reshape(3, 3).copy()

    def target(position, rotation, duration):
        return {'right': {'position': (np.asarray(position)+offset()).tolist(), 'rotation': np.asarray(rotation).tolist(),
                          'duration_s': float(duration)}}

    rows = []

    def record(name, world=None, tries=None, goal=None, extra=None, goal_rot=None):
        w, _ = wrist_world()
        row = {'command': name, 'step': state['steps'], 'sim_s': state['steps']/sh.RATE,
               'planned': None if tries is None else world is not None, 'planner_tries': tries,
               'frames': None if world is None else len(world), 'pelvis': d.qpos[:3].tolist(),
               'yaw_deg': float(np.degrees(sh.heading(d.qpos[3:7]))), 'wrist': w.tolist(),
               'box': d.xpos[box_id].tolist(), 'box_lift_m': float(d.xpos[box_id][2]-box_rest_z),
               'hand_box_contacts': contacts(), 'contact_bodies': sorted(set(contact_bodies())),
               'right_hand_q': d.qpos[rh_adr].round(3).tolist(),
               'box_in_wrist': (d.xmat[wrist_id].reshape(3, 3).T @ (d.xpos[box_id]-w)).round(3).tolist(),
               'box_yaw_deg': float(np.degrees(np.arctan2(d.xmat[box_id][3], d.xmat[box_id][0]))),
               'wrist_axes_in_box': (d.xmat[box_id].reshape(3, 3).T @ d.xmat[wrist_id].reshape(3, 3)).round(3).T.tolist(),
               'reward': state['reward'], 'success_step': state['success_step'],
               'fell': state['min_z'] < 0.4}
        if goal is not None:
            row['wrist_error_m'] = float(np.linalg.norm(w-np.asarray(goal)))
        if goal_rot is not None:
            wr = d.xmat[wrist_id].reshape(3, 3)
            row['wrist_angle_error_deg'] = float(np.degrees(np.arccos(np.clip((np.trace(np.asarray(goal_rot).T @ wr)-1)/2, -1, 1))))
        row.update(extra or {})
        rows.append(row)
        print(json.dumps(row), flush=True)
        return row

    def done():
        return state['steps'] >= MAX_STEPS or state['success_step'] is not None or state['min_z'] < 0.4

    def run_motion(name, request=None, wrists=None, slower=False, goal=None, settle=None):
        world, tries = plan(request or {}, wrists, slower)
        goal_rot = wrists['right']['rotation'] if wrists else None
        if world is None:
            record(name, None, tries, goal, goal_rot=goal_rot)
            return False
        control(len(world)-1)
        control(int(round((a.settle_s if settle is None else settle)*sh.RATE)))
        record(name, world, tries, goal, goal_rot=goal_rot)
        return True

    sim0 = d.time
    hold(a.stand_s)
    record('stand')
    bp, bR = d.xpos[box_id].copy(), d.xmat[box_id].reshape(3, 3)
    yaw_box = np.arctan2(bR[1, 0], bR[0, 0])
    yaw_heading = sh.heading(d.qpos[3:7])
    yaw_from_box = yaw_box+np.radians(a.yaw_offset_deg)
    wrist_yaw = {'heading': yaw_heading, 'box': yaw_from_box,
                 'max': yaw_heading+max(0., sh.wrap(yaw_from_box-yaw_heading))}[a.yaw_ref]
    Rw = rot_z(wrist_yaw) @ rot_y(np.radians(a.pitch_deg))
    box_frame = rot_z(yaw_box)
    ok = True
    for name, local, dur in (('pre_reach', a.pre, 1.5), ('reach', a.grasp, 1.0)):
        goal = bp+box_frame @ np.array(local)
        request = {}
        if name == 'pre_reach' and not a.no_left_aside:
            request = {'hands': {'left': {'waypoints': [{'position': list(a.left_aside), 'duration_s': dur,
                                                         'orientation': {'palm': 'inward'}}]}}}
        ok = run_motion(name, request=request, wrists=target(goal, Rw, dur), goal=goal)
        if not ok or done():
            break
    if ok and not done():
        state['hand'] = closed
        hold(a.grip_s)
        record('close')
        w, wR = wrist_world()
        goal = w+np.array([0, 0, a.lift_m])
        ok = run_motion('lift', wrists=target(goal, wR, a.lift_s), goal=goal)
    if ok and not done():
        ok = run_motion('turn', request={'walk': {'target': [0., 0.], 'turn_deg': 180}}, slower=a.slower_carry, settle=0.5)
    if ok and not done():
        # where the pelvis must stand so the held box's centre is above the basket centre
        w, _ = wrist_world()
        box_from_pelvis = d.xpos[box_id][:2]-d.qpos[:2]
        basket_c = (basket_lo[:2]+basket_hi[:2])/2
        pelvis_goal = basket_c-box_from_pelvis
        for piece in range(a.walk_pieces):
            yaw = sh.heading(ref.root_quat[-1])
            dxy = (pelvis_goal-d.qpos[:2])/(a.walk_pieces-piece)
            local = [float(np.cos(yaw)*dxy[0]+np.sin(yaw)*dxy[1]), float(-np.sin(yaw)*dxy[0]+np.cos(yaw)*dxy[1])]
            ok = run_motion(f'walk_{piece+1}', request={'walk': {'target': [round(v, 4) for v in local], 'turn_deg': 0}},
                            slower=a.slower_carry, settle=0.5 if piece == a.walk_pieces-1 else 0.)
            rows[-1]['pelvis_goal'] = pelvis_goal.tolist()
            if not ok or done():
                break
    if ok and not done():
        w, wR = wrist_world()
        box_lo, box_hi = aabb(box_id)
        basket_c = (basket_lo[:2]+basket_hi[:2])/2
        drop = (basket_lo[2]+0.02+a.drop_m)-box_lo[2]          # box bottom to floor (+2 cm floor) + drop_m
        goal = w+np.r_[basket_c-(box_lo[:2]+box_hi[:2])/2, drop]
        ok = run_motion('lower', wrists=target(goal, wR, 1.5), goal=goal)
    if ok and not done():
        state['hand'] = hand_open
        hold(a.grip_s)
        record('open')
        w, wR = wrist_world()
        yaw = sh.heading(d.qpos[3:7])
        goal = w+np.r_[-0.12*np.cos(yaw), -0.12*np.sin(yaw), 0.08]
        ok = run_motion('retract', wrists=target(goal, wR, 1.0), goal=goal)
    while not done():
        hold(0.5)
    record('end')
    out = {'env_id': sh.ENV_ID, 'episode': a.episode, 'data_dir': a.data_dir, 'demo_dir': a.demo_dir, 'params': a.params, 'args': {
               k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()},
           'right_hand_joints': rh_names, 'closed_grip': closed.tolist(), 'steps': state['steps'], 'sim_time_s': state['steps']/sh.RATE,
           'sim_clock_s': float(d.time-sim0), 'official_success': state['success_step'] is not None,
           'success_step': state['success_step'], 'max_steps': MAX_STEPS, 'fell': state['min_z'] < 0.4,
           'min_pelvis_z_m': state['min_z'], 'wall_s_per_control_step': float(np.mean(timing)) if timing else None,
           'basket_aabb': [basket_lo.tolist(), basket_hi.tolist()], 'box_aabb_start': [box_lo0.tolist(), box_hi0.tolist()],
           'commands': rows, 'isaacsim_imported': 'isaacsim' in sys.modules}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out/f'simple-carry-{a.episode}.json').write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != 'commands'}), flush=True)
    env.close()


if __name__ == '__main__':
    main()
