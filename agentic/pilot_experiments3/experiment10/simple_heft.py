"""Experiment 3-10: HEFT (with HITCH plans) on SIMPLE's G1 in SIMPLE's own MuJoCo, no Isaac Sim.

Runs in SIMPLE's environment (its ``.venv``), with this repository importable; HITCH plans in its own environment
through ``kimodo_vla.agent.hitch_server`` (``$HITCH_PYTHON``):

    MUJOCO_GL=egl HITCH_PYTHON=<HITCH venv python> KVLA_HEFT_CHECKPOINT=<G1_Harness> \\
      <SIMPLE>/.venv/bin/python simple_heft.py --data-dir <SIMPLE-eval task level dir> --out <dir> [--params heft]

What it does: builds the official ``simple/G1WholebodyLocomotionPickBetweenTablesTeleop-v0`` environment with
``sim_mode='mujoco'`` (Isaac Sim is never imported: checked at the end), resets it to one official evaluation episode,
then drives the robot with ``kimodo_vla.controllers.heft`` through SIMPLE's own ``decoupled_wbc`` action, the path
that applies joint PD (``sonic_config['MOTOR_KP'/'MOTOR_KD']``) at every 200 Hz physics step and clips to the robot's
torque limits. The gains are set to the checkpoint's. Nothing in SIMPLE is edited.

``--params simple`` keeps SIMPLE's robot model as loaded; ``--params heft`` writes HITCH's ``g1.xml`` armature,
damping, friction loss and torque limits onto the 29 body joints after each reset (a change to the official robot,
reported separately).

Motions (``--motions``): a standing hold, then HITCH-planned walks from the reference tail (frame = tail position,
measured heading), as ``agentic/pilot_experiments2/experiment2/heft/heft_mujoco.py`` plans them. Per motion it records
planned vs executed pelvis displacement and yaw, the lowest pelvis height, and whether the robot fell (pelvis < 0.4
m). Writes ``<out>/simple-heft-<params>.json``.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from kimodo_vla.controllers.heft import CHECKPOINT_ENV, HeftTracker, Reference, reorder  # noqa: E402

ENV_ID = 'simple/G1WholebodyLocomotionPickBetweenTablesTeleop-v0'
RATE = 50
HITCH_JOINTS = (   # wbc.core.layout.JOINTS, as kimodo_vla.agent.kinematic copies it
    'left_hip_pitch_joint', 'left_hip_roll_joint', 'left_hip_yaw_joint', 'left_knee_joint', 'left_ankle_pitch_joint',
    'left_ankle_roll_joint', 'right_hip_pitch_joint', 'right_hip_roll_joint', 'right_hip_yaw_joint', 'right_knee_joint',
    'right_ankle_pitch_joint', 'right_ankle_roll_joint', 'waist_yaw_joint', 'waist_roll_joint', 'waist_pitch_joint',
    'left_shoulder_pitch_joint', 'left_shoulder_roll_joint', 'left_shoulder_yaw_joint', 'left_elbow_joint',
    'left_wrist_roll_joint', 'left_wrist_pitch_joint', 'left_wrist_yaw_joint', 'right_shoulder_pitch_joint',
    'right_shoulder_roll_joint', 'right_shoulder_yaw_joint', 'right_elbow_joint', 'right_wrist_roll_joint',
    'right_wrist_pitch_joint', 'right_wrist_yaw_joint')
MOTIONS = {
    'stand': None,
    'turn_left_90': {'walk': {'target': [0.0, 0.0], 'turn_deg': 90}},
    'turn_left_90b': {'walk': {'target': [0.0, 0.0], 'turn_deg': 90}},
    'forward_0.5': {'walk': {'target': [0.5, 0.0]}},
    'forward_1.4': {'walk': {'target': [1.4, 0.0]}},
    'sidestep_0.3': {'walk': {'target': [0.0, 0.3]}},
    'squat_0.65': {'height': 0.65},
}
DEFAULT_MOTIONS = ['stand', 'forward_0.5', 'turn_left_90', 'turn_left_90b', 'forward_1.4', 'sidestep_0.3']


class HitchClient:
    """``kimodo_vla.agent.kinematic.HitchClient`` without its import chain (SIMPLE's environment lacks the model's
    packages): ``kimodo_vla/agent/hitch_server.py`` in HITCH's environment, one JSON line each way."""

    def __init__(self, python, hand='dex3'):
        import subprocess
        if not python:
            raise ValueError('set $HITCH_PYTHON (HITCH/.venv/bin/python)')
        env = {**os.environ, 'WBC_HAND': hand}
        self.process = subprocess.Popen([str(python), '-u', str(ROOT/'kimodo_vla/agent/hitch_server.py')],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)
        ready = self.read()
        if not ready.get('ready'):
            raise RuntimeError(f'HITCH helper did not start: {ready}')

    def read(self):
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError(f'HITCH helper exited ({self.process.poll()})')
        return json.loads(line)

    def plan(self, message):
        self.process.stdin.write(json.dumps(message)+'\n')
        self.process.stdin.flush()
        return self.read()


def heading(q):
    w, x, y, z = q
    return float(np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z)))


def wrap(a):
    return float((a+np.pi) % (2*np.pi)-np.pi)


def sonic_config():
    import tyro
    from gear_sonic.utils.mujoco_sim.configs import SimLoopConfig
    cfg = tyro.cli(SimLoopConfig, config=(tyro.conf.ConsolidateSubcommandArgs,), args=[]).load_wbc_yaml()
    cfg['ENV_NAME'] = 'simple'
    return cfg


def load_episode(data_dir, index):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from simple.datasets.lerobot import get_episode_lerobot
    dataset = LeRobotDataset(repo_id=ENV_ID, root=data_dir, video_backend='pyav')
    conf, _ = get_episode_lerobot(dataset, index)
    return conf, dataset.meta.fps


def hitch_dynamics(hitch_xml, names):
    """Armature, damping, friction loss and torque range of the 29 body joints in HITCH's MuJoCo model."""
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(hitch_xml))
    out = {k: [] for k in ('armature', 'damping', 'frictionloss', 'torque')}
    for n in names:
        j = m.joint(n)
        dof = int(m.jnt_dofadr[j.id])
        out['armature'].append(float(m.dof_armature[dof]))
        out['damping'].append(float(m.dof_damping[dof]))
        out['frictionloss'].append(float(m.dof_frictionloss[dof]))
        act = [a for a in range(m.nu) if m.actuator_trnid[a, 0] == j.id][0]
        out['torque'].append(float(m.actuator_ctrlrange[act, 1]))
    return {k: np.array(v) for k, v in out.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data-dir', required=True, help='SIMPLE-eval/<task>/dr-level-N')
    p.add_argument('--episode', type=int, default=0)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--params', choices=['simple', 'heft'], default='simple')
    p.add_argument('--hitch-xml', type=Path, help="HITCH assets/g1/g1.xml (needed for --params heft)")
    p.add_argument('--motions', nargs='+', default=DEFAULT_MOTIONS, choices=list(MOTIONS))
    p.add_argument('--stand-s', type=float, default=3.0)
    p.add_argument('--tail-s', type=float, default=2.0)
    a = p.parse_args()
    if os.environ.get('OMNI_KIT_ACCEPT_EULA') or os.environ.get('ACCEPT_EULA'):
        raise SystemExit('refusing to run with an Isaac Sim EULA variable set (not accepted yet)')
    os.environ.setdefault('MUJOCO_GL', 'egl')

    import gymnasium as gym
    import simple.envs  # noqa: F401  (registers the environments)
    from simple.core.action import ActionCmd

    cfg = sonic_config()
    conf, fps = load_episode(a.data_dir, a.episode)
    if fps != RATE:
        raise ValueError(f'evaluation data at {fps} Hz, expected {RATE}')
    env = gym.make(ENV_ID, sim_mode='mujoco', render_hz=fps, headless=True, sonic_config=cfg)
    raw = env.unwrapped
    obs, info = raw.reset(options={'state_dict': conf})
    robot = raw.task.robot
    m, d = raw.mujoco.mjModel, raw.mujoco.mjData
    body_names = [m.joint(int(i)).name for i in robot.body_joint_index]
    tracker = HeftTracker(os.environ[CHECKPOINT_ENV], threads=2)
    heft_names = tracker.spec.joint_names
    if sorted(body_names) != sorted(heft_names):
        raise ValueError('SIMPLE body joints differ from the checkpoint joints')
    cfg['MOTOR_KP'] = reorder(tracker.spec.kps, heft_names, body_names).tolist()   # robot.sonic_config is cfg
    cfg['MOTOR_KD'] = reorder(tracker.spec.kds, heft_names, body_names).tolist()
    if robot.sonic_config is not cfg:
        raise AssertionError('the robot holds another sonic_config')
    dof = [int(m.jnt_dofadr[m.joint(n).id]) for n in body_names]
    model_params = {'armature': m.dof_armature[dof].tolist(), 'damping': m.dof_damping[dof].tolist(),
                    'frictionloss': m.dof_frictionloss[dof].tolist(),
                    'torque_limit': robot.torque_limit[robot.body_joint_index-1].tolist()}
    if a.params == 'heft':
        h = hitch_dynamics(a.hitch_xml, body_names)
        m.dof_armature[dof], m.dof_damping[dof], m.dof_frictionloss[dof] = h['armature'], h['damping'], h['frictionloss']
        robot.torque_limit[robot.body_joint_index-1] = h['torque']
        model_params['written_from_hitch'] = {k: v.tolist() for k, v in h.items()}
    qadr = np.array([m.jnt_qposadr[m.joint(n).id] for n in heft_names])
    vadr = np.array([m.jnt_dofadr[m.joint(n).id] for n in heft_names])
    to_body = [list(heft_names).index(n) for n in body_names]
    to_hitch = [list(heft_names).index(n) for n in HITCH_JOINTS]
    from_hitch = [list(HITCH_JOINTS).index(n) for n in heft_names]
    hand_open = np.zeros(robot.num_hand_dof)

    def measured():
        return d.qpos[qadr].copy(), d.qvel[vadr].copy(), d.qpos[3:7].copy(), d.qvel[3:6].copy()

    q0, _, quat0, _ = measured()
    ref = Reference(d.qpos[:3].copy(), quat0, q0)
    horizon = tracker.spec.horizon
    log, timing = [], []

    def control(steps):
        for _ in range(steps):
            t0 = time.perf_counter()
            q, dq, quat, gyro = measured()
            target = tracker.step(ref, q, dq, quat, gyro)
            action = ActionCmd('decoupled_wbc', target_q=target[to_body], left_hand_q=hand_open, right_hand_q=hand_open)
            raw.step(action)
            timing.append(time.perf_counter()-t0)
            r = ref.cursor
            log.append({'pelvis': d.qpos[:7].copy(), 'ref_root': np.r_[ref.root_pos[r], ref.root_quat[r]],
                        'joint_err': float(np.abs(d.qpos[qadr]-ref.joints[r]).max())})

    def append(world_heft):
        remaining = len(ref)-1-ref.cursor
        tail = np.r_[ref.root_pos[-1], ref.root_quat[-1], ref.joints[-1]]
        frames = np.vstack([np.repeat(tail[None], max(0, horizon+1-remaining), 0), world_heft])
        ref.append(frames[:, :3], frames[:, 3:7], frames[:, 7:])

    client = HitchClient(os.environ.get('HITCH_PYTHON'), 'dex3')
    rows = []
    sim_start = d.time
    for name in a.motions:
        start = len(log)
        row = {'motion': name, 'request': MOTIONS[name]}
        if MOTIONS[name] is None:
            control(int(a.stand_s*RATE))
            row['frames'] = int(a.stand_s*RATE)
        else:
            tail = np.r_[ref.root_pos[-1], ref.root_quat[-1], ref.joints[-1][to_hitch]]
            frame = [float(tail[0]), float(tail[1]), heading(d.qpos[3:7])]
            reply = client.plan({'request': MOTIONS[name], 'start_pose': tail.tolist(), 'frame': frame, 'torso': [0, 0],
                                 'hands': None})
            if not reply.get('ok') or not reply.get('passed'):
                row['planner'] = {k: reply.get(k) for k in ('ok', 'passed', 'error', 'code', 'failures')}
                rows.append(row)
                print(json.dumps(row), flush=True)
                continue
            world = np.asarray(reply['world'], float)
            world_heft = np.c_[world[:, :7], world[:, 7:][:, from_hitch]]
            append(world_heft[1:])
            control(len(world)+int(a.tail_s*RATE))
            row['frames'] = len(world)
            row['planned_end'] = world[-1, :3].tolist()
            row['planned_yaw_deg'] = float(np.degrees(wrap(heading(world[-1, 3:7])-heading(world[0, 3:7]))))
            dr = world[-1, :2]-world[0, :2]
            row['planned_distance_m'] = float(np.linalg.norm(dr))
        seg = log[start:]
        a0, a1 = seg[0]['pelvis'], seg[-1]['pelvis']
        row['executed_displacement_m'] = (a1[:2]-a0[:2]).tolist()
        row['executed_yaw_deg'] = float(np.degrees(wrap(heading(a1[3:7])-heading(a0[3:7]))))
        row['end_root_error_m'] = float(np.linalg.norm(seg[-1]['pelvis'][:2]-seg[-1]['ref_root'][:2]))
        row['end_yaw_error_deg'] = float(np.degrees(wrap(heading(seg[-1]['pelvis'][3:7])-heading(seg[-1]['ref_root'][3:7]))))
        if row.get('planned_distance_m', 0) >= 0.2:
            row['walk_error'] = float(np.linalg.norm((a1[:2]-a0[:2])-dr)/np.linalg.norm(dr))
        row['min_pelvis_z_m'] = float(min(x['pelvis'][2] for x in seg))
        row['max_joint_err_rad'] = float(max(x['joint_err'] for x in seg))
        row['fell'] = row['min_pelvis_z_m'] < 0.4
        rows.append(row)
        print(json.dumps(row), flush=True)
        if row['fell']:
            break
    out = {'env_id': ENV_ID, 'episode': a.episode, 'data_dir': a.data_dir, 'params': a.params,
           'physics_dt': float(m.opt.timestep), 'control_hz': RATE, 'sim_time_s': float(d.time-sim_start),
           'wall_s_per_control_step': float(np.mean(timing)), 'model_params': model_params, 'motions': rows,
           'isaacsim_imported': 'isaacsim' in sys.modules,
           'official_success_last_step': bool(raw._success)}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out/f'simple-heft-{a.params}.json').write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k not in ('motions', 'model_params')}), flush=True)
    env.close()


if __name__ == '__main__':
    main()
