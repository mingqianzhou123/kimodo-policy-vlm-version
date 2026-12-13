"""Experiment 3-10: the G1 dimensions behind the prompt's robot facts, measured on SIMPLE's MuJoCo model, and the
same kinematics compared with HITCH's G1 model (the kinematic planner's). README '这三个数怎么量的'.

Run in SIMPLE's environment on the dev box (MuJoCo only, no Isaac):
    python fact_geometry.py <SIMPLE-eval/.../dr-level-0> [HITCH g1.xml]

  model     the MjModel SIMPLE's environment builds (simple_heft.ENV_ID, sim_mode 'mujoco', SONIC config), reset with
            evaluation level 0, episode 0; the robot class and its MJCF path are printed
  pelvis    'pelvis' body origin (= the free joint's position, qpos[2]) at that reset
  shoulders '{side}_shoulder_pitch_link' and '{side}_shoulder_roll_link' body origins (where those joints sit), in the
            pelvis frame (forward, left, up)
  reach     right arm: shoulder pitch, roll, yaw and the three wrist joints at 0, the elbow swept over its range in 80
            steps; the largest distance from the 'right_shoulder_pitch_link' origin to the 'right_wrist_yaw_link' origin
            (the wrist: the point the bridge reports and hand_pose moves), to the palm point (wrist + R_wrist (0.090,
            -0.017, 0), HITCH's Dex3 palm offset) and to the farthest corner of any right-hand geom's bounding box
  height    the highest corner of the robot's geoms' bounding boxes at the reset
  HITCH     body offsets (body_pos, body_quat) of every body both models share, hands left out, and the joint ranges of
            every '*_joint' both share
"""
import os
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gymnasium as gym  # noqa: E402
import simple.envs  # noqa: E402,F401
import simple_heft as sh  # noqa: E402

# HITCH's G1 model: <HITCH checkout>/assets/g1/g1.xml, the checkout found from $HITCH_PYTHON (<HITCH>/.venv/bin/python),
# as the kinematic planner finds HITCH; $HITCH_G1 overrides
HITCH_G1 = os.environ.get('HITCH_G1') or (str(Path(os.environ['HITCH_PYTHON']).parents[2]/'assets'/'g1'/'g1.xml')
                                          if os.environ.get('HITCH_PYTHON') else None)
PALM = np.array([0.090, -0.017, 0.])


def corners(m, d, g):
    c, h = m.geom_aabb[g][:3], m.geom_aabb[g][3:]
    R = d.geom_xmat[g].reshape(3, 3)
    return [d.geom_xpos[g]+R @ (c+h*np.array([x, y, z])) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]


def main(level_dir, hitch=HITCH_G1):
    conf, fps = sh.load_episode(level_dir, 0)
    env = gym.make(sh.ENV_ID, sim_mode='mujoco', render_hz=fps, headless=True, sonic_config=sh.sonic_config())
    raw = env.unwrapped
    raw.reset(options={'state_dict': conf})
    robot = getattr(raw, 'robot', None)
    print('robot', type(robot).__name__, getattr(robot, 'mjcf_path', None) or getattr(getattr(robot, 'config', None), 'mjcf_path', None))
    m, d = raw.mujoco.mjModel, raw.mujoco.mjData
    mujoco.mj_forward(m, d)
    pid = m.body('pelvis').id
    P, R = d.xpos[pid].copy(), d.xmat[pid].reshape(3, 3).copy()
    print('pelvis z at reset m', round(float(P[2]), 3))
    for b in ('shoulder_pitch', 'shoulder_roll'):
        print(b, 'origin in pelvis frame (fwd, left, up)', [(R.T @ (d.xpos[m.body(f'{s}_{b}_link').id]-P)).round(3).tolist() for s in ('left', 'right')])

    def under(b):
        while b > 0:
            if b == pid:
                return True
            b = m.body_parentid[b]
        return False
    print('robot top z m', round(max(float(p[2]) for g in range(m.ngeom) if under(m.geom_bodyid[g]) for p in corners(m, d, g)), 3))

    adr = {j: m.jnt_qposadr[m.joint(f'right_{j}_joint').id] for j in
           ('shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow', 'wrist_roll', 'wrist_pitch', 'wrist_yaw')}
    for j, a in adr.items():
        d.qpos[a] = 0.
    best = (-1., None)
    for e in np.linspace(*m.jnt_range[m.joint('right_elbow_joint').id], 80):
        d.qpos[adr['elbow']] = e
        mujoco.mj_kinematics(m, d)
        x = float(np.linalg.norm(d.xpos[m.body('right_wrist_yaw_link').id]-d.xpos[m.body('right_shoulder_pitch_link').id]))
        best = max(best, (x, e))
    d.qpos[adr['elbow']] = best[1]
    mujoco.mj_forward(m, d)
    s = d.xpos[m.body('right_shoulder_pitch_link').id]
    w, wr = d.xpos[m.body('right_wrist_yaw_link').id], d.xmat[m.body('right_wrist_yaw_link').id].reshape(3, 3)
    far = max(float(np.linalg.norm(p-s)) for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.startswith('right_hand')
              for p in corners(m, d, g))
    print('straight arm (elbow %.2f rad): shoulder->wrist %.3f m, ->palm point %.3f m, ->farthest hand point %.3f m'
          % (best[1], best[0], np.linalg.norm(w+wr @ PALM-s), far))
    env.close()

    h = mujoco.MjModel.from_xml_path(hitch)
    shared = [h.body(i).name for i in range(1, h.nbody) if h.body(i).name != 'pelvis' and 'hand' not in h.body(i).name
              and mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, h.body(i).name) >= 0]
    dp = {n: float(np.abs(m.body_pos[m.body(n).id]-h.body_pos[h.body(n).id]).max()) for n in shared}
    dq = max(min(float(np.abs(m.body_quat[m.body(n).id]-h.body_quat[h.body(n).id]).max()),
                 float(np.abs(m.body_quat[m.body(n).id]+h.body_quat[h.body(n).id]).max())) for n in shared)
    joints = [h.joint(i).name for i in range(h.njnt) if h.joint(i).name.endswith('_joint') and 'hand' not in h.joint(i).name
              and mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, h.joint(i).name) >= 0]
    dr = max(float(np.abs(m.jnt_range[m.joint(n).id]-h.jnt_range[h.joint(n).id]).max()) for n in joints)
    print(f'HITCH {hitch}: {len(shared)} shared bodies, largest body offset difference {max(dp.values()):.3f} m '
          f'({max(dp, key=dp.get)}), largest quaternion difference {dq:.4f}; {len(joints)} shared joints, largest range '
          f'difference {dr:.4f} rad')


if __name__ == '__main__':
    main(*sys.argv[1:])
