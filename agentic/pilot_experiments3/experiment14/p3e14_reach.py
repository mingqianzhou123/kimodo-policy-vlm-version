"""Batch 3, experiment 14: the G1 sizes behind three sentences of the prompt, measured on the robot model Arena's
kinematic planner plans with (HITCH's ``assets/g1/g1.xml``). MuJoCo only, no simulator episode. README '三句尺寸'.

    $HITCH_PYTHON agentic/pilot_experiments3/experiment14/p3e14_reach.py [g1.xml]

The model is found from $HITCH_PYTHON (<HITCH>/.venv/bin/python), as the planner finds HITCH; an argument or $HITCH_G1
overrides. Printed (pelvis frame: forward, left, up; all joints at 0 unless said):

  shoulders   '{side}_shoulder_pitch_link' origins (where the shoulder joint sits)
  top         the highest corner of any geom's bounding box above the pelvis origin
  reach       the largest distance from the right shoulder_pitch_link origin to the right wrist_yaw_link origin (the
              wrist: the point hand_pose moves): (1) experiment 3-10's way, arm joints at 0 and the elbow swept over its
              range; (2) the largest over all seven arm joints within their ranges (random search, then refined)
  forward     with the waist at 0: the farthest forward of the pelvis origin the right wrist gets over the arm joints,
              and its height above the pelvis there
  pitched     the same with everything above the pelvis origin pitched forward 0 and 45 degrees as one piece
"""
import os
import sys
from pathlib import Path

import mujoco
import numpy as np

ARM = ('shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow', 'wrist_roll', 'wrist_pitch', 'wrist_yaw')


def model_path(argv):
    if len(argv) > 1:
        return argv[1]
    if os.environ.get('HITCH_G1'):
        return os.environ['HITCH_G1']
    return str(Path(os.environ['HITCH_PYTHON']).parents[2]/'assets'/'g1'/'g1.xml')


def search(m, d, adr, lo, hi, value, rng, samples=20000, rounds=60):
    """Largest ``value()`` over the arm joints: random samples, then shrinking random steps from the best."""
    def at(q):
        d.qpos[adr] = q
        mujoco.mj_kinematics(m, d)
        return value()
    best_q = max((rng.uniform(lo, hi) for _ in range(samples)), key=at)
    best, step = at(best_q), (hi-lo)/8
    for _ in range(rounds):
        for _ in range(200):
            q = np.clip(best_q+rng.normal(0, 1, len(lo))*step, lo, hi)
            v = at(q)
            if v > best:
                best, best_q = v, q
        step *= .85
    at(best_q)
    return best, best_q


def main(argv):
    path = model_path(argv)
    m = mujoco.MjModel.from_xml_path(path)
    d = mujoco.MjData(m)
    mujoco.mj_resetData(m, d)
    mujoco.mj_forward(m, d)
    print('model', Path(path).name, 'bodies', m.nbody, 'joints', m.njnt, 'keyframes', m.nkey)
    pid = m.body('pelvis').id
    P, R = d.xpos[pid].copy(), d.xmat[pid].reshape(3, 3).copy()
    rel = lambda x: R.T @ (x-P)
    for s in ('left', 'right'):
        print(f'{s} shoulder_pitch_link origin (fwd, left, up) m', rel(d.xpos[m.body(f"{s}_shoulder_pitch_link").id]).round(3).tolist())
    top = max(float(rel(d.geom_xpos[g]+d.geom_xmat[g].reshape(3, 3) @ (m.geom_aabb[g][:3]+m.geom_aabb[g][3:]*np.array([x, y, z])))[2])
              for g in range(m.ngeom) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1))
    low = min(float(rel(d.geom_xpos[g]+d.geom_xmat[g].reshape(3, 3) @ (m.geom_aabb[g][:3]+m.geom_aabb[g][3:]*np.array([x, y, z])))[2])
              for g in range(m.ngeom) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1))
    print('highest / lowest geom corner relative to the pelvis origin m (all joints 0)', round(top, 3), round(low, 3))
    joints = [m.joint(f'right_{j}_joint').id for j in ARM]
    adr = np.array([m.jnt_qposadr[j] for j in joints])
    lo, hi = m.jnt_range[joints][:, 0].copy(), m.jnt_range[joints][:, 1].copy()
    sh, wr = m.body('right_shoulder_pitch_link').id, m.body('right_wrist_yaw_link').id
    dist = lambda: float(np.linalg.norm(d.xpos[wr]-d.xpos[sh]))
    d.qpos[adr] = 0.
    best = (-1., None)
    for e in np.linspace(lo[3], hi[3], 80):
        d.qpos[adr[3]] = e
        mujoco.mj_kinematics(m, d)
        best = max(best, (dist(), float(e)))
    print('reach (1) arm joints 0, elbow swept: shoulder -> wrist %.3f m at elbow %.2f rad' % best)
    rng = np.random.default_rng(0)
    v, q = search(m, d, adr, lo, hi, dist, rng)
    print('reach (2) over all seven arm joints: shoulder -> wrist %.3f m; joints rad' % v, q.round(2).tolist())
    fwd = lambda: float(rel(d.xpos[wr])[0])
    v, q = search(m, d, adr, lo, hi, fwd, rng)
    w = rel(d.xpos[wr])
    print('forward, waist 0: wrist at most %.3f m ahead of the pelvis origin, there %.3f m to the left and %.3f m above it'
          % (v, w[1], w[2]))
    print('elbow range rad', [round(float(lo[3]), 2), round(float(hi[3]), 2)])
    # cell 1c, item a: the same search with everything above the pelvis origin pitched forward as one piece (the
    # interface's torso_pitch goes up to 45 degrees); geometry of the model, not a simulator episode
    for pitch in (0., 45.):
        a = np.radians(pitch)
        tilt = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        v, q = search(m, d, adr, lo, hi, lambda: float((tilt @ rel(d.xpos[wr]))[0]), rng)
        w = tilt @ rel(d.xpos[wr])
        print('pitched %g deg about the pelvis origin: wrist at most %.3f m ahead of it, there %.3f m above it' % (pitch, v, w[2]))


if __name__ == '__main__':
    main(sys.argv)
