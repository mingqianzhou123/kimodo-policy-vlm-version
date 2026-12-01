"""Experiment 5, an approximate check without the simulator (not the pre-freeze check, which runs on development layouts):
would HITCH accept the tool's contact and approach poses (and, for comparison, the reference's pre pose) from the
reference's grasp stance? Synthetic box poses over the table's reset ranges (depth 0.12-0.20 m behind the edge, y over
the task's reset range, yaw +-45 degrees; never an evaluation episode). Start pose: a standing G1 placed 0.1 m behind
the stance and walked there by HITCH (palms at walk_palms, as after the reference's walk); no tracker, no settling.

    HITCH_PYTHON=<HITCH venv python> PYTHONPATH=<HITCH>/src python exp5_offline_check.py <repository root> <seed> <count>

With ``--state <repository root>``: does the planner's helper keep anything between requests? The same reaches executed
with and without the tool's dry runs before each, and in a helper that answered many requests before: the executed
plans' sha256 must be identical; also prints the dry runs' seconds per question.

With ``--hand`` (run with HITCH's own python, WBC_HAND=dex3): how far each link of the open Dex3 hand reaches from
the wrist axis on the palm side, in HITCH's model (every finger joint at its open angle): THUMB_REACH_M of exp5_tool.
"""
import json, os, sys


def hand_extent():
    """Open (every finger joint at HANDS['dex3'].hold) and closed (finger_target closed=True): how far each link reaches
    from the left wrist axis on the palm side, and where along the fingers."""
    import mujoco
    from wbc.robot.hands import HANDS
    from wbc.robot.model import build_model
    hand = HANDS['dex3']
    m = build_model(hand=hand, simulate=True)
    d = mujoco.MjData(m)
    wrist = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'left_wrist_yaw_link')

    def under_wrist(b):
        while b:
            if b == wrist:
                return True
            b = m.body_parentid[b]
        return False
    for closed in (False, True):
        for j in range(m.njnt):
            n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or ''
            if 'hand_' in n:
                side = 'left' if n.startswith('left') else 'right'
                d.qpos[m.jnt_qposadr[j]] = hand.finger_target(side, n.removeprefix(f'{side}_'), closed)
        mujoco.mj_forward(m, d)
        R, p = d.xmat[wrist].reshape(3, 3), d.xpos[wrist]
        print('closed' if closed else 'open')
        seen = set()
        for g in range(m.ngeom):
            b = m.geom_bodyid[g]
            if not under_wrist(b) or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            mid = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid]+m.mesh_vertnum[mid]]
            local = (d.geom_xpos[g]+v@d.geom_xmat[g].reshape(3, 3).T-p)@R   # left wrist frame: x fingers, -y palm side
            k = int(np.argmax(-local[:, 1]))
            line = f"  {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b):28s} palm side {-local[k, 1]:.4f} m at {local[k, 0]:.3f} m along the fingers"
            if line not in seen:
                seen.add(line)
                print(line)


if len(sys.argv) > 1 and sys.argv[1] == '--hand':
    import numpy as np
    hand_extent()
    sys.exit()
from pathlib import Path
import numpy as np
W = Path(sys.argv[2] if sys.argv[1] == '--state' else sys.argv[1]); sys.path[:0] = [str(W), str(W/'agentic/pilot_experiments2/experiment3'), str(W/'agentic/pilot_experiments2/experiment5'), str(W/'agentic/pilot_experiments2/experiment4')]
from kimodo_vla.agent.kinematic import KinematicPlanner, HitchClient, FROM_HITCH
from kimodo_vla.core.types import G1_JOINT_NAMES
from kimodo_vla.oracle.geometry import XmlFK
from kimodo_vla.agent.commands import palm_and_fingers
from exp3_scripted import TaskScript, pose
from exp5_tool import grasp_geometry, planner_check, strip
from kimodo_vla.oracle.grasp_policy import waypoints
FK = XmlFK(str(W/'kimodo_vla/skeleton/assets/g1skel34/xml/g1.xml'), G1_JOINT_NAMES)
opts = json.load(open(W/'agentic/pilot_experiments2/experiment3/exp3_harness.json'))['commanders']['scripted_hitch_main2']['options']
table = {'name': 'table', 'kind': 'region', 'min': [-0.6412, -6.2369, 0.0], 'max': [0.1208, -3.7632, 0.7455], 'top_z': 0.7455}
client = HitchClient(os.environ['HITCH_PYTHON'])
def sample(root, quat, joints):
    rot = np.eye(3)
    wp, wr = FK(np.asarray(joints), np.asarray(root), rot)
    return {'time': 1., 'root_pos': list(root), 'root_quat': list(quat), 'joints': list(joints), 'reference_root_pos': list(root),
            'reference_root_quat': list(quat), 'reference_joints': list(joints), 'wrist_pos': wp.tolist(), 'wrist_rot': wr.tolist()}
q = np.zeros(29); names = list(G1_JOINT_NAMES)
for s in ('left', 'right'):
    q[names.index(f'{s}_hip_pitch_joint')], q[names.index(f'{s}_knee_joint')], q[names.index(f'{s}_ankle_pitch_joint')] = -.1, .3, -.2
import time, hashlib
class Loop: pass
def run(dry, client):
    """the reference's via/over/pre reaches executed one after another from the stance, with or without dry runs before each"""
    yaw = 20.; box = {'name': 'box', 'position': [-0.6412+.16, -4.8, .85], 'yaw_deg': yaw, 'size': [.21]*3,
                      'quat_wxyz': [np.cos(np.radians(yaw)/2), 0, 0, np.sin(np.radians(yaw)/2)]}
    script = TaskScript('pp_box', **opts)
    stance = script.final_stance({'robot': {'pelvis': [-1.5, -4.8, .78], 'heading_deg': 0.}, 'objects': [box, table]}, box)
    planner = KinematicPlanner(W/'x', fk=FK, client=client); planner.hands = np.zeros(2); planner.heading = np.eye(3)
    planner.plan_walk(sample([stance[0]-.1, stance[1], .784], [1, 0, 0, 0], q), {'root_xy': list(stance), 'yaw_deg': 0.})
    world = np.asarray(client.plan(planner.log[-1]['message'])['world'])[-1]
    s = sample(world[:3].tolist(), world[3:7].tolist(), world[7:][FROM_HITCH].tolist())
    loop = Loop(); loop.planner = KinematicPlanner(W/'x', fk=FK, client=client); loop.history = [s]; loop.heading = np.eye(3); loop.hands = np.zeros(2); loop.run = W/'x'
    w = waypoints(box['position'], box['quat_wxyz'], s['root_pos'][:2], script.grasp)
    digests, times = [], []
    o = {'robot': {'pelvis': s['root_pos'], 'heading_deg': 0.}, 'objects': [box]}
    for key in ('via', 'pre'):
        if dry:
            g = grasp_geometry(o); t0 = time.perf_counter()
            planner_check(loop, strip(g['contact']), 0.); planner_check(loop, strip(g['approach']), 0.)
            times.append(time.perf_counter()-t0)
        cmd = {'type': 'hand_pose', 'duration_s': 1.0, 'hands': {sd: pose(sd, w[key][k], w['rotation' if key != 'via' else 'via_rotation'][k]) for k, sd in enumerate(('left', 'right'))}}
        info = loop.planner.start(cmd, {'history': loop.history, 'heading': loop.heading, 'hands': loop.hands, 'folder': W/'x', 'seed': 0, 'index': 0})
        rows = loop.planner.queue
        digests.append(hashlib.sha256(np.ascontiguousarray(rows).tobytes()).hexdigest()[:16])
        # continue from the plan's last row as the next start (the reference the tracker would be on)
        last = np.asarray(client.plan(loop.planner.log[-1]['message'])['world'])[-1]
        loop.history = [sample(last[:3].tolist(), last[3:7].tolist(), last[7:][FROM_HITCH].tolist())]
    return digests, times


def state_main():
    H = os.environ['HITCH_PYTHON']
    a = run(False, HitchClient(H)); b = run(True, HitchClient(H))
    c_client = HitchClient(H); run(True, c_client); c = run(False, c_client)   # same helper, after many earlier requests
    print('no dry runs      ', a[0]); print('dry runs before  ', b[0]); print('same helper later', c[0])
    print('identical:', a[0] == b[0] == c[0]); print('dry-run seconds per question (contact + approach):', [round(t, 2) for t in b[1]])


if sys.argv[1] == '--state':
    state_main()
    sys.exit()
rng = np.random.default_rng(int(sys.argv[2]) if len(sys.argv) > 2 else 0)
rows = []
class Loop: pass
for i in range(int(sys.argv[3]) if len(sys.argv) > 3 else 20):
    yaw = rng.uniform(-45, 45); depth = rng.uniform(.12, .20); y = rng.uniform(-5.6, -3.9)
    box = {'name': 'box', 'position': [-0.6412+depth, y, .7455+.105], 'yaw_deg': yaw,
           'quat_wxyz': [np.cos(np.radians(yaw)/2), 0, 0, np.sin(np.radians(yaw)/2)], 'size': [.21]*3}
    script = TaskScript('pp_box', **opts)
    obs = {'robot': {'pelvis': [-1.5, y, .78], 'heading_deg': 0.}, 'objects': [box, table]}
    stance = script.final_stance(obs, box)
    root0 = [stance[0]-.1, stance[1], .784]
    s0 = sample(root0, [1, 0, 0, 0], q)
    planner = KinematicPlanner(W/'x', fk=FK, client=client)
    planner.hands = np.zeros(2); planner.heading = np.eye(3)
    try:
        planner.plan_walk(s0, {'root_xy': [stance[0], stance[1]], 'yaw_deg': 0.})
    except ValueError as e:
        print('walk refused', e); continue
    world = np.asarray(planner.log[-1]['reply'] and client.plan(planner.log[-1]['message'])['world'])[-1]
    joints = world[7:][FROM_HITCH]
    s1 = sample(world[:3].tolist(), world[3:7].tolist(), joints.tolist())
    loop = Loop(); loop.planner = KinematicPlanner(W/'x', fk=FK, client=client); loop.history = [s1]; loop.heading = np.eye(3); loop.hands = np.zeros(2); loop.run = W/'x'
    o = {'robot': {'pelvis': s1['root_pos'], 'heading_deg': 0.}, 'objects': [box]}
    g = grasp_geometry(o)
    c = planner_check(loop, strip(g['contact']), 0.)
    a = planner_check(loop, strip(g['approach']), 0.)
    w = waypoints(box['position'], box['quat_wxyz'], s1['root_pos'][:2], script.grasp)
    ref = {s: pose(s, w['pre'][k], w['rotation'][k]) for k, s in enumerate(('left', 'right'))}
    r = planner_check(loop, ref, 0.)
    fwd = box['position'][0]-s1['root_pos'][0]
    rows.append((yaw, fwd, c, a, r))
    short = lambda x: 'OK' if x['accepted'] else f"NO {x.get('reason_code','')} {json.dumps({k: round(v,3) for k, v in (x.get('beyond_arm_reach_m') or {}).items()})}"
    print(f"yaw {yaw:+5.1f} box ahead {fwd:.2f} | contact {short(c)} | approach {short(a)} | ref pre {short(r)}", flush=True)
print('contact ok', sum(r[2]['accepted'] for r in rows), 'approach ok', sum(r[3]['accepted'] for r in rows), 'ref ok', sum(r[4]['accepted'] for r in rows), 'of', len(rows))
