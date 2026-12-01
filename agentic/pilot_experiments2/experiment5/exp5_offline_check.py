"""Experiment 5, an approximate check without the simulator (not the pre-freeze check, which runs on development layouts):
would HITCH accept the tool's contact and approach poses (and, for comparison, the reference's pre pose) from the
reference's grasp stance? Synthetic box poses over the table's reset ranges (depth 0.12-0.20 m behind the edge, y over
the task's reset range, yaw +-45 degrees; never an evaluation episode). Start pose: a standing G1 placed 0.1 m behind
the stance and walked there by HITCH (palms at walk_palms, as after the reference's walk); no tracker, no settling.

    HITCH_PYTHON=<HITCH venv python> PYTHONPATH=<HITCH>/src python exp5_offline_check.py <repository root> <seed> <count>
"""
import json, os, sys
from pathlib import Path
import numpy as np
W = Path(sys.argv[1]); sys.path[:0] = [str(W), str(W/'agentic/pilot_experiments2/experiment3'), str(W/'agentic/pilot_experiments2/experiment5'), str(W/'agentic/pilot_experiments2/experiment4')]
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
