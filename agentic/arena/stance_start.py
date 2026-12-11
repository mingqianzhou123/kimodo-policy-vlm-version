"""Command loop, P&PBox: start the robot already standing at a scripted commander's stance (off by default).

Set ``COMMAND_START_AT_STANCE`` to JSON ``{"config": <command-loop configuration>, "commander": <name>}``.
Before the settled start, the robot's root is moved (x, y only; height, heading, joints unchanged, at rest)
to the stance that commander's own rule computes for this layout, from the same inputs its observation
gives it (the box's centre of mass, the table's collider box from ``grasp-scene.json``). The commander's
script must define ``start_stance(observation)``. The settled start then settles there, with the action
integrator (and HEFT's reference frames) re-anchored at the placed pose (``any_heading`` path).
Written for pilot batch 3, experiment 5 (the same stance and grasp for SONIC and HEFT without walking).
What was placed is written to ``<run>/start-at-stance.json``.
"""
import json
import os
from pathlib import Path

import numpy as np


def stance_spec():
    text = os.environ.get('COMMAND_START_AT_STANCE')
    return json.loads(text) if text else None


def load_script(spec, task):
    from kimodo_vla.agent.commander import ScriptedCommander, load_config
    config = load_config(spec['config'])
    c = config['commanders'][spec['commander']]
    if c.get('kind') != 'scripted':
        raise ValueError(f'{spec["commander"]} is not a scripted commander')
    script = ScriptedCommander.from_file(Path(c['_dir'])/c['file'], c['name'], {**c.get('options', {}), 'task': task}).script
    if not hasattr(script, 'start_stance'):
        raise ValueError(f'{c["name"]} has no start_stance(observation)')
    return script


def stance_observation(box_com, table):
    """The part of the command loop's observation the stance rule reads (command_loop.Hooks: 'box' is the box's
    centre of mass, 'table' the PackingTable collider box)."""
    return {'objects': [{'name': 'box', 'position': [float(v) for v in box_com]},
                        {'name': 'table', 'min': list(table['min']), 'max': list(table['max'])}]}


def place_at_commander_stance(env):
    import torch
    spec = stance_spec()
    task = os.environ['COMMAND_TASK']
    if task != 'pp_box':
        raise ValueError('COMMAND_START_AT_STANCE is written for pp_box only')
    run = Path(os.environ['ORACLE_RUN'])
    table = next(c for c in json.loads((run/'grasp-scene.json').read_text())['colliders_near_box'] if 'PackingTable' in c['path'])
    box = env.scene['box'].data.root_com_pos_w[0].detach().cpu().numpy()
    script = load_script(spec, task)
    goal = np.asarray(script.start_stance(stance_observation(box, table)), dtype=float)
    robot = env.scene['robot']
    state = robot.data.root_state_w.clone()
    before = state[0, :7].detach().cpu().numpy().tolist()
    state[0, 0], state[0, 1] = float(goal[0]), float(goal[1])
    state[0, 7:] = 0.
    robot.write_root_pose_to_sim(state[:, :7])
    robot.write_root_velocity_to_sim(state[:, 7:])
    robot.write_joint_state_to_sim(robot.data.joint_pos.clone(), torch.zeros_like(robot.data.joint_vel))
    env.scene.write_data_to_sim()
    env.sim.forward()
    env.scene.update(0.)
    moved = robot.data.root_state_w[0, :2].detach().cpu().numpy()
    if not np.allclose(moved, goal[:2], atol=1e-4):
        raise RuntimeError(f'Robot was not moved: {moved} instead of {goal[:2]}')
    (run/'start-at-stance.json').write_text(json.dumps({
        'spec': spec, 'stance_xy': goal[:2].tolist(), 'root_pose_before': before,
        'root_pose_after': robot.data.root_state_w[0, :7].detach().cpu().numpy().tolist(),
        'box_com_at_placement': box.tolist(), 'table_min': table['min'], 'table_max': table['max'],
        'note': 'root x, y only; height, heading and joints as reset, at rest; then the settled start'}, indent=1))
