"""Experiment 5's geometry tool for P&PBox: what the box's pose and size and the hand's fixed size say about where the
hands can go, and whether the motion planner would accept it from where the robot stands.

Everything is computed from the observation the model already gets (ground truth) and two fixed sizes of the Dex3 hand;
nothing here comes from the reference script's tuned numbers (squeeze, lift height, loosening distance, the height the
hands travel above the box, the clearance above the board) or its order of actions.

  grasp (while the box is not held)
    faces      the two faces to hold: of the box's two horizontal axes, the one closest to the robot's left-right
               line; the left hand's face is the one toward the robot's left. Centre and outward normal of each.
    contact    per hand, the wrist pose (command format: position, palm, fingers) at which the closed hand just touches
               the middle of its face: palm facing into the box, fingers along the face (the box's other horizontal
               axis) pointing away from the robot, the closed hand's farthest point on the palm side (CLOSED_REACH_M from
               the wrist axis) on the face, its contact part (CLOSED_ALONG_M along the fingers) at the face's centre.
               Wrist = face centre - CLOSED_ALONG_M * fingers + CLOSED_REACH_M * outward.
    approach   per hand, the same orientation and place along the face, moved straight out along the face's normal
               until the open hand's thumb tip (OPEN_REACH_M from the wrist axis on the palm side) is at the face; the
               open hand can come no nearer. direction_in = the way in (minus the outward normal).
    planner    for the contact poses and for the approach poses (both hands, one hand_pose each): would the planner
               accept it now, from where the robot stands (``planner_check``)
  place (while the box is carried: both hands closed and the box lifted since they closed)
    box_target           the box's centre resting on the middle of the target board (the board's own turned rectangle)
    move_both_wrists_by  box_target - box centre now: the one move of both wrists that would bring it there
    wrists_after_move    the two wrist positions after that move, and the planner's answer for them
    release_outward      per hand, the horizontal direction away from the box along the line between the wrists
  place after the release (both hands open, the box lifted earlier and no longer on the table): release_outward only

``planner_check`` runs the loop's own planner on a hand_pose (the same code path, retries and leaning as when it is
executed) and puts the planner back as it was: no motion, nothing logged as a command. Its answer is HITCH's: accepted
or not, with the reason code, how far each palm target is beyond the arm's reach (HITCH's own reach check: distance
from the shoulder minus the arm's radius; negative = within), and the body shift HITCH itself suggests (in the robot's
frame), when it gives one.
"""
import copy
import os
from pathlib import Path

import numpy as np

# Sizes of the Dex3 hand in HITCH's model (wbc/robot/hands.py, measured with ``exp5_offline_check.py --hand``), from the
# wrist-yaw link's axis toward the palm side:
# open (every finger joint at HANDS['dex3'].hold): the thumb's tip, 11.41 cm out, 6.2 cm along the fingers; the rest of
# the hand at most 2.5 cm.
OPEN_REACH_M = 0.114
# closed (finger_target closed=True, HANDS['dex3'].grip): the thumb's middle link 5.51 cm out at 10.2 cm along the
# fingers, the index and middle fingers' first links 5.02 cm out at 11.9 cm; the closed hand's contact part is taken
# between them, 11 cm along the fingers.
CLOSED_REACH_M = 0.0551
CLOSED_ALONG_M = 0.11
CHECK_DURATION_S = 1.5    # the command format's default hand_pose duration (DEFAULT_LIMITS hand_default_duration_s)


def obj(observation, name):
    return next((o for o in observation['objects'] if o['name'] == name), None)


def rotation_wxyz(q):
    w, x, y, z = (float(v) for v in q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
                     [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
                     [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])


def robot_axes(observation):
    yaw = np.radians(observation['robot']['heading_deg'])
    return np.array([np.cos(yaw), np.sin(yaw), 0.]), np.array([-np.sin(yaw), np.cos(yaw), 0.])


def unit(v):
    v = np.asarray(v, float)
    return v/max(np.linalg.norm(v), 1e-12)


def grasp_geometry(observation):
    """Faces, contact and approach poses (no planner answer)."""
    box = obj(observation, 'box')
    centre = np.asarray(box['position'], float)
    rot = rotation_wxyz(box['quat_wxyz'])
    size = np.asarray(box.get('size') or [.21, .21, .21], float)
    ahead, left = robot_axes(observation)
    horizontal = sorted(range(3), key=lambda i: abs(rot[2, i]))[:2]
    a = max(horizontal, key=lambda i: abs(rot[:, i] @ left))
    b = next(i for i in horizontal if i != a)
    outward_left = rot[:, a]*np.sign(rot[:, a] @ left or 1.)
    fingers = rot[:, b]*np.sign(rot[:, b] @ ahead or 1.)
    out = {'faces': {}, 'contact': {}, 'approach': {}}
    for side, outward in (('left', outward_left), ('right', -outward_left)):
        face = centre+outward*size[a]/2
        palm = -outward
        contact = face-CLOSED_ALONG_M*fingers+CLOSED_REACH_M*outward
        out['faces'][side] = {'centre': face.tolist(), 'outward': outward.tolist()}
        out['contact'][side] = {'position': contact.tolist(), 'palm': palm.tolist(), 'fingers': fingers.tolist()}
        out['approach'][side] = {'position': (contact+(OPEN_REACH_M-CLOSED_REACH_M)*outward).tolist(), 'palm': palm.tolist(),
                                 'fingers': fingers.tolist(), 'direction_in': palm.tolist()}
    return out


def over_board(xy, layer):
    """Is the ground point ``xy`` over the target board: inside the board's own turned rectangle (``oriented``: centre,
    yaw_deg, size), else inside its axis-aligned region. Arena turns the shelf up to +-15 degrees, and the axis-aligned
    region then reaches past the board in front of the shelf (reverse_check 90001 / 90002, 2026-12-07)."""
    o = layer.get('oriented')
    if not o:
        return all(layer['min'][i] <= xy[i] <= layer['max'][i] for i in (0, 1))
    yaw = np.radians(o['yaw_deg'])
    d = np.asarray(xy[:2], float)-np.asarray(o['center'][:2], float)
    along, across = np.cos(yaw)*d[0]+np.sin(yaw)*d[1], -np.sin(yaw)*d[0]+np.cos(yaw)*d[1]
    return bool(abs(along) <= o['size'][0]/2 and abs(across) <= o['size'][1]/2)


def board_centre(layer):
    """Centre of the target board's top: its turned rectangle when the observation has it, else its region."""
    if layer.get('oriented'):
        xy = np.asarray(layer['oriented']['center'][:2], float)
    else:
        xy = (np.asarray(layer['min'][:2], float)+np.asarray(layer['max'][:2], float))/2
    return np.r_[xy, float(layer['max'][2])]


def place_geometry(observation):
    box = obj(observation, 'box')
    centre = np.asarray(box['position'], float)
    size = np.asarray(box.get('size') or [.21, .21, .21], float)
    rot = rotation_wxyz(box['quat_wxyz'])
    up = max(range(3), key=lambda i: abs(rot[2, i]))     # the box's axis closest to vertical
    target = board_centre(obj(observation, 'shelf_target_layer'))+[0, 0, size[up]/2]
    move = target-centre
    wrists = {s: np.asarray(observation['robot']['wrists'][s]['position'], float) for s in ('left', 'right')}
    out = unit((wrists['left']-wrists['right'])*[1, 1, 0])
    return {'box_target': target.tolist(), 'move_both_wrists_by': move.tolist(),
            'wrists_after_move': {s: (w+move).tolist() for s, w in wrists.items()},
            'release_outward': {'left': out.tolist(), 'right': (-out).tolist()}}


# ---- the planner's answer -------------------------------------------------------------------
def _reach_details(replies):
    """HITCH's details from the first refused reply (the upright attempt): reason, per-arm reach, its suggestion."""
    for entry in replies:
        reply = entry.get('reply') or {}
        if not reply.get('ok') and reply.get('details'):
            return reply['details'], entry.get('message', {}).get('frame')
    return None, None


def planner_check(loop, hands, heading_deg):
    """Would the loop's planner accept ``hand_pose`` to ``hands`` ({side: position, palm, fingers}) now? Runs the planner's
    own ``start`` (same retries and leaning as for an executed command) and restores it as it was."""
    planner = getattr(loop, 'planner', None)
    if planner is None or not hasattr(planner, 'log') or not loop.history:
        return None
    command = {'type': 'hand_pose', 'duration_s': CHECK_DURATION_S, 'hands': hands}
    if hasattr(planner, 'connect'):
        planner.connect()                # the helper starts here, so the dry run below is marked as one from the start
    saved, logged = dict(planner.__dict__), len(planner.log)
    context = {'history': loop.history, 'heading': loop.heading, 'hands': copy.copy(loop.hands),
               'folder': loop.run/'loop'/'tool-check', 'seed': 0, 'index': None}
    answer, replies = {}, []
    client = planner.client
    if client is not None:
        client.exp5_dry_run = True       # read by DryRunAudit: this request is a dry run
    try:
        info = planner.start(command, context)
        answer['accepted'] = True
        lean = (info.get('plan') or {}).get('lean_deg')
        if lean:
            answer['with_torso_lean_deg'] = lean
    except ValueError as exc:
        answer['accepted'] = False
        answer['reason'] = str(exc).split(' {')[0][:200]
    except Exception as exc:     # the helper itself failed: no answer, the episode goes on
        answer = {'accepted': None, 'reason': f'planner check failed: {type(exc).__name__}'}
    finally:
        replies = planner.log[logged:]
        client = planner.client
        if client is not None:
            client.exp5_dry_run = False
        del planner.log[logged:]
        planner.__dict__.clear()
        planner.__dict__.update(saved)
        planner.client = client          # keep the helper process if this call started it
    if answer['accepted'] is False:
        details, frame = _reach_details(replies)
        if details:
            if details.get('reason'):
                answer['reason_code'] = details['reason']
            beyond = {}
            for side, arm in (details.get('arms') or {}).items():
                if isinstance(arm, dict) and 'distance_m' in arm and 'absolute_radius_m' in arm:
                    beyond[side] = float(arm['distance_m'])-float(arm['absolute_radius_m'])
            if beyond:
                answer['beyond_arm_reach_m'] = beyond
            shift = (details.get('suggestion') or {}).get('translation_O_m')
            if shift is not None and frame is not None:
                world = rotation_z(frame[2])@np.asarray(shift, float)
                ahead, left = robot_axes({'robot': {'heading_deg': heading_deg}})
                answer['planner_suggests_body_shift_m'] = {'forward': float(world@ahead), 'left': float(world@left)}
    return answer


def rotation_z(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def strip(poses, keys=('position', 'palm', 'fingers')):
    return {side: {k: p[k] for k in keys} for side, p in poses.items()}


def tool_block(observation, state, loop=None):
    """The block put into the observation (key ``geometry_tool``). ``state``: 'free' (the box not carried; the grasp
    part), 'carrying' (the place part) or 'released' (hands open after the box was lifted, off the table: only the
    outward directions)."""
    heading = observation['robot']['heading_deg']
    if state == 'released':
        return {'place': {'release_outward': place_geometry(observation)['release_outward']}}
    if state == 'free':
        g = grasp_geometry(observation)
        planner = None
        if loop is not None:
            planner = {'contact': planner_check(loop, strip(g['contact']), heading),
                       'approach': planner_check(loop, strip(g['approach']), heading)}
        return {'grasp': {**g, 'planner_would_accept': planner}}
    p = place_geometry(observation)
    planner = None
    if loop is not None:
        planner = planner_check(loop, {s: {'position': w} for s, w in p['wrists_after_move'].items()}, heading)
    return {'place': {**p, 'planner_would_accept_wrists_after_move': planner}}


# ---- development check only: do dry runs change what is executed? ---------------------------------
class DryRunAudit:
    """Wraps the loop planner's HITCH client (``audit_dry_runs`` in a commander's spec; development checks only).
    Every request that is not a dry run is also sent to a second helper process that never sees a dry run; the
    sha256 of both replies' planned frames goes to ``loop/dryrun-audit.jsonl``. Identical hashes on every executed
    request = the dry runs before it changed nothing in what was executed."""

    def __init__(self, inner, twin, run):
        self.inner, self.twin, self.path = inner, twin, Path(run)/'loop'/'dryrun-audit.jsonl'
        self.exp5_dry_run = False
        self.hand = getattr(inner, 'hand', None)

    def plan(self, message):
        import hashlib
        import json
        reply = self.inner.plan(message)
        if not self.exp5_dry_run:
            twin = self.twin.plan(message)
            digest = lambda r: hashlib.sha256(json.dumps(r.get('world'), separators=(',', ':')).encode()).hexdigest() \
                if r.get('ok') else f"refused {r.get('code')}"
            row = {'main': digest(reply), 'twin': digest(twin), 'same': digest(reply) == digest(twin),
                   'request': sorted(message['request'])}
            with self.path.open('a') as f:
                f.write(json.dumps(row)+'\n')
        return reply


def install_dry_run_audit(planner, run):
    """Make ``planner.connect`` hand out a DryRunAudit around its client (and a twin helper started the same way)."""
    from kimodo_vla.agent.kinematic import HitchClient
    original = planner.connect

    def connect():
        client = original()
        if not isinstance(client, DryRunAudit):
            python = planner.settings['hitch_python'] or os.environ.get('HITCH_PYTHON')
            planner.client = client = DryRunAudit(client, HitchClient(python, planner.settings['hand']), run)
        return client
    planner.connect = connect
