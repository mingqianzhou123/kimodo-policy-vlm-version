"""Experiment 5's two new arms on P&PBox (rules in experiment5/README.md), both built on experiment 4's ladder.

tool arm      ``ToolCommander``: exactly ladder step 1 (``LadderCommander``, step 1: stance, carrying and stepping back
              from the reference; the model gives hand_pose, hand and done), plus the geometry tool's block in the
              observation (key ``geometry_tool``, ``exp5_tool.tool_block``) and one more paragraph after step 1's note.
reverse arm   ``ReverseCommander``: the model gives walk, turn, pelvis_height, torso_pitch (carrying too), hand and done.
              A model hand_pose is only the trigger "move the hands now": its content is not used; the reference's
              hand motions for the state at that moment run instead (one segment, see ``segment_for``), each computed
              when due with the reference script's own methods (scripted_hitch_main2's options). The trigger counts
              toward the budgets; the segment's further commands do not (``budget_exempt``). A refused reference
              command drops the rest of its segment and the planner's reason goes back to the model.

Two scripted stand-ins for the model, for the checks on development layouts (no VLM): ``ToolFollower`` reaches only to
what the tool block says (approach, then contact), closes, lifts, places by the tool's move and opens;
``ReferenceAsModel`` is the reference script driving the reverse arm (its hand_pose commands become triggers).
"""
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'experiment3'))
sys.path.insert(0, str(HERE.parent/'experiment4'))
sys.path.insert(0, str(HERE))
from exp4_ladder import NOTES, REASONS, TAKEN, LadderCommander, hands, obj  # noqa: E402
from exp5_tool import install_dry_run_audit, over_board, tool_block  # noqa: E402
import exp3_scripted  # noqa: E402  (pose, waypoints, heading: the reference script's own functions)

from kimodo_vla.agent.commands import CommandError, validate  # noqa: E402

TOOL_NOTE = (
    'Each observation also has a block geometry_tool, computed by the system from the box\'s pose and size and the fixed '
    'size of the robot\'s hand. While the box is not held, its grasp part gives: the two faces of the box to hold (centre '
    'and outward direction of each; the left hand\'s face is the one toward the robot\'s left); for each hand, the wrist '
    'position, palm and finger directions with which the closed hand (fingers and thumb curled) just touches the middle '
    'of its face (contact); at the contact pose the closed hand only touches the face and presses on it with no force, '
    'so it does not hold the box there; for each hand, the same orientation and place along the face, moved straight out from it '
    'until the tip of the open hand\'s thumb, which sticks out 0.114 m from the wrist on the palm side, is at the face, '
    'so that an open hand comes no nearer to the face than this (approach), and the direction in toward the face; and '
    'whether the motion planner would accept a hand_pose to the contact poses and to '
    'the approach poses from where the robot stands now, with its reason, how far each target is beyond the arm\'s '
    'reach and the body shift the planner suggests when it would not. While the box is held, its place part gives: '
    'where the box\'s centre would rest on the middle of the target board, how far both wrists would have to move '
    'together to bring it there, the wrist positions after that move and whether the planner would accept them from '
    'where the robot stands now, and for each hand the outward direction away from the box. After both hands have '
    'opened, once the box has been lifted and is off the table, its place part gives only those outward directions. '
    'The block only describes; it commands nothing.')

REVERSE_NOTE = (
    'In this run the hand and arm targets are not yours. When you send a hand_pose command, its content is not used: '
    'the system moves the hands for the situation at that moment instead. With the box on the table and both hands '
    'open, it brings the open hands beside the box; with both hands closed and the box not yet lifted, it grips the '
    'box, lifts it and brings it toward the body; with the box held and not yet over the target board, it brings the '
    'box to the height for going in under the board above; with the held box over the target board, it sets the box '
    'down on the board and loosens the grip; with both hands open after the box has been lifted, it moves the hands '
    'off the box. These hand targets are computed from the box\'s pose. If the planner cannot carry one out, it is not '
    'executed and you are told the planner\'s reason. You give walk, turn, pelvis_height, torso_pitch, hand (open or '
    'close) and done, and send hand_pose when the hands should move.')

REVERSE_REASONS = {
    'mixed': 'the system moves the hands only when both hands are open or both are closed',
    'none': 'with the box neither on the table nor held, and never lifted, the system has no hand motion',
    'nothing': 'the system\'s hand motion for this situation has nothing left to do',
}


class Carrying:
    """``carrying``: both hands closed and the box lifted (held: lifted_height_m above where it started, both hands
    closed) at some moment since they closed. Height alone does not do: the reference carries the box into the shelf
    with its centre about where it started on the table (the target board is lower than the table top)."""
    lifted_since_close = lifted_once = False

    def update_carrying(self, observation):
        closed = hands(observation)
        if not all(closed):
            self.lifted_since_close = False
        elif self.held(observation):
            self.lifted_since_close = self.lifted_once = True
        return self.lifted_since_close

    def on_table(self, observation):
        """The box's centre over the table's region and less than lifted_height_m above where it started."""
        box, table = obj(observation, 'box'), obj(observation, 'table')
        p = box['position']
        return (table['min'][0] <= p[0] <= table['max'][0] and table['min'][1] <= p[1] <= table['max'][1]
                and p[2]-self.rest_z < self.lifted_height_m)

    def tool_state(self, observation):
        if self.carrying(observation):
            return 'carrying'
        if not any(hands(observation)) and self.lifted_once and not self.on_table(observation):
            return 'released'
        return 'free'

    def carrying(self, observation):
        return all(hands(observation)) and self.lifted_since_close


class ToolCommander(Carrying, LadderCommander):
    """Ladder step 1 with the geometry tool's block in every observation the model gets. Everything but ``ask_model``
    is LadderCommander's step 1; ``ask_model`` is its step 1 with the block and one more paragraph."""

    def __init__(self, vlm, reference, lifted_height_m, audit_dry_runs=False):
        super().__init__(1, vlm, reference, lifted_height_m)
        self.audit_dry_runs = bool(audit_dry_runs)      # development checks only (tool_check)

    def bind(self, loop):
        super().bind(loop)
        if self.audit_dry_runs:
            install_dry_run_audit(loop.planner, loop.run)

    def next(self, observation, image=None, error=None):
        if self.rest_z is None:
            self.rest_z = obj(observation, 'box')['position'][2]
        self.update_carrying(observation)
        return super().next(observation, image, error)

    def ask_model(self, observation, image, error):
        begin = time.perf_counter()
        block = tool_block(observation, self.tool_state(observation), self.loop)
        self.log('tool block', time=observation.get('time_s'), block=block, seconds=time.perf_counter()-begin)
        shown = {**observation, 'geometry_tool': block,
                 'task': f"{observation.get('task', '')}\n{NOTES[1]}\n{TOOL_NOTE}"}
        record = self.vlm.next(shown, image, error if self.last_source == 'model' else None)
        record['ladder'] = {'step': 1, 'source': 'model', 'arm': 'tool',
                            'item': None if self.segment is None else self.segment['cond']}
        record['geometry_tool'] = block      # the loop logs the observation without it: keep it with the call
        command = record.get('command')
        if command is not None and command['type'] in TAKEN[1]:
            record['not_executed'] = REASONS[1]
        self.last_source = 'model'
        return record


class ReverseCommander(Carrying, LadderCommander):
    """Stance by the model, hand targets by the reference on each hand_pose trigger (README: reverse arm)."""

    def __init__(self, vlm, reference, lifted_height_m):
        super().__init__(1, vlm, reference, lifted_height_m)
        self.step = 'reverse'
        self.pending = []              # the rest of the running segment: (phase, item)
        self.waypoints = None          # the last reach segment's waypoints (squeeze and lift use them, as the script)
        self.module = exp3_scripted

    # ---- the state ----------------------------------------------------------------------------
    def over_board(self, observation):
        return over_board(obj(observation, 'box')['position'], obj(observation, 'shelf_target_layer'))

    # ---- the reference's hand motions, by state ---------------------------------------------------
    def segment_for(self, observation):
        """(phase, [items]) for a trigger now, or (reason key, None). Items are commands or callables of the
        observation computed when due (None = nothing to do), with the reference script's own methods and options."""
        s, m = self.script, self.module
        closed = hands(observation)
        held = self.carrying(observation)
        both = lambda w, key, rot: {side: m.pose(side, w[key][i], w[rot][i]) for i, side in enumerate(('left', 'right'))}
        if any(closed) and not all(closed):
            return 'mixed', None
        if not any(closed) and self.on_table(observation):
            box = obj(observation, 'box')
            w = m.waypoints(box['position'], box['quat_wxyz'], observation['robot']['pelvis'][:2], s.grasp)
            w['over'] = np.asarray(w['pre']).copy()
            w['over'][:, 2] += s.over_m
            self.waypoints = w
            return 'reach', [
                {'type': 'hand_pose', 'hands': both(w, 'via', 'via_rotation'), 'duration_s': s.grasp['raise_s']},
                {'type': 'hand_pose', 'hands': both(w, 'over', 'rotation'), 'duration_s': s.grasp['advance_s']},
                {'type': 'hand_pose', 'hands': both(w, 'pre', 'rotation'), 'duration_s': 1.0}]
        if all(closed) and not held and self.on_table(observation):
            w = self.waypoints
            if w is None:
                box = obj(observation, 'box')
                w = m.waypoints(box['position'], box['quat_wxyz'], observation['robot']['pelvis'][:2], s.grasp)
            items = [{'type': 'hand_pose', 'hands': both(w, 'squeeze', 'rotation'), 'duration_s': s.grasp['squeeze_s']},
                     {'type': 'hand_pose', 'hands': both(w, 'lift', 'rotation'), 'duration_s': s.grasp['lift_s']}]
            if s.tuck_m:
                def tuck(o, w=w):
                    # the script's tuck: toward the body, never nearer than 0.15 m in front of the pelvis (exp3_scripted)
                    ahead = np.array([np.cos(m.heading(o)), np.sin(m.heading(o)), 0.])
                    forward = float(np.dot(np.mean(np.asarray(w['lift']), axis=0)[:2]-np.asarray(o['robot']['pelvis'][:2]), ahead[:2]))
                    t = {'tuck': np.asarray(w['lift'])-ahead*float(np.clip(forward-.15, 0., s.tuck_m)), 'rotation': w['rotation']}
                    return {'type': 'hand_pose', 'hands': both(t, 'tuck', 'rotation'), 'duration_s': 1.2}
                items.append(tuck)
            return 'grip', items
        if held and not self.over_board(observation):
            return 'insert', [lambda o: s.held_move(o, s.insert_dz(o), 2.0), s.insert_check]
        if held:
            return 'set_down', [s.set_down, s.loosen]
        if not any(closed) and self.lifted_once and not self.on_table(observation):
            def release(o):
                # the script's release after the opening (place_by_walk): out 6 cm along the wrists' line, up 4 cm
                l, r = (np.asarray(o['robot']['wrists'][k]['position'], float) for k in ('left', 'right'))
                out = (l-r)*[1, 1, 0]
                out = .06*out/max(np.linalg.norm(out), 1e-9)
                return {'type': 'hand_pose', 'duration_s': 1.0, 'hands': {'left': {'position': (l+out+[0, 0, .04]).tolist()},
                                                                          'right': {'position': (r-out+[0, 0, .04]).tolist()}}}
            return 'release', [release]
        return 'none', None

    def first_due(self, items, observation):
        """Pop items until one gives a command; None if none does."""
        while items:
            item = items.pop(0)
            raw = item(observation) if callable(item) else item
            if raw is not None:
                return raw
        return None

    def checked(self, raw, observation):
        try:
            return validate(raw, self.ref.limits, observation['robot']['pelvis']), None
        except CommandError as exc:
            return None, str(exc)

    # ---- one decision -------------------------------------------------------------------------------
    def next(self, observation, image=None, error=None):
        if self.rest_z is None:
            self.rest_z = obj(observation, 'box')['position'][2]
        self.update_carrying(observation)
        last = observation.get('last_command') or {}
        if self.pending and last.get('status') == 'planner_refused':
            self.log('segment dropped: refused by the planner', phase=self.pending[0][0], error=last.get('error'),
                     time=observation.get('time_s'))
            self.pending = []
        while self.pending:
            phase, item = self.pending.pop(0)
            raw = item(observation) if callable(item) else item
            if raw is None:
                continue
            record = self.reference_record(raw, observation, phase)
            record['ladder']['arm'] = 'reverse'
            return record
        return self.ask_model(observation, image, error)

    def ask_model(self, observation, image, error):
        shown = {**observation, 'task': f"{observation.get('task', '')}\n{REVERSE_NOTE}"}
        record = self.vlm.next(shown, image, error)
        record['ladder'] = {'step': 'reverse', 'source': 'model', 'arm': 'reverse'}
        self.last_source = 'model'
        command = record.get('command')
        if command is None or command['type'] != 'hand_pose':
            return record
        phase, items = self.segment_for(observation)
        record['ladder'].update(trigger=phase, replaced=command)
        raw = self.first_due(items, observation) if items else None
        if raw is None:
            reason = REVERSE_REASONS['nothing' if items is not None else phase]
            record['not_executed'] = reason
            self.log('trigger not executed', phase=phase, reason=reason, time=observation.get('time_s'))
            return record
        executed, problem = self.checked(raw, observation)
        if executed is None:
            record['not_executed'] = f'the system\'s hand motion was not a valid command ({problem})'
            return record
        record['command'] = executed
        self.pending = [(phase, item) for item in items]
        self.log('trigger', phase=phase, left_in_segment=len(self.pending), time=observation.get('time_s'))
        return record


# ---- stand-ins for the model, for the development checks (no VLM) ---------------------------------
class ToolFollower:
    """Reaches only to the tool's poses: approach with open hands, closes, contact with closed hands; then this check's
    own press: each wrist press_m further in along its face's inward direction, kept while it lifts 0.15 m and while it
    moves the box by the tool's place move (press_m, lift_m, out_m are this check's own numbers, not the tool's and not
    the reference's); opens; moves the hands out along the tool's outward directions (given after the release); done.

    press_m (2026-12-08, coordinator; README): the closed hand's thickness on the palm side, CLOSED_REACH_M, so the
    pressed wrist target lies on the face's plane. Chosen once from the hand model, not tuned on outcomes. press_m 0
    is the first version (touch only; 0 of 4 lifts on development layouts, 2026-12-07)."""

    def __init__(self, task=None, lift_m=.15, out_m=.10, press_m=None):
        from exp5_tool import CLOSED_REACH_M
        self.lift_m, self.out_m = float(lift_m), float(out_m)
        self.press_m = CLOSED_REACH_M if press_m is None else float(press_m)
        self.stage = 'approach'
        self.pressed = self.inward = None

    def next(self, observation):
        block = observation.get('geometry_tool') or {}
        closed = hands(observation)
        wrists = observation['robot']['wrists']
        if self.stage == 'opened' and not any(closed):
            self.stage = 'end'
            out = (block.get('place') or {}).get('release_outward')     # the tool's, after the opening
            if out is None:
                return None
            return {'type': 'hand_pose', 'duration_s': 1.0, 'hands': {
                s: {'position': (np.asarray(wrists[s]['position'])+self.out_m*np.asarray(out[s])).tolist()} for s in ('left', 'right')}}
        if 'grasp' in block and not any(closed):
            g = block['grasp']
            if self.stage == 'approach':
                self.stage = 'close'
                return {'type': 'hand_pose', 'duration_s': 1.5, 'hands': {
                    s: {k: g['approach'][s][k] for k in ('position', 'palm', 'fingers')} for s in ('left', 'right')}}
            if self.stage == 'close':
                self.stage = 'contact'
                return {'type': 'hand', 'left': 'close', 'right': 'close'}
            return None
        if 'grasp' in block and all(closed) and self.stage == 'contact':
            g = block['grasp']
            self.stage = 'press' if self.press_m else 'lift'
            self.inward = {s: np.asarray(g['approach'][s]['direction_in'], float) for s in ('left', 'right')}
            self.pressed = {s: np.asarray(g['contact'][s]['position'], float)+self.press_m*self.inward[s] for s in ('left', 'right')}
            return {'type': 'hand_pose', 'duration_s': 1.0, 'hands': g['contact']}
        if 'grasp' in block and all(closed) and self.stage == 'press':
            self.stage = 'lift'
            return {'type': 'hand_pose', 'duration_s': 1.0, 'hands': {s: {'position': self.pressed[s].tolist()} for s in ('left', 'right')}}
        if 'grasp' in block and all(closed) and self.stage == 'lift':
            self.stage = 'lifted'
            # from the pressed targets (not the measured wrists, which sit outside the face): the press is kept
            base = self.pressed or {s: np.asarray(wrists[s]['position'], float) for s in ('left', 'right')}
            return {'type': 'hand_pose', 'duration_s': 1.5, 'hands': {
                s: {'position': (base[s]+[0, 0, self.lift_m]).tolist()} for s in ('left', 'right')}}
        if 'place' in block and all(closed) and self.stage in ('lifted', 'carried'):
            p = block['place']
            self.stage = 'placed'
            # the tool's move, each wrist still press_m in along the line between the wrists (the tool's outward)
            out = p.get('release_outward') or {'left': [0, 0, 0], 'right': [0, 0, 0]}
            return {'type': 'hand_pose', 'duration_s': 2.0, 'hands': {
                s: {'position': (np.asarray(p['wrists_after_move'][s], float)-self.press_m*np.asarray(out[s], float)).tolist()}
                for s in ('left', 'right')}}
        if all(closed) and self.stage == 'placed':
            self.stage = 'opened'
            return {'type': 'hand', 'left': 'open', 'right': 'open'}
        return None


class ReferenceAsModel:
    """The reference script as the reverse arm's model: its walks, turns, postures and hand toggles as they are, and
    one hand_pose (a trigger) for each run of consecutive hand_pose commands of the script."""

    def __init__(self, task='pp_box', extra_trigger_after_lift=False, **options):
        self.script = exp3_scripted.TaskScript(task, **options)
        self.last = None
        # development check only: one more hand_pose trigger right after the lift, the box still over the table
        self.extra = bool(extra_trigger_after_lift)
        self.stashed = None

    def next(self, observation):
        if self.stashed is not None:
            command, self.stashed = self.stashed, None
            self.last = command['type']
            return command
        while True:
            command = self.script.next(observation)
            if command is None:
                return None
            if command['type'] == 'hand_pose' and self.last == 'hand_pose':
                continue        # the trigger before already ran the reference's whole segment
            if (self.extra and command['type'] == 'walk' and self.last == 'hand_pose'
                    and all(hands(observation)) and self.script.stage == 'grasp'):
                self.extra, self.stashed = False, command
                w = observation['robot']['wrists']['left']['position']
                return {'type': 'hand_pose', 'duration_s': 1.0, 'hands': {'left': {'position': w}}}
            self.last = command['type']
            return command


def make_commander(spec, config, make, task):
    """Built by serve_oracle.py for a commander of kind 'ladder' whose file is this one: ``arm`` ('tool',
    'reverse', 'program' (exp5_program.py), 'vision' or 'vision_check' (exp5_vision.py)), the model ``vlm`` and the reference ``reference`` (names in the configuration), ``thresholds``."""
    import json
    if task != 'pp_box':
        raise ValueError('Experiment 5 is built for P&PBox only')
    if spec['arm'] == 'program':        # the added "write a program" control (exp5_program.py)
        from exp5_program import make_program_commander
        return make_program_commander(spec, config)
    if spec['arm'] in ('vision', 'vision_check'):    # the added "see the positions yourself" cell (exp5_vision.py)
        from exp5_vision import make_vision_commander
        return make_vision_commander(spec, config, make)
    commanders = config['commanders']
    vlm, reference = make(commanders[spec['vlm']]), make(commanders[spec['reference']])
    thresholds = json.loads((Path(spec['_dir'])/spec['thresholds']).read_text())
    lifted = thresholds['lifted_height_m']
    lifted = lifted['value'] if isinstance(lifted, dict) else lifted
    if spec['arm'] == 'tool':
        return ToolCommander(vlm, reference, lifted, audit_dry_runs=spec.get('audit_dry_runs', False))
    return ReverseCommander(vlm, reference, lifted)
