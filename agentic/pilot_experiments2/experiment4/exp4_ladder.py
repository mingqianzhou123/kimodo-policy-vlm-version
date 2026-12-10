"""Experiment 4's cumulative replacement ladder (plan v3, section 6.2) for P&PBox: one commander per step.

The model (a VLM commander of experiment 3, frozen configuration) and the reference policy (experiment 3's scripted
``TaskScript`` with the ``scripted_hitch_main2`` options, 57/60 on the official layouts) are combined. Each decision
belongs to one of the five links, and in this command set each link's decision is carried by one kind of command:

  link 1  stance and posture      walk, turn, pelvis_height, torso_pitch (and carrying the box to the place stance)
  link 2  key-part targets        hand_pose (grasp poses, lift, set-down, loosening, moving the hands off)
  link 3  arrival                 no command: closed-loop correction (planner setting wrist_feedback, step 3)
  link 4  contact                 no command: the box fixed to the hands (simulator, attach_box, step 4)
  always the model's below 5      hand open / close, done, and when to do what

Step k gives the reference every decision of links 1..k. The reference policy runs as written; its commands are
tagged with the link they serve. Where its next command is one the model owns, the model is asked instead, as often
as it likes, until the state the reference would have reached is there (below); then the reference goes on:

  step 1   reference: walk to the grasp stance; after the lift, carry the box to the shelf and in over the board;
           after the release, step back. Model: everything with the hands in between.
           Hand-over back to the reference: the box at least lifted_height_m above where it rested with both hands
           closed (pick), both hands open and both wrists loosen_clear_m outside the box's sides (place).
  step 2+  reference: all motion. Model: close the hands (back to the reference when both are closed), open them
           (when both are open), and done.
  step 0 / 5  the model alone (exactly experiment 3's VLM commander) / the reference alone (exactly the script).

What the model owns no longer at a step is not executed if it sends it: the loop logs it like a planner refusal
(``not_executed``) and the reason goes back to the model. The model's commands and calls count toward the
budgets (40 commands, 60 calls, three invalid replies in a row); the reference's do not (``budget_exempt``). The
model's task line gets one paragraph saying which commands are done for it (``NOTES``); the frozen prompt is
otherwise unchanged. Records carry ``ladder`` (source and the reference item it stands for) into vlm.jsonl.
"""
import json
from pathlib import Path

import numpy as np

from kimodo_vla.agent.commands import CommandError, validate

STANCE = ('walk', 'turn', 'pelvis_height', 'torso_pitch')
TAKEN = {1: STANCE, 2: STANCE+('hand_pose',), 3: STANCE+('hand_pose',), 4: STANCE+('hand_pose',)}
REFERENCE_KINDS = {1: ('stance',), 2: ('stance', 'hands'), 3: ('stance', 'hands'), 4: ('stance', 'hands')}

NOTES = {
    1: ('In this run part of the work is done for you. Walking, turning, pelvis height and torso lean are not yours: '
        'the robot is first walked to a stance in front of the box from which it can grasp it; when the box has been '
        'lifted off the table with both hands closed, the robot carries it to the shelf and holds it inside, over the '
        'target board; when both hands are open and clear of the box, the robot steps back. walk, turn, pelvis_height '
        'and torso_pitch commands are not executed. You give the hand_pose and hand commands, and done.'),
    2: ('In this run most of the work is done for you. All body and arm motion is not yours: the robot walks to the box '
        'and puts its open hands beside it; when both hands are closed, it grips and lifts the box, carries it to the '
        'shelf and sets it down on the target board; when both hands are open, it moves them off the box and steps '
        'back. walk, turn, pelvis_height, torso_pitch and hand_pose commands are not executed. You give the hand '
        'commands (open or close), and done.'),
}
NOTES[3] = NOTES[4] = NOTES[2]
REASONS = {1: 'walking, turning, pelvis height and torso lean are done by the system in this run; you give hand_pose, '
              'hand and done',
           2: 'all body and arm motion is done by the system in this run; you give hand (open or close) and done'}
REASONS[3] = REASONS[4] = REASONS[2]

# The reference's queues (scripted_hitch_main2 options), item by item: (kind, condition). kind 'stance' = link 1,
# 'hands' = link 2, 'hand' = open / close / the end, always the model's below step 5. The condition of the last item
# of a run of model-owned items is the state at which the reference takes over again.
GRASP_TAGS = [('hands', None), ('hands', None), ('hands', None), ('hand', 'closed'), ('hands', None),
              ('hands', 'lifted'), ('stance', 'tuck'), ('stance', None)]   # via over pre close squeeze lift tuck back
PLACE_TAGS = [('stance', None), ('stance', None), ('stance', None), ('hands', None), ('hands', None),
              ('hand', 'opened'), ('hands', 'clear'), ('stance', None), ('hand', None), ('hand', None)]
#             insert, insert check, walk in, set down, loosen, open, release (hands off), step back, open, open


def obj(observation, name):
    return next((o for o in observation['objects'] if o['name'] == name), None)


def hands(observation):
    return [observation['robot']['hands'][s] == 'closed' for s in ('left', 'right')]


class LadderCommander:
    def __init__(self, step, vlm, reference, lifted_height_m):
        if step not in range(6):
            raise ValueError(step)
        self.step, self.vlm, self.ref = int(step), vlm, reference
        self.script = reference.script
        self.needs_image = self.step < 5
        self.lifted_height_m = float(lifted_height_m)
        self.queue, self.segment = [], None
        self.last_source, self.stopped, self.rest_z, self.loop = None, False, None, None
        self.events = []

    def bind(self, loop):
        self.loop = loop

    # ---- the reference's queue, tagged ----------------------------------------------------------
    def refill(self, observation):
        """Ask the script for its next commands and tag them; False when it has nothing more."""
        s = self.script
        if self.stopped or s.stage == 'stop':
            return False
        before = s.stage
        s.plan(observation)
        items = list(s.queue)
        s.queue = []
        if not items:
            return False
        if s.stage == 'grasp' and before in ('start', 'approach'):
            tags = GRASP_TAGS
        elif s.stage == 'place' and before != 'place':
            tags = PLACE_TAGS
        elif s.stage in ('approach', 'carry'):
            tags = [('stance', None)]*len(items)
        else:
            raise RuntimeError(f'Unexpected reference stage {before} -> {s.stage} with {len(items)} items')
        if len(tags) != len(items):
            raise RuntimeError(f'The reference queue at {s.stage} has {len(items)} items, the ladder knows {len(tags)}')
        self.queue = [(kind, cond, item) for (kind, cond), item in zip(tags, items)]
        self.log('reference plan', stage=s.stage, items=[k for k, _, _ in self.queue])
        return True

    def reference_owns(self, kind):
        return kind in REFERENCE_KINDS[self.step]

    def held(self, observation):
        box = obj(observation, 'box')
        return all(hands(observation)) and box is not None and box['position'][2]-self.rest_z >= self.lifted_height_m

    def reached(self, cond, observation):
        if cond == 'closed':
            return all(hands(observation))
        if cond == 'opened':
            return not any(hands(observation))
        if cond == 'lifted':
            return self.held(observation)
        if cond == 'clear':
            _, _, _, gaps = self.script.box_gaps(observation)
            return not any(hands(observation)) and min(gaps.values()) >= self.script.loosen_clear_m
        return False     # None: the model's until the episode ends

    def measured_tuck(self, observation):
        """Step 1: the script's tuck (wrists toward the body, never nearer than 0.15 m in front of the pelvis) from the
        measured grip, with the script's held squeeze, instead of from its own lift waypoints (the model lifted)."""
        s = self.script
        yaw = np.radians(observation['robot']['heading_deg'])
        ahead = np.array([np.cos(yaw), np.sin(yaw), 0.])
        wrists = observation['robot']['wrists']
        middle = np.mean([wrists[k]['position'] for k in ('left', 'right')], axis=0)
        forward = float(np.dot(middle[:2]-np.asarray(observation['robot']['pelvis'][:2]), ahead[:2]))
        shift = float(np.clip(forward-.15, 0., s.tuck_m))
        command = s.held_move(observation, 0., 1.2)
        for k in ('left', 'right'):
            command['hands'][k]['position'] = (np.asarray(command['hands'][k]['position'])-ahead*shift).tolist()
        return command

    def log(self, event, **extra):
        row = {'event': event, **extra}
        self.events.append(row)
        if self.loop is not None:
            with (self.loop.run/'loop'/'ladder.jsonl').open('a') as f:
                f.write(json.dumps(row, default=str)+'\n')

    # ---- records --------------------------------------------------------------------------------
    def reference_record(self, raw, observation, item):
        record = {'source': 'reference', 'raw': raw, 'command': None, 'error': None, 'budget_exempt': True,
                  'ladder': {'step': self.step, 'source': 'reference', 'item': item}}
        try:
            record['command'] = validate(raw, self.ref.limits, observation['robot']['pelvis'])
        except CommandError as exc:
            record['error'] = str(exc)
        self.last_source = 'reference'
        return record

    def ask_model(self, observation, image, error):
        shown = {**observation, 'task': f"{observation.get('task', '')}\n{NOTES[self.step]}"}
        record = self.vlm.next(shown, image, error if self.last_source == 'model' else None)
        record['ladder'] = {'step': self.step, 'source': 'model',
                            'item': None if self.segment is None else self.segment['cond']}
        command = record.get('command')
        if command is not None and command['type'] in TAKEN[self.step]:
            record['not_executed'] = REASONS[self.step]
        self.last_source = 'model'
        return record

    # ---- one decision ---------------------------------------------------------------------------
    def next(self, observation, image=None, error=None):
        if self.step == 0:
            return self.vlm.next(observation, image, error)
        if self.step == 5:
            return self.ref.next(observation, image, error)
        if self.rest_z is None:
            self.rest_z = obj(observation, 'box')['position'][2]
        last = observation.get('last_command') or {}
        if (self.last_source == 'reference' and last.get('status') == 'planner_refused'
                and last.get('command', {}).get('type') == 'hand_pose'):
            # as the script does: a reach the planner cannot carry out stops the reference
            self.stopped, self.queue = True, []
            self.log('reference stopped: hand_pose refused by the planner', error=last.get('error'))
        if self.segment is not None and self.reached(self.segment['cond'], observation):
            self.log('model segment done', cond=self.segment['cond'], time=observation.get('time_s'))
            self.queue, self.segment = self.queue[self.segment['length']:], None
        while self.segment is None:
            if not self.queue and not self.refill(observation):
                self.segment = {'cond': None, 'length': 0}   # the reference has nothing more: the model's to the end
                self.log('reference finished')
                break
            kind, cond, item = self.queue[0]
            if self.reference_owns(kind):
                self.queue.pop(0)
                if cond == 'tuck' and self.step == 1:
                    item = self.measured_tuck
                raw = item(observation) if callable(item) else item
                if raw is None:
                    continue
                return self.reference_record(raw, observation, kind)
            length = next((i for i, (k, _, _) in enumerate(self.queue) if self.reference_owns(k)), len(self.queue))
            self.segment = {'cond': self.queue[length-1][1], 'length': length}
            self.log('model segment', cond=self.segment['cond'], items=[k for k, _, _ in self.queue[:length]],
                     time=observation.get('time_s'))
        return self.ask_model(observation, image, error)


def make_commander(spec, config, make, task):
    """Built by serve_oracle.py for a commander of kind 'ladder': ``step``, the VLM commander ``vlm`` and the scripted
    reference ``reference`` (both names in the configuration), ``thresholds`` (the judge's, for lifted_height_m)."""
    if task != 'pp_box':
        raise ValueError('The ladder is built for P&PBox only')
    step = int(spec['step'])
    commanders = config['commanders']
    vlm = make(commanders[spec['vlm']]) if step < 5 else None
    reference = make(commanders[spec['reference']])
    thresholds = json.loads((Path(spec['_dir'])/spec['thresholds']).read_text())
    lifted = thresholds['lifted_height_m']
    return LadderCommander(step, vlm, reference, lifted['value'] if isinstance(lifted, dict) else lifted)
