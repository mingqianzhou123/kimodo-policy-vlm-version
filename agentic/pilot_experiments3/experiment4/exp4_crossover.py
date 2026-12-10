"""Pilot batch 3, experiment 4: the two crossover cells on experiment 4's ladder (rules in experiment4/README.md).

The split is the moment the hands close. Pre-contact = the three approach hand_pose commands of the reference's grasp
queue (via, over, pre: the open hands brought beside the box). Post-contact = every hand motion from the close on:
close, squeeze, lift, and on the place side set-down, loosening and hands off. Stance, walking, turning, pelvis
height, torso lean, tuck, carrying, walking in and stepping back are the reference's in both cells, as at step 1.
Hand open / close timing and done stay the model's, as on every ladder step below 5.

cell P  pre-contact by the reference, post-contact by the model. Ladder step 1, except that the reference also gives
        the three approach commands. The model is asked once the open hands are beside the box, until the box is held
        (both hands closed, lifted_height_m above rest: step 1's condition, unchanged); the rest is step 1's (the
        measured tuck, carrying, insert and walk in by the reference; set-down, loosening, open and hands off by the
        model until both hands are open and clear; the step back by the reference).
cell Q  pre-contact by the model, post-contact by the reference. Ladder step 2, except that the approach is the
        model's: after the reference's walk to the grasp stance the model is asked, hand_pose allowed, until it sends a
        hand command that closes a hand. That command is not executed (it counts toward the model's budgets); at that
        moment the reference plans its grasp again from the observation, with its own script and the box where it is
        now, and runs it from the close on: both hands close, squeeze, lift, tuck, step back, carrying. Nothing of the
        model's hand pose is taken over: the targets come from the box's pose and the stance. The place is step 2's
        (set-down and loosening by the reference, open by the model, hands off and the step back by the reference).
        From the trigger on, hand_pose is not executed (as at step 2). A model that never closes a hand keeps the
        approach until its budgets run out or it says done.

What the reference sends is budget_exempt, as on the ladder. The model's task line gets one paragraph, step 1's note
with only the sentences about what is done for it changed (``NOTES``). Records carry ``ladder`` with ``step`` 'P' or
'Q' and ``cell``; loop/ladder.jsonl has the reference's queues (kinds 'approach' and 'grip' added) and a 'hand-over'
event with the moment the model got (P) or gave up (Q) the hands.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PILOTS2 = HERE.parents[1]/'pilot_experiments2'
for _p in (PILOTS2/'experiment3', PILOTS2/'experiment4'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from exp4_ladder import GRASP_TAGS, PLACE_TAGS, STANCE, LadderCommander, obj  # noqa: E402

CELLS = ('P', 'Q', 'Q2')
BASE_STEP = {'P': 1, 'Q': 2, 'Q2': 2}          # the ladder step each cell is built on
APPROACH = 3                          # via, over, pre: the first three items of the reference's grasp queue
P_GRASP = [('approach', None)]*APPROACH+GRASP_TAGS[APPROACH:]
Q_APPROACH = [('approach', None), ('approach', None), ('approach', 'close_sent')]
#            close (both hands)  squeeze           lift              tuck               back
Q_GRIP = [('grip', None), ('hands', None), ('hands', None), ('stance', None), ('stance', None)]
REFERENCE_KINDS = {'P': ('stance', 'approach'), 'Q': ('stance', 'hands', 'grip'),
                   'Q2': ('stance', 'hands', 'grip', 'regrasp', 'reset')}
# Q2 (added after Q's two development episodes, README "附加格 Q2"): at the model's first close (not executed) the
# reference does its whole grasp again from the start, for the box where it is now: the walk to its grasp stance (no
# walk when already within its tolerance), its approach (via, over, pre; kind 'regrasp'), close, squeeze, lift, tuck;
# then as step 2. Nothing of the model's hand pose is kept.
# Q2 second version (总控, after Q2's development episode 90000 of the first version, f1a3fb4, where the planner refused
# every walk because it could not hold the arm pose the model had left): before that, one reference hand_pose puts both
# wrists back where they were, relative to the pelvis and heading, at the episode's first observation (position, palm,
# fingers). Refused: the reference stops (the ladder's rule), no retry, no other pose.
RESET_S = 1.5                  # duration of that hand_pose

NOTES = {
    'P': ('In this run part of the work is done for you. Walking, turning, pelvis height and torso lean are not yours, '
          'and neither is the reach to the box: the robot is first walked to a stance in front of the box from which it '
          'can grasp it, and its open hands are put beside the box; when the box has been lifted off the table with both '
          'hands closed, the robot carries it to the shelf and holds it inside, over the target board; when both hands '
          'are open and clear of the box, the robot steps back. walk, turn, pelvis_height and torso_pitch commands are '
          'not executed. You give the hand_pose and hand commands, and done.'),
    'Q': ('In this run part of the work is done for you. Walking, turning, pelvis height and torso lean are not yours: '
          'the robot is first walked to a stance in front of the box from which it can grasp it; when you send a hand '
          'command that closes a hand, the robot closes both hands itself, grips and lifts the box, carries it to the '
          'shelf and sets it down on the target board; when both hands are open, it moves them off the box and steps '
          'back. walk, turn, pelvis_height and torso_pitch commands are not executed, and from your first closing hand '
          'command on neither are hand_pose commands. You give the hand_pose and hand commands, and done.'),
}
NOTES['Q2'] = NOTES['Q']      # the re-walk is the system's own motion; the model is told what it is told in Q
REASONS = {
    'stance': 'walking, turning, pelvis height and torso lean are done by the system in this run; you give hand_pose, '
              'hand and done',
    'close': 'in this run closing the hands is done by the system: it closes both hands, grips and lifts the box now',
    'after': 'all body and arm motion is done by the system in this run once the hands have been closed; you give hand '
             '(open or close) and done',
}


def closes(command):
    return command is not None and command['type'] == 'hand' and 'close' in (command.get('left'), command.get('right'))


def wrists(observation):
    return {k: observation['robot']['wrists'][k]['position'] for k in ('left', 'right')}


class CrossoverCommander(LadderCommander):
    def __init__(self, cell, vlm, reference, lifted_height_m):
        if cell not in CELLS:
            raise ValueError(cell)
        super().__init__(BASE_STEP[cell], vlm, reference, lifted_height_m)
        self.cell = cell
        self.close_sent = False        # Q: the model has sent its first closing hand command
        self.handover = None           # the moment the hands changed owner (README: readouts at the hand-over)
        self.rewalk = None             # Q2: None before the close; then the number of walk / turn commands of the re-walk
        self.start_arms = None         # Q2: both wrists at the first observation, in the body frame (pelvis, heading)
        self.reset_sent = None         # Q2: the world-frame targets of the reset hand_pose while its outcome is pending

    # ---- the reference's queue, tagged ----------------------------------------------------------
    def refill(self, observation):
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
            if len(items) != len(GRASP_TAGS):
                raise RuntimeError(f'The reference grasp queue has {len(items)} items, the ladder knows {len(GRASP_TAGS)}')
            stage = s.stage
            if self.cell == 'P':
                tags = P_GRASP
            elif self.rewalk is not None:      # Q2 after its re-walk: the whole grasp for the box where it is now
                tags, stage = [('regrasp', None)]*APPROACH+Q_GRIP, 'grasp_after_rewalk'
                moved = np.subtract(observation['robot']['pelvis'][:2], self.rewalk_from)
                self.log('re-walk done', walks=self.rewalk, pelvis_moved_m=float(np.linalg.norm(moved)),
                         time=observation.get('time_s'))
            else:       # Q, Q2: only the approach is queued; the rest is planned again at the model's close
                tags, items = Q_APPROACH, items[:APPROACH]
        elif s.stage == 'place' and before != 'place':
            tags, stage = PLACE_TAGS, s.stage
        elif s.stage in ('approach', 'carry'):
            tags, stage = [('stance', None)]*len(items), s.stage
            if self.rewalk is not None and s.stage == 'approach':
                self.rewalk += len(items)
                stage = 'rewalk'
        else:
            raise RuntimeError(f'Unexpected reference stage {before} -> {s.stage} with {len(items)} items')
        if len(tags) != len(items):
            raise RuntimeError(f'The reference queue at {s.stage} has {len(items)} items, the cell knows {len(tags)}')
        self.queue = [(kind, cond, item) for (kind, cond), item in zip(tags, items)]
        self.log('reference plan', stage=stage, items=[k for k, _, _ in self.queue])
        return True

    def regrip(self, observation):
        """Q: the reference's grasp planned again for this observation (its own plan_box, with the walk to the stance
        taken as done), from the close on."""
        s = self.script
        s.stage, s.tries, s.queue = 'approach', 10**6, []
        s.plan(observation)
        items = list(s.queue)
        s.queue = []
        if s.stage != 'grasp' or len(items) != len(GRASP_TAGS):
            raise RuntimeError(f'The reference grasp re-plan gave {len(items)} items at stage {s.stage}')
        self.queue = [(kind, cond, item) for (kind, cond), item in zip(Q_GRIP, items[APPROACH:])]
        self.log('reference plan', stage='grasp_after_close', items=[k for k, _, _ in self.queue],
                 time=observation.get('time_s'))

    def restance(self, observation):
        """Q2: the reference's walk to its grasp stance again, for the box where it is now (its plan_box from the
        approach stage, tries reset); the grasp follows when it has nothing more to walk (refill)."""
        s = self.script
        s.stage, s.tries, s.queue = 'approach', 0, []
        self.rewalk, self.rewalk_from = 0, list(observation['robot']['pelvis'][:2])
        self.log('re-walk', time=observation.get('time_s'))

    def body_frame(self, observation):
        r = observation['robot']
        yaw = np.radians(r['heading_deg'])
        rz = np.array([[np.cos(yaw), -np.sin(yaw), 0.], [np.sin(yaw), np.cos(yaw), 0.], [0., 0., 1.]])
        return np.asarray(r['pelvis'], float), rz

    def remember_start_arms(self, observation):
        pelvis, rz = self.body_frame(observation)
        wrists = observation['robot']['wrists']
        self.start_arms = {s: {'position': rz.T@(np.asarray(wrists[s]['position'], float)-pelvis),
                               'palm': rz.T@np.asarray(wrists[s]['palm'], float),
                               'fingers': rz.T@np.asarray(wrists[s]['fingers'], float)} for s in ('left', 'right')}

    def reset_arms(self, observation):
        """Q2 (second version): both wrists back to their start-of-episode pose relative to the body, now."""
        pelvis, rz = self.body_frame(observation)
        hands = {s: {'position': (pelvis+rz@a['position']).tolist(), 'palm': (rz@a['palm']).tolist(),
                     'fingers': (rz@a['fingers']).tolist()} for s, a in self.start_arms.items()}
        self.reset_sent = {s: h['position'] for s, h in hands.items()}
        return {'type': 'hand_pose', 'hands': hands, 'duration_s': RESET_S}

    def reset_outcome(self, observation, last):
        refused = last.get('status') == 'planner_refused'
        wrists = observation['robot']['wrists']
        off = {s: float(np.linalg.norm(np.subtract(wrists[s]['position'], self.reset_sent[s]))) for s in ('left', 'right')}
        self.log('reset refused' if refused else 'reset done', status=last.get('status'), error=last.get('error'),
                 wrist_off_m=off, time=observation.get('time_s'))
        self.reset_sent = None

    def reference_owns(self, kind):
        return kind in REFERENCE_KINDS[self.cell]

    def reached(self, cond, observation):
        if cond == 'close_sent':
            return self.close_sent
        return super().reached(cond, observation)

    def mark_handover(self, observation, what):
        box = obj(observation, 'box')
        self.handover = {'what': what, 'time': observation.get('time_s'), 'wrists': wrists(observation),
                         'hands': observation['robot']['hands'], 'box': box['position'] if box else None}
        self.log('hand-over', **self.handover)

    # ---- records --------------------------------------------------------------------------------
    def reference_record(self, raw, observation, item):
        record = super().reference_record(raw, observation, item)
        record['ladder'] = {**record['ladder'], 'step': self.cell, 'cell': self.cell}
        return record

    def ask_model(self, observation, image, error):
        if self.cell == 'P' and self.handover is None and self.segment is not None and self.segment['cond'] == 'lifted':
            self.mark_handover(observation, 'model gets the hands (reference approach done)')
        shown = {**observation, 'task': f"{observation.get('task', '')}\n{NOTES[self.cell]}"}
        record = self.vlm.next(shown, image, error if self.last_source == 'model' else None)
        record['ladder'] = {'step': self.cell, 'cell': self.cell, 'source': 'model',
                            'item': None if self.segment is None else self.segment['cond']}
        command = record.get('command')
        if command is not None:
            if command['type'] in STANCE:
                record['not_executed'] = REASONS['stance']
            elif self.cell in ('Q', 'Q2') and not self.close_sent and closes(command):
                record['not_executed'] = REASONS['close']
                self.close_sent = True
                self.mark_handover(observation, 'model closes: reference grips from here')
            elif self.cell in ('Q', 'Q2') and self.close_sent and command['type'] == 'hand_pose':
                record['not_executed'] = REASONS['after']
        self.last_source = 'model'
        return record

    # ---- one decision (LadderCommander.next with the Q trigger) ----------------------------------
    def next(self, observation, image=None, error=None):
        if self.rest_z is None:
            self.rest_z = obj(observation, 'box')['position'][2]
        if self.start_arms is None:
            self.remember_start_arms(observation)
        last = observation.get('last_command') or {}
        if self.reset_sent is not None and self.last_source == 'reference':
            self.reset_outcome(observation, last)
        if (self.last_source == 'reference' and last.get('status') == 'planner_refused'
                and last.get('command', {}).get('type') == 'hand_pose'):
            self.stopped, self.queue = True, []
            self.log('reference stopped: hand_pose refused by the planner', error=last.get('error'))
        if self.segment is not None and self.reached(self.segment['cond'], observation):
            cond = self.segment['cond']
            self.log('model segment done', cond=cond, time=observation.get('time_s'))
            self.queue, self.segment = self.queue[self.segment['length']:], None
            if cond == 'close_sent' and not self.stopped:
                if self.cell == 'Q2':
                    self.restance(observation)
                    self.queue = [('reset', None, self.reset_arms)]
                    self.log('reference plan', stage='reset', items=['reset'], time=observation.get('time_s'))
                else:
                    self.regrip(observation)
        while self.segment is None:
            if not self.queue and not self.refill(observation):
                self.segment = {'cond': None, 'length': 0}
                self.log('reference finished')
                break
            kind, cond, item = self.queue[0]
            if self.reference_owns(kind):
                self.queue.pop(0)
                if cond == 'tuck' and self.cell == 'P':      # P lifts like step 1: the tuck from the measured grip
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
    """Built by serve_oracle.py for a commander of kind 'ladder' whose file is this one: ``cell`` ('P' or 'Q'), the
    model ``vlm`` and the reference ``reference`` (names in the configuration), ``thresholds`` (for lifted_height_m)."""
    import json
    if task != 'pp_box':
        raise ValueError('The crossover is built for P&PBox only')
    commanders = config['commanders']
    vlm, reference = make(commanders[spec['vlm']]), make(commanders[spec['reference']])
    thresholds = json.loads((Path(spec['_dir'])/spec['thresholds']).read_text())
    lifted = thresholds['lifted_height_m']
    return CrossoverCommander(spec['cell'], vlm, reference, lifted['value'] if isinstance(lifted, dict) else lifted)

