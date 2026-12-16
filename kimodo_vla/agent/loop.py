"""The step loop: observation -> commander -> one command -> planner -> 40-d reference -> tracker.

``CommandLoopPolicy`` is served to the simulator like every other policy here
(``agentic/scripts/serve_oracle.py --command-loop``): each request carries the measured samples
since the last one, the ground-truth objects (``scene_truth``, world frame) and, when the loop
asked for one, a camera capture (``vision``). While a command runs, the loop only forwards the
planner's chunks. When it is complete the loop logs the end state; if the commander needs an
image, it first holds the body for a few steps and asks the simulator for a capture, so the image,
the proprioception and the objects the commander sees are of one instant. The simulator is paused
while the commander thinks (it waits for the reply).

The episode ends when the commander says ``done``, when a budget runs out (commands, commander
calls, refused replies in a row, simulated time), or when Arena ends it (its own success check,
a fall, or the step limit). The response's ``command_loop.end`` asks the simulator to stop.

Two hooks for a commander that mixes sources (experiment 4's replacement ladder), both inert for the plain
commanders: a record with ``budget_exempt`` (a command the reference policy issued, not the model) counts toward
no command or call budget, and a record with ``not_executed`` (a valid command whose kind the ladder has taken
away from the model) is logged and fed back like a planner refusal, without running. A commander with ``bind``
is given the loop once.

Experiment 3-11's switches (``config['switches']``, off by default: ``contact_guard_n``, ``grip_hold``; see
``contact_guard.py``): with any of them on, every reply's ``command_loop.active`` names the running command (index,
type, wrist targets) for the simulator's stop-on-contact, ``/reset`` answers with the switches (the simulator checks
them against its own), and the simulator's ``hand_contact`` (each hand's contact force and the objects it touches) is
passed to the planner (the context's ``hand_contact``; the planner's grip hold reads it). Nothing of it goes into the
commander's observation. With both off nothing differs from before.

Streaming (``config['stream']``, absent by default; experiment 3-15): while a command runs, every ``period_s`` of
simulated time the reply asks the simulator for a capture and, at the next request, the commander's
``watch(observation, image, running)`` looks at it and answers ``{'stop': bool, ...}`` (logged in ``watch.jsonl``, with
its own budget ``max_checks``). On a stop the planner's ``halt`` ends the command where the body can stop (a walk at
its next row with both feet down), the command is logged as ``interrupted`` (so is ``last_command``), and the next
decision follows as after any command (with ``tell_reason`` its ``last_command`` also carries the reason the commander
gave for the stop). ``self.frames`` keeps the last captures (path, time) for a commander that
shows the model more than the newest one. The simulator waits during a look as it does during a decision. Without
``stream`` nothing differs from before.

``done_tail_s`` (a budget, off by default; experiment 5's runner option ``--done-tail-s``): after the commander says
``done`` the episode goes on this many simulated seconds with the body held and nobody asked, then ends, so that the
state some seconds after a last release is in the log. The time of ``done`` is in ``loop/done.json`` and the summary.
"""
import time
from pathlib import Path

import numpy as np

from kimodo_vla.core.types import yaw_matrix, yaw_of
from kimodo_vla.oracle.geometry import SIDES, angle_deg, rotation_wxyz
from .episode_log import EpisodeLog
from .planner import end_states, hold_rows
from .state import body_state, hands_closed

STREAM = {'period_s': 1., 'max_checks': 60, 'frames': 3, 'tell_reason': False}
BUDGETS = {'max_commands': 40, 'max_commander_calls': 60, 'max_refused_in_row': 3, 'max_episode_s': None,
           'start_hold_s': .6, 'capture_hold_steps': 5}
# not in BUDGETS on purpose: with the tail off, the logged budgets stay exactly as before (experiment 4's runs)


def errors(command, target, state):
    """How far one end state (measured or reference) is from the commanded target."""
    out = {}
    if 'root_xy' in target:
        out['root_xy_m'] = float(np.linalg.norm(np.subtract(state['root'][:2], target['root_xy'])))
    if 'yaw_deg' in target:
        out['yaw_deg'] = float(abs((state['yaw_deg']-target['yaw_deg']+180.) % 360.-180.))
    if 'pelvis_height_m' in target:
        out['pelvis_height_m'] = float(abs(state['pelvis_height_m']-target['pelvis_height_m']))
    if 'torso_pitch_deg' in target:
        out['torso_pitch_deg'] = float(abs(state['torso_pitch_deg']-target['torso_pitch_deg']))
    for side, t in target.get('wrists', {}).items():
        w = state['wrists'][side]
        out[f'{side}_wrist_m'] = float(np.linalg.norm(np.subtract(w['position'], t['position'])))
        out[f'{side}_wrist_deg'] = angle_deg(np.asarray(w['rotation']), np.asarray(t['rotation']))
    return out


class CommandLoopPolicy:
    def __init__(self, checkpoint, text_cache, run, *, config, task_text, seed=None, planner=None, commander=None,
                 meta=None, fk=None):
        self.config = config
        self.run = Path(run)
        self.log = EpisodeLog(self.run/'loop')
        self.budgets = {**BUDGETS, **config.get('budgets', {})}
        self.switches = {k: v for k, v in (config.get('switches') or {}).items() if v}
        self.stream = {**STREAM, **config['stream']} if config.get('stream') else None
        self.task_text = task_text
        if planner is None:
            # The planner is a named choice (planner.name): 'kimodo' (default) or 'hitch' (kinematic.py).
            from .kinematic import make_planner
            settings = config.get('planner') or {}
            planner = make_planner(settings.get('name'), checkpoint=checkpoint, text_cache=text_cache,
                                   run=self.run/'loop', settings=settings)
        self.planner, self.commander = planner, commander
        self.fk = fk if fk is not None else planner.fk
        if self.stream and not (hasattr(planner, 'halt') and hasattr(commander, 'watch')):
            raise ValueError('stream needs a planner with halt() and a commander with watch()')
        self.meta = meta or {}
        self.reset(seed)
        if hasattr(commander, 'bind'):
            commander.bind(self)

    def reset(self, seed=None):
        self.seed = 1000 if seed is None else int(seed)
        self.history, self.heading, self.start_time = [], None, None
        self.hands = np.zeros(2)
        self.active = self.ended = None
        self.index = self.calls = self.refused = 0
        # what the budgets count: every command and call, except those a record marks budget_exempt
        self.counted_commands = self.counted_calls = 0
        self.exempt, self.not_executed = False, None
        self.last = self.last_error = None
        self.recent = []
        self.capture_asked = False
        self.done_at = self.tail_until = None
        self.hand_contact = None
        self.frames, self.checks = [], 0
        return {'status': 'ok', 'switches': self.switches} if self.switches else {'status': 'ok'}

    # ---- helpers ------------------------------------------------------------------------
    def begin(self, first, truth):
        rotation = rotation_wxyz(first['root_quat'])
        self.heading = yaw_matrix(float(yaw_of(rotation)))
        self.start_time = first['time']
        self.hold_until = first['time']+self.budgets['start_hold_s']
        self.log.meta({**self.meta, 'seed': self.seed, 'task_text': self.task_text, 'budgets': self.budgets,
                       'planner': getattr(self.planner, 'name', type(self.planner).__name__),
                       'planner_settings': getattr(self.planner, 'settings', None),
                       'commander': type(self.commander).__name__, 'episode_heading': self.heading,
                       **({'stream': self.stream} if self.stream else {}),
                       'start_time': first['time'], 'scene_truth_at_start': truth})

    def target_info(self, obs):
        info = getattr(getattr(self.planner, 'reacher', None), 'target_info', None)
        if self.active is not None and self.active['command']['type'] == 'hand_pose' and info is not None:
            return info    # the reach being executed (or, while the body settles, the previous one)
        wrists = np.asarray(obs['wrist_pos'])
        return {'mode': 'command-loop', 'targets_world': np.repeat(wrists[:, None], 2, 1).tolist(),
                'wrist_rotation_world': obs['wrist_rot'], 'arrival_time': obs['time']}

    def respond(self, obs, rows, capture=False):
        rows = np.asarray(rows, dtype=float)
        self.log.sent(obs['time'], self.active['index'] if self.active else None, rows)
        loop = {'capture': bool(capture), 'end': bool(self.ended), 'command': self.active['index'] if self.active else None}
        if self.switches:
            a = self.active
            loop['active'] = None if a is None else {
                'index': a['index'], 'type': a['command']['type'],
                'wrist_targets': {s: t['position'] for s, t in (a['target'].get('wrists') or {}).items()}}
        return {'action_chunk': rows.tolist(), 'oracle_target': self.target_info(obs), 'command_loop': loop}

    def observation(self, obs, truth):
        state = body_state(obs, self.fk)
        closed = hands_closed(obs)
        used = obs['time']-self.start_time
        left = None if self.budgets['max_episode_s'] is None else self.budgets['max_episode_s']-used
        return {'task': self.task_text, 'time_s': used,
                'budget': {'commands_left': self.budgets['max_commands']-self.counted_commands, 'time_left_s': left},
                'robot': {'pelvis': state['root'], 'heading_deg': state['yaw_deg'], 'torso_pitch_deg': state['torso_pitch_deg'],
                          'wrists': {s: {k: state['wrists'][s][k] for k in ('position', 'palm', 'fingers')} for s in SIDES},
                          'hands': {s: 'closed' if c else 'open' for s, c in zip(SIDES, closed)}},
                'objects': (truth or {}).get('objects', []),
                'last_command': self.last, 'recent_commands': self.recent[-6:]}

    def image(self, vision):
        if not vision:
            return None
        from PIL import Image
        data = np.load(vision['capture_path'])
        return Image.fromarray(np.asarray(data['rgb'], dtype=np.uint8))

    def end(self, reason, obs):
        self.ended = reason
        tail = {} if self.done_at is None else {'done_time': self.done_at, 'done_tail_s': self.budgets.get('done_tail_s')}
        self.log.summary({'end_reason': reason, 'time': obs['time'], 'commands': self.index, 'commander_calls': self.calls,
                          'budgets': self.budgets, 'hands_closed': hands_closed(obs), **tail,
                          **({'checks': self.checks} if self.stream else {})})

    # ---- one command --------------------------------------------------------------------
    def finish(self, obs):
        a = self.active
        states = end_states(obs, self.fk)
        row = {'kind': 'end', 'index': a['index'], 'type': a['command']['type'], 'time': obs['time'],
               'duration_s': obs['time']-a['time'], 'status': 'interrupted' if a.get('stopped') else 'completed',
               **({'stopped': a['stopped']} if a.get('stopped') else {}), 'hands_closed': hands_closed(obs),
               'measured': states['measured'], 'reference': states['reference'],
               'measured_error': errors(a['command'], a['target'], states['measured']),
               'reference_error': errors(a['command'], a['target'], states['reference'])}
        self.log.command(row)
        self.last = {'command': a['command'], 'status': row['status'], 'duration_s': row['duration_s'],
                     'target': {k: v for k, v in a['target'].items() if k != 'wrists'},
                     'measured_error': row['measured_error']}
        if a.get('stopped'):
            self.last['stopped_after_s'] = a['stopped']['time']-a['time']
            if self.stream['tell_reason']:      # the commander's own reason for the stop, shown at its next decision
                self.last['stopped_because'] = a['stopped']['reason']
        self.active = None

    # ---- streaming ----------------------------------------------------------------------
    def check_next(self, obs, rows):
        """Whether the reply carrying ``rows`` asks for a capture to look at: a look is due when these rows end, the
        command has more to play after them and was not stopped, and looks are left."""
        a = self.active
        if not self.stream or a is None or a.get('stopped') or self.checks >= self.stream['max_checks']:
            return False
        end = obs['time']+len(rows)/50
        if not self.planner.pending() or end < a['next_check']-1e-6:
            return False
        a['next_check'], a['check_due'] = end+self.stream['period_s'], True
        return True

    def check(self, obs, truth, vision):
        """The commander looks at the capture of this instant; on a stop the planner ends the command early."""
        a = self.active
        a['check_due'] = False
        observation = self.observation(obs, truth)
        running = {'index': a['index'], 'command': a['command'], 'running_s': obs['time']-a['time'],
                   'planned_left_s': self.planner.pending()/50}
        begin = time.perf_counter()
        record = self.commander.watch(observation, self.image(vision), running)
        number = self.checks
        self.checks += 1
        halted = None
        if record.get('stop'):
            halted = self.planner.halt(obs)
            a['stopped'] = {'time': obs['time'], 'check': number, 'reason': record.get('reason'), **halted}
        self.log.append('watch.jsonl', {'check': number, 'time': obs['time'], 'wall_s': time.perf_counter()-begin,
                                        'image': vision['capture_path'], 'running': running, 'halt': halted, **record})

    def launch(self, command, source, samples, obs, not_executed=None):
        index = self.index
        self.index += 1
        if not self.exempt:
            self.counted_commands += 1
        context = {'history': self.history, 'hands': self.hands, 'heading': self.heading,
                   'folder': self.run/'loop'/f'cmd-{index:03d}', 'seed': self.seed*1000+index, 'new_samples': len(samples),
                   'index': index}
        if self.hand_contact is not None:
            context['hand_contact'] = self.hand_contact
        states = end_states(obs, self.fk)
        try:
            if not_executed:
                raise ValueError(f'not executed: {not_executed}')
            info = self.planner.start(command, context)
        except ValueError as exc:
            # A valid command the planner cannot carry out (e.g. a posture outside the joint limits from where the
            # robot stands): logged as refused by the planner, the body holds, and the commander is asked again.
            row = {'index': index, 'type': command['type'], 'time': obs['time'], 'command': command, 'source_call': source,
                   'target': {}, 'measured': states['measured'], 'reference': states['reference'],
                   **({'budget_exempt': True} if self.exempt else {})}
            self.log.command({'kind': 'start', **row})
            self.log.command({'kind': 'end', **row, 'duration_s': 0., 'status': 'planner_refused', 'error': str(exc)[:500],
                              'hands_closed': hands_closed(obs), 'measured_error': {}, 'reference_error': {}})
            self.last = {'command': command, 'status': 'planner_refused', 'error': str(exc)[:500]}
            # The planner's reason goes back to the commander as it is, like a refused reply (the prompt's
            # {error}); it does not count toward max_refused_in_row (the reply itself was valid).
            # A command the ladder did not execute is reported as such (not_executed), not as the planner's refusal.
            self.last_error = str(exc)[:500] if not_executed else f'planner_refused: {str(exc)[:500]}'
            self.recent.append(command['type'])
            return False
        self.hands = np.asarray([float(h) for h in info['hands_closed']])
        self.active = {'index': index, 'command': command, 'time': obs['time'], 'target': info['target']}
        if self.stream:
            self.active['next_check'] = obs['time']+self.stream['period_s']
        self.log.command({'kind': 'start', 'index': index, 'type': command['type'], 'time': obs['time'], 'command': command,
                          'source_call': source, 'target': info['target'], 'plan': info.get('plan'),
                          **({'budget_exempt': True} if self.exempt else {}),
                          'hands_closed_before': hands_closed(obs), 'measured': states['measured'],
                          'reference': states['reference']})
        self.recent.append(command['type'])
        return True

    def decide(self, obs, truth, vision):
        """Ask the commander until it gives a valid command or a budget runs out; returns the command or None."""
        observation = self.observation(obs, truth)
        image = self.image(vision) if self.commander.needs_image else None
        while True:
            if self.counted_calls >= self.budgets['max_commander_calls']:
                self.end('commander_call_budget', obs)
                return None, None
            begin = time.perf_counter()
            record = self.commander.next(observation, image, self.last_error)
            call = self.calls
            self.calls += 1
            self.exempt = bool(record.get('budget_exempt'))
            if not self.exempt:
                self.counted_calls += 1
            self.not_executed = record.get('not_executed')
            self.log.vlm({'call': call, 'time': obs['time'], 'wall_s': time.perf_counter()-begin,
                          'image': vision['capture_path'] if vision else None, 'observation': observation,
                          'refusal_note': self.last_error, **record})
            if record.get('infra_failure'):
                # The hosted model could not be reached after its retries (connection, proxy, server): not the
                # model's reply. The episode ends as an infrastructure failure, to be rerun as it was.
                self.end('vlm_unreachable', obs)
                return None, None
            if record['error'] is None:
                self.refused, self.last_error = 0, None
                return record['command'], call
            self.refused += 1
            self.last_error = record['error']
            if self.refused >= self.budgets['max_refused_in_row']:
                self.end('refused_replies', obs)
                return None, None

    # ---- the request --------------------------------------------------------------------
    def __call__(self, request):
        samples = request['observation']['oracle_history']
        if not samples:
            raise ValueError('Measured history is required')
        truth = request['observation'].get('scene_truth')
        vision = request['observation'].get('vision')
        self.hand_contact = request['observation'].get('hand_contact')
        if self.heading is None:
            self.begin(samples[0], truth)
        if self.history and samples[0]['time'] <= self.history[-1]['time']:
            raise ValueError('Non-monotonic history')
        self.history.extend(samples)
        self.history = self.history[-400:]
        obs = samples[-1]
        fresh = vision is not None and abs(vision['time']-obs['time']) < 1e-6
        if self.stream and fresh:
            self.frames = (self.frames+[{'path': vision['capture_path'], 'time': vision['time']}])[-int(self.stream['frames']):]
        if self.active is not None:
            if self.stream and fresh and self.active.get('check_due'):
                self.check(obs, truth, vision)
            rows = self.planner.chunk(request)
            if rows is not None:
                return self.respond(obs, rows, capture=self.check_next(obs, rows))
            self.finish(obs)
        if self.ended:
            return self.respond(obs, hold_rows(obs, self.heading, 25, self.hands))
        if self.tail_until is not None:
            # after done, with done_tail_s: hold the body, ask nobody, end when the tail is over
            if obs['time'] >= self.tail_until-1e-6:
                self.end('commander_done', obs)
                return self.respond(obs, hold_rows(obs, self.heading, 25, self.hands))
            count = int(np.clip(round((self.tail_until-obs['time'])*50), 1, 25))
            return self.respond(obs, hold_rows(obs, self.heading, count, self.hands))
        if obs['time'] < self.hold_until-1e-6:
            count = int(np.clip(round((self.hold_until-obs['time'])*50), 1, 25))
            return self.respond(obs, hold_rows(obs, self.heading, count, self.hands))
        used = obs['time']-self.start_time
        if self.counted_commands >= self.budgets['max_commands']:
            self.end('command_budget', obs)
        elif self.budgets['max_episode_s'] is not None and used >= self.budgets['max_episode_s']:
            self.end('time_budget', obs)
        if self.ended:
            return self.respond(obs, hold_rows(obs, self.heading, 25, self.hands))
        if self.commander.needs_image and not fresh:
            return self.respond(obs, hold_rows(obs, self.heading, self.budgets['capture_hold_steps'], self.hands), capture=True)
        command, call = self.decide(obs, truth, vision if fresh else None)
        if command is None:
            return self.respond(obs, hold_rows(obs, self.heading, 25, self.hands))
        if command['type'] == 'done':
            if self.budgets.get('done_tail_s'):
                self.done_at, self.tail_until = obs['time'], obs['time']+float(self.budgets['done_tail_s'])
                self.log.write('done.json', {'done_time': self.done_at, 'done_tail_s': self.budgets.get('done_tail_s'),
                                             'call': call})
                count = int(np.clip(round(float(self.budgets['done_tail_s'])*50), 1, 25))
                return self.respond(obs, hold_rows(obs, self.heading, count, self.hands))
            self.end('commander_done', obs)
            return self.respond(obs, hold_rows(obs, self.heading, 25, self.hands))
        if not self.launch(command, call, samples, obs, self.not_executed):
            return self.respond(obs, hold_rows(obs, self.heading, 5, self.hands))
        rows = self.planner.chunk(request)
        if rows is None:      # nothing to do (a toggle that is already over): hold a moment, decide again
            return self.respond(obs, hold_rows(obs, self.heading, 5, self.hands))
        return self.respond(obs, rows, capture=self.check_next(obs, rows))
