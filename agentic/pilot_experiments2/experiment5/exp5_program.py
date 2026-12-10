"""Experiment 5's added control, "write a program" (README section "加一组：写程序的对照"): a Python program written by
Codex gives every command, with full control as at ladder step 0; no model is called while it runs.

The program is one file with ``act(observation, error)``. It is called once each time a command is due, with the same
observation step 0's model gets (a copy; in the tool cells with the geometry tool's block added under
``geometry_tool``, exactly as in the tool arm) and the refusal of its previous return (the same text step 0's model is
told, None when there is none). It returns one command (a dict or a JSON string, checked with the same limits as the
model's ``gpt`` entry) or None for done. A syntax error, an exception, a call longer than ``timeout_s`` or an invalid
return is the program's own failure, recorded like an invalid model reply (the loop's budgets apply unchanged). The
camera image is captured as at step 0 (same loop timing, kept for the replays) and not given to the program.

The program's folder comes from the environment variable KVLA_EXP5_PROGRAMS (outside the repository; it holds one
folder per cell, ``<cell>/program.py``), so the configuration carries no machine path.
"""
import copy
import importlib.util
import json
import os
import signal
import threading
import time
import traceback
from pathlib import Path

from exp4_ladder import hands, obj
from exp5_arms import Carrying
from exp5_tool import tool_block

from kimodo_vla.agent.commands import CommandError, parse, validate

TIMEOUT_S = 10.


class ProgramTimeout(Exception):
    pass


def program_path(cell, program_file=None):
    """``program_file`` (added for batch 3's experiment 1, off by default): another file in the cell's folder, e.g.
    ``versions/v0.py`` (the draft before practice); None keeps ``program.py``."""
    root = os.environ.get('KVLA_EXP5_PROGRAMS')
    if not root:
        raise RuntimeError('KVLA_EXP5_PROGRAMS is not set (the folder with one <cell>/program.py per cell)')
    if program_file is None:
        return Path(root)/cell/'program.py'
    relative = Path(program_file)
    if relative.is_absolute() or '..' in relative.parts or relative.suffix != '.py':
        raise ValueError(f'program_file must be a .py file inside the cell folder, not {program_file!r}')
    return Path(root)/cell/relative


def short(exc):
    return f'{type(exc).__name__}: {exc}'[:300]


class ProgramCommander(Carrying):
    needs_image = True      # captured as at step 0 (same timing, replays); never passed to the program

    def __init__(self, path, limits, lifted_height_m, tool=False, timeout_s=TIMEOUT_S):
        self.path, self.limits, self.lifted_height_m = Path(path), limits, float(lifted_height_m)
        self.tool, self.timeout_s = bool(tool), float(timeout_s)
        self.loop, self.rest_z, self.act, self.module, self.load_error = None, None, None, None, None
        self.source = self.path.read_text() if self.path.exists() else None
        try:
            spec = importlib.util.spec_from_file_location('exp5_written_program', self.path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            self.module, self.act = module, module.act
        except Exception as exc:        # the program's own failure: every call is then refused with this reason
            self.load_error = f'program_error: loading failed ({short(exc)})'

    def bind(self, loop):
        self.loop = loop
        with (loop.run/'loop'/'program.py').open('w') as f:   # the exact program this episode ran
            f.write(self.source or '')

    def held(self, observation):
        box = obj(observation, 'box')
        return all(hands(observation)) and box is not None and box['position'][2]-self.rest_z >= self.lifted_height_m

    def call(self, shown, error):
        """``act`` with a time limit: SIGALRM on the main thread; elsewhere the call is timed and a late return is
        refused (it cannot be interrupted there)."""
        if threading.current_thread() is threading.main_thread():
            def alarm(signum, frame):
                raise ProgramTimeout(f'act took more than {self.timeout_s:g} s')
            previous = signal.signal(signal.SIGALRM, alarm)
            signal.setitimer(signal.ITIMER_REAL, self.timeout_s)
            try:
                return self.act(shown, error)
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
                signal.signal(signal.SIGALRM, previous)
        begin = time.perf_counter()
        out = self.act(shown, error)
        if time.perf_counter()-begin > self.timeout_s:
            raise ProgramTimeout(f'act took more than {self.timeout_s:g} s')
        return out

    def next(self, observation, image=None, error=None):
        if self.rest_z is None:
            self.rest_z = obj(observation, 'box')['position'][2]
        self.update_carrying(observation)
        shown = copy.deepcopy(observation)
        record = {'source': 'program', 'raw': None, 'command': None, 'error': None}
        if self.tool:
            block = tool_block(observation, self.tool_state(observation), self.loop)
            shown['geometry_tool'] = record['geometry_tool'] = block
        if self.load_error:
            record['error'] = self.load_error
            return record
        begin = time.perf_counter()
        try:
            raw = self.call(shown, error)
        except ProgramTimeout as exc:
            record.update(error=f'program_timeout: {exc}', program_s=time.perf_counter()-begin)
            return record
        except Exception as exc:
            record.update(error=f'program_error: {short(exc)}', program_s=time.perf_counter()-begin,
                          traceback=traceback.format_exc()[-2000:])
            return record
        record['program_s'] = time.perf_counter()-begin
        record['raw'] = raw if isinstance(raw, str) or raw is None else json.loads(json.dumps(raw, default=str))
        if raw is None:
            record['command'] = {'type': 'done', 'reason': 'program returned None'}
            return record
        try:
            pelvis = observation['robot']['pelvis']
            if isinstance(raw, str):
                record['command'] = parse(raw, self.limits, pelvis)
            elif isinstance(raw, dict):
                record['command'] = validate(raw, self.limits, pelvis)
            else:
                record['error'] = f'program_error: act returned {type(raw).__name__}, not a command'
        except CommandError as exc:
            record['error'] = str(exc)
        return record


def make_program_commander(spec, config):
    """``spec``: ``cell`` (folder under KVLA_EXP5_PROGRAMS), ``tool`` (bool), ``limits_from`` (the commander whose
    limits apply: the model's), ``thresholds``; optional ``program_file`` (see ``program_path``; absent: program.py)."""
    commanders = config['commanders']
    limits = {**config.get('limits', {}), **commanders[spec['limits_from']].get('limits', {})}
    thresholds = json.loads((Path(spec['_dir'])/spec['thresholds']).read_text())
    lifted = thresholds['lifted_height_m']
    lifted = lifted['value'] if isinstance(lifted, dict) else lifted
    return ProgramCommander(program_path(spec['cell'], spec.get('program_file')), limits, lifted, tool=spec.get('tool', False),
                            timeout_s=spec.get('timeout_s', TIMEOUT_S))
