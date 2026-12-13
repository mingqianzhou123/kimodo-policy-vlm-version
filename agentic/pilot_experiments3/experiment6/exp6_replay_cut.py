"""Experiment 6 replay (README, "重放：碰到就停"): 3-11's replay source (experiment11/exp11_replay.py, used unchanged)
with one addition the coordinator asked for on 2026-12-13 to save time, the same for D0 and D1: once the first command
that closes a hand has been issued, the replay goes on issuing the episode's commands as they were until the
episode's time passes ``cut_after_close_s`` (default 2 s) after that command was issued; at the next decision it says
``done`` (the loop's 6 s tail then ends the episode). Every command that starts within the reading window (up to 2 s
after the first close) is therefore issued and runs to its end as in the uncut replay; what follows is not read.
Episodes that never close a hand are replayed whole.
"""
import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location('exp11_replay', Path(__file__).resolve().parent.parent/'experiment11'/'exp11_replay.py')
replay = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(replay)


def closes(command):
    return command.get('type') == 'hand' and 'close' in (command.get('left'), command.get('right'))


class CutReplay(replay.ReplayCommander):
    def __init__(self, commands, source=None, cut_after_close_s=2.):
        super().__init__(commands, source)
        self.cut_after_close_s, self.close_at = float(cut_after_close_s), None

    def next(self, observation, image=None, error=None):
        now = observation.get('time_s')
        if self.close_at is not None and now is not None and now > self.close_at+self.cut_after_close_s:
            return {'source': 'replay', 'raw': None, 'error': None, 'replay': {'from': self.source, 'cut': True},
                    'command': {'type': 'done', 'reason': f'replay cut {self.cut_after_close_s:g} s after the first close'}}
        record = super().next(observation, image, error)
        if self.close_at is None and closes(record['command']):
            self.close_at = now
        return record


def make_commander(spec, config, make, task):
    source = replay.source_for(replay.own_run())
    return CutReplay(replay.read_commands(source), source, (spec.get('options') or {}).get('cut_after_close_s', 2.))
