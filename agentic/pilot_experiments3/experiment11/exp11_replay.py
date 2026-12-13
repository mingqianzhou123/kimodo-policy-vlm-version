"""Experiment 3-11, step 1 (b)-(d): the "replay" command source. It reads a finished episode's
``loop/commands.jsonl`` and issues the body commands its commander issued there, in their order, exactly as they
were (the ``command`` of every ``start`` record, planner refusals included: the planner is asked again). The model's
measure requests took no simulated time and are not in that log; they are skipped. After the last command it says
``done``. No model is called.

``needs_image`` is True so the loop holds the body for its capture before every decision, as it did before every
model call in the episode replayed (the bridge runs with ``--blank-capture``: no image is made). Commands are not
validated again (they were when the model gave them): a replayed command is never turned away for where the robot now
stands.

The episode to replay, on either platform:
  ``$KVLA_REPLAY_FROM``  the source run folder (one episode per server: SIMPLE's k11 runner);
  ``$KVLA_REPLAY_MAP``   a JSON file {replay run folder name: source run folder}, looked up by the name of this server's
                         own ``--run`` folder (Arena: exp3_run.py starts many episodes with one environment). Takes
                         precedence; a run missing from the map is an error.
Arena: ``exp11_arena_harness.json`` (experiment 5's configuration plus this commander), e.g.
``exp3_run.py --config <it> --commander replay ...`` with ``KVLA_REPLAY_MAP`` set.

Open loop: after the body has moved differently (e.g. a hand stopped by the guard), the later commands are still
the ones the model chose for the state it saw then.
"""
import json
import os
from pathlib import Path


def read_commands(run):
    rows = [json.loads(line) for line in (Path(run)/'loop'/'commands.jsonl').read_text().splitlines() if line.strip()]
    starts = sorted((r for r in rows if r.get('kind') == 'start'), key=lambda r: r['index'])
    return [r['command'] for r in starts]


class ReplayCommander:
    needs_image = True

    def __init__(self, commands, source=None):
        self.commands, self.source, self.position = list(commands), source, 0

    def next(self, observation, image=None, error=None):
        if self.position >= len(self.commands):
            return {'source': 'replay', 'raw': None, 'command': {'type': 'done', 'reason': 'replay finished'}, 'error': None}
        command = self.commands[self.position]
        self.position += 1
        return {'source': 'replay', 'raw': command, 'command': command, 'error': None,
                'replay': {'from': self.source, 'position': self.position-1}}


def own_run():
    """This server's run folder (serve_oracle.py --run)."""
    import argparse
    import sys
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--run')
    return parser.parse_known_args(sys.argv[1:])[0].run


def source_for(run, environ=os.environ):
    if environ.get('KVLA_REPLAY_MAP'):
        mapping = json.loads(Path(environ['KVLA_REPLAY_MAP']).read_text())
        name = Path(run).name if run else None
        if name not in mapping:
            raise KeyError(f'replay: run {name!r} is not in {environ["KVLA_REPLAY_MAP"]}')
        return mapping[name]
    return environ['KVLA_REPLAY_FROM']


def make_commander(spec, config, make, task):
    source = source_for(own_run())
    return ReplayCommander(read_commands(source), source)
