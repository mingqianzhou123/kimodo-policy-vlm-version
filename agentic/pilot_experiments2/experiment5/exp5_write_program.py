"""Experiment 5's added control, "write a program" (README section "加一组：写程序的对照"): Codex writes the program
that ``exp5_program.ProgramCommander`` runs, and for the practice cells revises it after each practice episode.

Codex never touches files: the whole interface is in the prompt, and it replies with the whole program in one python
block, which is saved here. Practice continues the same Codex session (``codex exec resume``) with one episode's
summary. Every prompt, every Codex event and every program version is kept in the cell's folder.

Self-check (no simulator; coordinator 2026-12-09, all four cells, after writing): the saved program is loaded and called
on the sample observations Codex was given, each in a fresh load, in a separate process with a time limit; only
whether it loads, returns a valid command and keeps to the time limit is looked at. Any error text goes back to the same
session verbatim, at most 3 rounds; no simulator result and nothing about success is given. A program still failing
after 3 rounds goes to evaluation as it is.

    python agentic/pilot_experiments2/experiment5/exp5_write_program.py write --cell a --samples <dev run folder>
    python agentic/pilot_experiments2/experiment5/exp5_write_program.py selfcheck --cell a --samples <dev run folder>
    python agentic/pilot_experiments2/experiment5/exp5_write_program.py revise --cell c --practice-run <dev run folder>
    python agentic/pilot_experiments2/experiment5/exp5_write_program.py interface --cell b --samples <dev run folder>

Folders: KVLA_EXP5_PROGRAMS/<cell>/ holds program.py (the current version, what ProgramCommander loads), versions/
(v0.py, v1.py, ...), codex/ (prompt-<k>.txt, events-<k>.jsonl, reply-<k>.txt) and session.json. Codex runs as the
model arms do (CodexCliBackend's command and environment: read-only, an empty folder, no network for commands), not
ephemeral, so the session can be resumed.
"""
import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'experiment3'))
sys.path.insert(0, str(HERE.parent/'experiment4'))
sys.path.insert(0, str(HERE))
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))

from exp5_arms import TOOL_NOTE  # noqa: E402
from exp5_program import TIMEOUT_S  # noqa: E402

from kimodo_vla.agent.commander import load_config, load_prompt, rounded  # noqa: E402

CONFIG = HERE/'exp5_harness.json'
TOOL_CELLS = {'b', 'd', 'd2'}   # d2: cell D generated a second time, same prompt
COMMANDS_HEADER = 'COMMANDS (reply with exactly one, as one JSON object, and nothing else)'

PROGRAM_INTRO = (
    'Write a Python program that controls a Unitree G1 humanoid robot in a physics simulator, one body command at a '
    'time. Your program is called each time a command is due, gets the current observation, and returns the next '
    'command. No language model is called while it runs: your program alone decides every command. Below is everything '
    'a model in the same seat is told (the robot, the frames, the commands and their ranges, the task), then the '
    'program\'s interface and sample observations.')

INTERFACE = f'''YOUR PROGRAM
- One Python file defining `act(observation, error)`. It is loaded once per episode and called once each time a
  command is due; module-level variables keep their values between calls within the episode.
- `observation` is a dict, the same JSON a model in this seat gets each time (samples below; numbers are rounded here
  only for the samples). `error` is None, or the reason your previous return was refused as invalid (then return a
  valid command). A command the motion planner refused is reported in observation["last_command"] instead.
- Return one command as a dict (the JSON objects listed under COMMANDS), or a JSON string of one, or None to say the
  task is done (the same as {{"type": "done"}}).
- Use only the Python standard library and numpy. Do not read or write files, open network connections or start
  processes. Each call must return within {TIMEOUT_S:g} s.
- An exception, a call longer than {TIMEOUT_S:g} s or an invalid return counts like an invalid reply: it uses up one of
  the episode's commands and you get the reason next time; three invalid returns in a row end the episode. An
  episode allows 40 commands (refused ones count too).
- There is no camera image: the observation's numbers are the simulator's ground truth.

REPLY
Reply with the whole program in one ```python code block. Do not run commands or create files: only your reply is
used.'''

TOOL_INTRO = ('GEOMETRY TOOL\nIn this run each observation also has the block described here (key geometry_tool), '
              'computed fresh at every call.\n')


def step0_prompt_parts(config):
    """The step-0 model's prompt (the gpt entry's page), split: the description before TASK, and the task line."""
    spec = config['commanders']['codex_gpt']
    template = load_prompt(Path(spec['_dir'])/spec['page'])
    head = template.split('\nTASK\n')[0]
    lines = head.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith('THE ROBOT'))
    body = '\n'.join(lines[start:])
    if COMMANDS_HEADER not in body:
        raise ValueError('the step-0 prompt changed: its COMMANDS line is not the one this script replaces')
    return body.replace(COMMANDS_HEADER, 'COMMANDS (act returns exactly one of these, as a dict or a JSON string)')


def samples(run, tool):
    """Up to three observations from a development run's call log: the first, the first after a completed command and
    the first after a planner refusal. In the tool cells only calls whose record has the tool block (with it added)."""
    calls = [json.loads(x) for x in (Path(run)/'loop'/'vlm.jsonl').read_text().splitlines() if x.strip()]
    picks, seen = [], set()
    for i, c in enumerate(calls):
        o = c.get('observation') or {}
        kind = 'first' if i == 0 else (o.get('last_command') or {}).get('status')
        if kind in seen or kind not in ('first', 'completed', 'planner_refused'):
            continue
        if tool and c.get('geometry_tool') is None:
            continue
        o = dict(o)
        if tool:
            o['geometry_tool'] = c['geometry_tool']
        seen.add(kind)
        picks.append((kind, o))
    return picks


def interface_text(cell, run, config=None):
    config = config or load_config(CONFIG)
    task = config['tasks']['pp_box']['task_text']
    tool = cell in TOOL_CELLS
    parts = [PROGRAM_INTRO, step0_prompt_parts(config), f'TASK\n{task}']
    if tool:
        parts.append(TOOL_INTRO+TOOL_NOTE)
    parts.append(INTERFACE)
    shown = []
    for kind, o in samples(run, tool):
        label = {'first': 'at the start of an episode', 'completed': 'after a completed command',
                 'planner_refused': 'after a command the planner refused'}[kind]
        shown.append(f'Sample observation {label} (from a practice layout, not one you will be evaluated on):\n'
                     + json.dumps(rounded(o), separators=(', ', ': ')))
    parts.append('SAMPLE OBSERVATIONS\n'+'\n\n'.join(shown))
    return '\n\n'.join(parts)+'\n'


def episode_summary(run, judged):
    """What one practice episode gives back: every call (what the program returned or its error, and the result the
    next observation reported), how it ended, and the staged readouts and success (cut at done)."""
    calls = [json.loads(x) for x in (Path(run)/'loop'/'vlm.jsonl').read_text().splitlines() if x.strip()]
    rows = []
    for i, c in enumerate(calls):
        after = (calls[i+1].get('observation') or {}).get('last_command') if i+1 < len(calls) else None
        rows.append({'call': c['call'], 'time_s': round(c.get('time', 0.), 2),
                     'returned': c.get('command') if c.get('error') is None else c.get('raw'),
                     'error': c.get('error'), 'result': rounded(after) if after else None})
    cut = judged['cut']
    out = {'end_reason': judged.get('end_reason'), 'calls': rows,
           'readouts': {'lifted': cut['lifted'], 'reached_placement': cut['reached_placement'], 'success': cut['success'],
                        'failed_at': None if cut['success'] else cut['link']}}
    return json.dumps(out, default=str)


def extract_program(text):
    blocks = re.findall(r'```python\n(.*?)```', text or '', flags=re.S)
    return blocks[-1] if blocks else None


def codex_command(session=None):
    from kimodo_vla.vlm.backends import CodexCliBackend
    binary = os.environ.get('CODEX_BIN', 'codex')
    common = ['--skip-git-repo-check', '--json', '-c', 'model_reasoning_effort="medium"', '-m', 'gpt-6.2-astra',
              '-c', 'sandbox_mode="read-only"']
    if session is None:
        return [binary, 'exec', *common, '-'], CodexCliBackend.environment()
    return [binary, 'exec', 'resume', *common, session, '-'], CodexCliBackend.environment()


def run_codex(folder, k, prompt, session=None, timeout_s=1800):
    """One Codex turn; returns (reply text, thread id, events, failure or None)."""
    codex = folder/'codex'
    codex.mkdir(parents=True, exist_ok=True)
    (codex/f'prompt-{k}.txt').write_text(prompt)
    empty = folder/'empty'
    empty.mkdir(exist_ok=True)
    cmd, env = codex_command(session)
    try:
        done = subprocess.run(cmd, input=prompt, capture_output=True, text=True, cwd=empty, env=env, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return None, session, [], f'timeout after {timeout_s} s'
    (codex/f'events-{k}.jsonl').write_text(done.stdout)
    (codex/f'stderr-{k}.txt').write_text(done.stderr[-20000:])
    events = []
    for line in done.stdout.splitlines():
        try:
            events.append(json.loads(line))
        except ValueError:
            pass
    thread = next((e.get('thread_id') for e in events if e.get('type') == 'thread.started'), session)
    texts = [e['item'].get('text') for e in events if e.get('type') == 'item.completed'
             and (e.get('item') or {}).get('type') == 'agent_message']
    others = [e['item'].get('type') for e in events if e.get('type') == 'item.completed'
              and (e.get('item') or {}).get('type') not in ('agent_message', 'reasoning')]
    errors = [e for e in events if e.get('type') in ('error', 'turn.failed')]
    reply = texts[-1] if texts else None
    (codex/f'reply-{k}.txt').write_text(reply or '')
    failure = None
    if done.returncode != 0 or reply is None or any(e.get('type') == 'turn.failed' for e in errors):
        failure = f'exit {done.returncode}, reply {reply is not None}, errors {json.dumps(errors)[:500]}'
    meta = {'k': k, 'thread_id': thread, 'returncode': done.returncode, 'non_message_items': others,
            'errors': errors, 'usage': next((e.get('usage') for e in events if e.get('type') == 'turn.completed'), None)}
    with (folder/'codex'/'turns.jsonl').open('a') as f:
        f.write(json.dumps(meta)+'\n')
    return reply, thread, events, failure


def save_version(folder, k, program):
    versions = folder/'versions'
    versions.mkdir(parents=True, exist_ok=True)
    (versions/f'v{k}.py').write_text(program or '')
    (folder/'program.py').write_text(program or '')


def cell_folder(cell):
    root = os.environ.get('KVLA_EXP5_PROGRAMS')
    if not root:
        raise SystemExit('KVLA_EXP5_PROGRAMS is not set')
    return Path(root)/cell


def write(cell, run):
    folder = cell_folder(cell)
    if (folder/'session.json').exists():
        raise SystemExit(f'{folder} already has a session: one program per cell')
    folder.mkdir(parents=True, exist_ok=True)
    prompt = interface_text(cell, run)
    reply, thread, _, failure = run_codex(folder, 0, prompt)
    (folder/'session.json').write_text(json.dumps({'cell': cell, 'thread_id': thread, 'samples_from': Path(run).name,
                                                   'turns': 1, 'failure': failure}))
    if failure:          # Codex's own failure (usage limit, sign-in, connection): infrastructure, stop and report
        raise SystemExit(f'Codex failed: {failure}')
    program = extract_program(reply)
    save_version(folder, 0, program)
    print(json.dumps({'cell': cell, 'thread_id': thread, 'program': program is not None,
                      'chars': len(program or '')}))


SELFCHECK_ROUNDS = 3


def check_program(path, run, tool):
    """The saved program on the sample observations (each in a fresh load): a list of error texts, empty when it
    loads, returns a valid command or None and keeps to the time limit on every sample."""
    from exp5_program import ProgramCommander
    config = load_config(CONFIG)
    limits = {**config.get('limits', {}), **config['commanders']['codex_gpt'].get('limits', {})}
    errors = []
    for kind, o in samples(run, tool):
        commander = ProgramCommander(path, limits, 1.)       # tool=False: the sample already has its block
        commander.rest_z = 0.
        record = commander.next(o)
        if record['error'] is not None:
            errors.append(f'on the sample observation {kind}: {record["error"]}'
                          + (f'\n{record["traceback"]}' if record.get('traceback') else ''))
    return errors


def selfcheck(cell, run, timeout_s=120):
    folder = cell_folder(cell)
    session = json.loads((folder/'session.json').read_text())
    rounds = []                 # this self-check's rounds (C, D: once after writing, once after the last revision)
    session.setdefault('selfchecks', []).append(rounds)
    while True:
        program = (folder/'program.py').read_text() if (folder/'program.py').exists() else ''
        if not program.strip():
            errors = ['your reply had no ```python code block, so there is no program']
        else:
            try:
                done = subprocess.run([sys.executable, str(Path(__file__).resolve()), 'check', '--cell', cell,
                                       '--samples', str(run)], capture_output=True, text=True, timeout=timeout_s,
                                      cwd=folder/'empty', env={**os.environ, 'KVLA_EXP5_PROGRAMS': str(folder.parent)})
                errors = json.loads(done.stdout.strip().splitlines()[-1]) if done.returncode == 0 else \
                    [f'the check process failed: {done.stderr[-1500:]}']
            except subprocess.TimeoutExpired:
                errors = [f'loading and calling the program on the samples took more than {timeout_s} s']
        rounds.append({'version': session['turns']-1, 'errors': errors})
        (folder/'session.json').write_text(json.dumps(session))
        if not errors or len(rounds) > SELFCHECK_ROUNDS:
            print(json.dumps({'cell': cell, 'selfcheck_rounds': len(rounds)-1, 'passed': not errors}))
            return not errors
        k = session['turns']
        prompt = ('Your program was loaded and called on the sample observations given above (nothing was simulated). '
                  'It failed:\n\n' + '\n\n'.join(errors) + '\n\nFix it and reply with the whole program in one '
                  '```python code block.')
        reply, _, _, failure = run_codex(folder, k, prompt, session=session['thread_id'])
        session['turns'] = k+1
        (folder/'session.json').write_text(json.dumps(session))
        if failure:
            raise SystemExit(f'Codex failed: {failure}')
        save_version(folder, k, extract_program(reply))


def revise(cell, run):
    import exp5_analysis
    folder = cell_folder(cell)
    session = json.loads((folder/'session.json').read_text())
    k, n = session['turns'], session.get('practice', 0)+1
    judged = exp5_analysis.judge_run(run)
    summary = episode_summary(run, judged)
    prompt = (f'Practice episode {n} of 8 with your current program has ended (a practice layout, not one you will '
              'be evaluated on). Its summary follows: every call with what your program returned (or its error) and '
              'the result reported in the next observation, how the episode ended, and whether the box was lifted, '
              'reached the placement and was placed successfully. Revise the program and reply with the whole program '
              f'in one ```python code block.\n\nSUMMARY\n{summary}\n')
    reply, thread, _, failure = run_codex(folder, k, prompt, session=session['thread_id'])
    session.update(turns=k+1, practice=n, failure=failure, last_practice_run=Path(run).name)
    (folder/'session.json').write_text(json.dumps(session))
    with (folder/'practice.jsonl').open('a') as f:
        f.write(json.dumps({'practice': n, 'turn': k, 'run': Path(run).name,
                            'readouts': json.loads(summary)['readouts']})+'\n')
    if failure:
        raise SystemExit(f'Codex failed: {failure}')
    program = extract_program(reply)
    save_version(folder, k, program)
    print(json.dumps({'cell': cell, 'practice': n, 'turn': k, 'program': program is not None, 'chars': len(program or '')}))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('action', choices=['interface', 'write', 'selfcheck', 'check', 'revise'])
    p.add_argument('--cell', required=True, choices=['a', 'b', 'c', 'd', 'd2'])
    p.add_argument('--samples', help='development run whose call log gives the sample observations')
    p.add_argument('--practice-run', help='the practice episode to summarize (revise)')
    a = p.parse_args()
    if a.action == 'interface':
        print(interface_text(a.cell, a.samples))
    elif a.action == 'write':
        write(a.cell, a.samples)
    elif a.action == 'selfcheck':
        selfcheck(a.cell, a.samples)
    elif a.action == 'check':      # run by selfcheck in its own process
        print(json.dumps(check_program(cell_folder(a.cell)/'program.py', a.samples, a.cell in TOOL_CELLS)))
    else:
        revise(a.cell, a.practice_run)


if __name__ == '__main__':
    main()
