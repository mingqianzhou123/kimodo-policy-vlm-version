"""Batch 3, experiment 14: Codex writes one program per cell from cell B's exact prompt with one change (rules in
README.md here). No practice: the program goes to evaluation as written (after experiment 5's self-check).

The base is the prompt cell B's program was written from, as stored when it was written
(``<experiment 5's programs>/b/codex/prompt-0.txt``); its path comes from the environment variable KVLA_P3E14_B_PROMPT
and its sha256 is checked. Cells:

- ``l2``, ``l2r``: the base, a blank line, NOTES_HEADER, then ``layer2_text.txt`` (this folder);
- ``ctl``: the same with ``control_text.txt``;
- ``probe``: the base, a blank line, CAPABILITY_HEADER, then ``capability_table.txt``;
- ``dim``: the base with the sentences listed in ``dim_replacements.json`` replaced (each must occur exactly once);
  nothing appended.

- ``blind``, ``blind2`` (README '读法修订' part 2): a fresh session whose first input is cell D's first prompt (checked
  to be cell B's, byte for byte) with ``dim_replacements.json`` applied, then CURRENT_HEADER, cell D's draft
  (versions/v0.py, path from KVLA_P3E14_D_V0, sha256 checked) in a python block and the revision instruction; rounds
  2-8 continue the session with the revision instruction alone. No episode summary, no simulator between rounds.
  Versions: v0 = D's draft, v1..v8 = the replies.

Everything else is experiment 5's writer (``exp5_write_program``): the same Codex command and model, a fresh session, the
same saving of prompts, events and versions, the same self-check on the same sample observations (at most 3 rounds).
Programs go under KVLA_EXP5_PROGRAMS/<cell>/, which for this experiment points at its own folder (experiment 5's
programs are not touched).

    python agentic/pilot_experiments3/experiment14/p3e14_write.py prompt --cell l2
    python agentic/pilot_experiments3/experiment14/p3e14_write.py write --cell l2
    python agentic/pilot_experiments3/experiment14/p3e14_write.py selfcheck --cell l2 --samples <dev run folder>
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP5 = HERE.parents[1]/'pilot_experiments2'/'experiment5'
sys.path.insert(0, str(EXP5))
import exp5_write_program as wp  # noqa: E402  (sets up the remaining import paths)

B_SHA256 = 'bac2c94193e06969'      # first 16 hex digits of cell B's stored prompt (experiment 5's record: bac2c941)
NOTES_HEADER = ('NOTES FROM EARLIER RUNS\n'
                'These notes were written after earlier runs of other programs on this task. Take them into account.\n')
CAPABILITY_HEADER = ('MEASURED ROBOT CAPABILITIES\n'
                     'These numbers were measured on this robot with scripted probes that are not specific to this task. '
                     'Take them into account.\n')
CELLS = {'l2': ('append', NOTES_HEADER, 'layer2_text.txt'),
         'l2r': ('append', NOTES_HEADER, 'layer2_text.txt'),
         'ctl': ('append', NOTES_HEADER, 'control_text.txt'),
         'probe': ('append', CAPABILITY_HEADER, 'capability_table.txt'),
         'dim': ('replace', None, 'dim_replacements.json')}
BLIND_CELLS = ('blind', 'blind2')
FIXED_CELLS = ('dv8', 'dno1', 'dno2', 'dno3')   # D's final program and its undo variants: only the check action
D_V0_SHA256 = 'ad84acacdb8d25c3'   # first 16 hex digits of cell D's versions/v0.py
CURRENT_HEADER = 'CURRENT PROGRAM\nThis is the program written earlier from the description above:\n'
REVISE = ('Revision {n} of 8. No episode has been run and nothing was simulated: there is no log and no result to report. '
          'Check the program again and improve it. Reply with the whole program in one ```python code block.')
BLIND_ROUNDS = 8
SELFCHECK_FIX = ('Your program was loaded and called on the sample observations given above (nothing was simulated). '
                 'It failed:\n\n{errors}\n\nFix it and reply with the whole program in one ```python code block.')


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def base_prompt(path=None):
    path = path or os.environ.get('KVLA_P3E14_B_PROMPT')
    if not path:
        raise SystemExit("KVLA_P3E14_B_PROMPT is not set (cell B's stored prompt, .../b/codex/prompt-0.txt)")
    text = Path(path).read_bytes().decode()
    if not sha(text).startswith(B_SHA256):
        raise SystemExit(f"{path} is not cell B's prompt: sha256 {sha(text)[:16]}, expected {B_SHA256}")
    return text


def appended(header, text):
    return '\n'+header+text.rstrip('\n')+'\n'


def replaced(base, replacements):
    out = base
    for r in replacements:
        if base.count(r['old']) != 1:
            raise SystemExit(f"the sentence to replace occurs {base.count(r['old'])} times, not once: {r['old']!r}")
        out = out.replace(r['old'], r['new'])
    return out


def changed_lines(base, prompt):
    """(line number, base line, prompt line) for every line that differs; the two must have the same number of lines."""
    a, b = base.split('\n'), prompt.split('\n')
    if len(a) != len(b):
        raise ValueError('a replacement changed the number of lines')
    return [(i+1, x, y) for i, (x, y) in enumerate(zip(a, b)) if x != y]


def prompt_for(cell, base, folder=HERE):
    kind, header, name = CELLS[cell]
    if kind == 'append':
        prompt = base+appended(header, (Path(folder)/name).read_text())
        if not prompt.startswith(base) or not base.endswith('\n'):
            raise SystemExit('the appended prompt does not start with cell B\'s prompt')
        return prompt
    replacements = json.loads((Path(folder)/name).read_text())['replacements']
    prompt = replaced(base, replacements)
    allowed = {i+1 for i, line in enumerate(base.split('\n')) if any(r['old'] in line for r in replacements)}
    lines = changed_lines(base, prompt)
    if not lines or {n for n, _, _ in lines} - allowed:
        raise SystemExit('the replaced prompt differs from cell B\'s outside the listed sentences')
    return prompt


def describe(cell, base, prompt):
    out = {'cell': cell, 'base_sha256': sha(base)[:16], 'prompt_sha256': sha(prompt)[:16], 'base_chars': len(base),
           'prompt_chars': len(prompt)}
    if CELLS[cell][0] == 'append':
        out.update(starts_with_base=prompt.startswith(base), appended_chars=len(prompt)-len(base),
                   appended_words=len(prompt[len(base):].split()))
    else:
        out['changed_lines'] = [n for n, _, _ in changed_lines(base, prompt)]
    return out


def blind_first_prompt(base, draft, folder=HERE):
    """Round 1 of the blind-revision cell: D's first prompt with the size sentences corrected, D's draft, the
    revision instruction."""
    corrected = replaced(base, json.loads((Path(folder)/'dim_replacements.json').read_text())['replacements'])
    return corrected+'\n'+CURRENT_HEADER+'```python\n'+draft.rstrip('\n')+'\n```\n\n'+REVISE.format(n=1)+'\n'


def blind(cell):
    """All 8 blind revision rounds, one Codex turn each; a call after an interruption goes on with the next round."""
    folder = wp.cell_folder(cell)
    path = folder/'session.json'
    if not path.exists():
        base = base_prompt()
        d_prompt = os.environ.get('KVLA_P3E14_D_PROMPT')
        if not d_prompt or Path(d_prompt).read_bytes().decode() != base:
            raise SystemExit("KVLA_P3E14_D_PROMPT is not set or cell D's first prompt is not cell B's, byte for byte")
        draft = Path(os.environ['KVLA_P3E14_D_V0']).read_bytes().decode()
        if not sha(draft).startswith(D_V0_SHA256):
            raise SystemExit(f"not cell D's draft: sha256 {sha(draft)[:16]}, expected {D_V0_SHA256}")
        folder.mkdir(parents=True, exist_ok=True)
        wp.save_version(folder, 0, draft)
        session = {'cell': cell, 'thread_id': None, 'turns': 1, 'rounds': 0, 'failure': None, 'chars': [],
                   'base_sha256': sha(base)[:16], 'draft_sha256': sha(draft)[:16]}
        (folder/'first-prompt.txt').write_text(blind_first_prompt(base, draft))
        path.write_text(json.dumps(session))
    session = json.loads(path.read_text())
    while session['rounds'] < BLIND_ROUNDS:
        n = session['rounds']+1
        prompt = (folder/'first-prompt.txt').read_text() if n == 1 else REVISE.format(n=n)+'\n'
        reply, thread, _, failure = wp.run_codex(folder, n, prompt, session=session['thread_id'])
        program = wp.extract_program(reply)
        session.update(thread_id=thread, turns=n+1, rounds=n, failure=failure)
        session['chars'].append({'round': n, 'input': len(prompt), 'output': len(reply or ''), 'program': len(program or '')})
        path.write_text(json.dumps(session))
        if failure:      # Codex's own failure (usage limit, sign-in, connection): stop and report, no substitute model
            raise SystemExit(f'Codex failed in round {n}: {failure}')
        wp.save_version(folder, n, program)
        print(json.dumps({'cell': cell, 'round': n, 'program': program is not None, **session['chars'][-1]}), flush=True)


def write(cell):
    folder = wp.cell_folder(cell)
    if (folder/'session.json').exists():
        raise SystemExit(f'{folder} already has a session: one program per cell')
    base = base_prompt()
    prompt = prompt_for(cell, base)
    folder.mkdir(parents=True, exist_ok=True)
    reply, thread, _, failure = wp.run_codex(folder, 0, prompt)
    (folder/'session.json').write_text(json.dumps({'cell': cell, 'thread_id': thread, 'turns': 1, 'failure': failure,
                                                   **describe(cell, base, prompt)}))
    if failure:          # Codex's own failure (usage limit, sign-in, connection): stop and report, no substitute model
        raise SystemExit(f'Codex failed: {failure}')
    program = wp.extract_program(reply)
    wp.save_version(folder, 0, program)
    print(json.dumps({'cell': cell, 'thread_id': thread, 'program': program is not None, 'chars': len(program or '')}))


def selfcheck(cell, run, timeout_s=120):
    """Experiment 5's self-check (``exp5_write_program.selfcheck``) for this experiment's cell names: same check, same
    text back to the same session, at most 3 rounds."""
    folder = wp.cell_folder(cell)
    session = json.loads((folder/'session.json').read_text())
    rounds = []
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
        if not errors or len(rounds) > wp.SELFCHECK_ROUNDS:
            print(json.dumps({'cell': cell, 'selfcheck_rounds': len(rounds)-1, 'passed': not errors}))
            return not errors
        k = session['turns']
        reply, _, _, failure = wp.run_codex(folder, k, SELFCHECK_FIX.format(errors='\n\n'.join(errors)),
                                            session=session['thread_id'])
        session['turns'] = k+1
        (folder/'session.json').write_text(json.dumps(session))
        if failure:
            raise SystemExit(f'Codex failed: {failure}')
        wp.save_version(folder, k, wp.extract_program(reply))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('action', choices=['prompt', 'write', 'selfcheck', 'check', 'blind'])
    p.add_argument('--cell', required=True, choices=sorted(CELLS)+list(BLIND_CELLS)+list(FIXED_CELLS))
    p.add_argument('--samples', help="development run whose call log gives the sample observations (cell B's)")
    a = p.parse_args()
    if a.action == 'prompt':       # the checks and what changed, never the prompt itself
        base = base_prompt()
        prompt = prompt_for(a.cell, base)
        out = describe(a.cell, base, prompt)
        if a.samples:              # cell B's prompt rebuilt by today's code from the same samples: the same bytes?
            out['rebuilt_b_prompt_identical'] = wp.interface_text('b', a.samples) == base
        print(json.dumps(out))
    elif a.action == 'blind':
        if a.cell not in BLIND_CELLS:
            raise SystemExit('blind is for the blind-revision cells')
        blind(a.cell)
    elif a.action == 'write':
        if a.cell not in CELLS:
            raise SystemExit('write is for the cells written from cell B\'s prompt')
        write(a.cell)
    elif a.action == 'selfcheck':
        if a.cell in FIXED_CELLS:
            raise SystemExit('these programs are not sent back to any model: use check')
        selfcheck(a.cell, a.samples)
    else:                          # run by selfcheck in its own process; every cell here has the tool block, as B
        print(json.dumps(wp.check_program(wp.cell_folder(a.cell)/'program.py', a.samples, True)))


if __name__ == '__main__':
    main()
