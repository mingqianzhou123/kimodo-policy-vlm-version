"""Pilot batch 3, experiment 12, second cell ("principles only", coordinator 12-13 22:0x): experiment 5's "see the
positions yourself" cell (``vision_codex``, the control ``vscx``) with one paragraph of handling principles added to the
prompt. Rules in experiment12/README.md.

The commander is experiment 5's ``VisionCommander`` itself; only its prompt template changes: ``PRINCIPLES`` (a
heading and four lines) goes in as its own section between THE ROBOT and FRAMES AND UNITS. No reference program, no
task coordinates, no numbers, no practice, no contact force; both low-level switches stay off.

The switch is ``principles`` in the commander's entry (``p3e12_harness.json``). With it off, ``make_commander`` returns
experiment 5's ``VisionCommander`` unchanged: prompt and observation are the control cell's, byte for byte
(test_p3e12.py).
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP5 = HERE.parent.parent/'pilot_experiments2'/'experiment5'
if str(EXP5) not in sys.path:
    sys.path.insert(0, str(EXP5))

from exp5_vision import make_vision_commander  # noqa: E402

PRINCIPLES = '\n'.join([
    'HANDLING AN OBJECT',
    '- Two hands hold an object by pressing it inward between them. Once both hands have closed on it, every later '
    '"hand_pose" (the lift included) must keep both wrists pressing in on the object: the distance between the two '
    'wrists must never become wider than it was when the hands closed on it.',
    '- While holding an object, keep the two hands\' positions and orientations relative to each other unchanged when '
    'you walk or turn.',
    '- A command the planner refuses was not carried out: do not treat its target as reached.',
    '- Base every decision on the wrist positions measured and reported after the previous command (robot.wrists in '
    'the observation), not on the targets you sent.',
])
BEFORE = 'FRAMES AND UNITS\n'


def principles_template(template):
    """The control cell's prompt with ``PRINCIPLES`` as its own section right before FRAMES AND UNITS."""
    if template.count('\n\n'+BEFORE) != 1:
        raise ValueError('the control prompt changed: FRAMES AND UNITS heading not found once')
    return template.replace('\n\n'+BEFORE, '\n\n'+PRINCIPLES+'\n\n'+BEFORE)


def make_commander(spec, config, make, task):
    """Built by serve_oracle.py for a commander of kind 'ladder' whose file is this one: experiment 5's vision cell
    (``arm`` 'vision', ``vlm`` codex_gpt, ``board_sentence``), with ``PRINCIPLES`` in the prompt when ``principles`` is
    true."""
    if task != 'pp_box':
        raise ValueError('Experiment 12 is built for P&PBox only')
    if spec.get('arm') != 'vision':
        raise ValueError("experiment 12's commander is experiment 5's vision arm ('arm': 'vision')")
    if spec.get('contact_force'):
        raise ValueError('the principles cell gets no contact force (exp12_force.py is the force cell)')
    base = make_vision_commander(spec, config, make)
    if spec.get('principles'):
        base.template = principles_template(base.template)
    return base
