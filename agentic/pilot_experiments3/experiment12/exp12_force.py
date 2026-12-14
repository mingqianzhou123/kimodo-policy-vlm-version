"""Pilot batch 3, experiment 12: the "see the positions yourself" cell (experiment 5's ``vision_codex``) with each hand's
contact force added to what the model gets. Rules in experiment12/README.md.

``ForceVisionCommander`` is experiment 5's ``VisionCommander`` with exactly two additions:

- the observation's ``robot`` block gets ``hand_force_n`` = {"left": <N>, "right": <N>}, each hand's contact force
  magnitude in newtons with one decimal: the simulator's ``hand_forces()`` (agentic/arena/command_loop.py: the sum over
  the hand's ``<side>_hand_*`` links and its ``<side>_wrist_yaw_link`` of the norm of each link's net contact force),
  read at the moment of the request the model is asked on;
- one sentence, ``FORCE_SENTENCE``, right under the observation heading of the prompt.

Nothing else: no object is named, no grip strength, press depth or stop rule is suggested, no object pose is given.

The switch is ``contact_force`` in the commander's entry (``p3e12_harness.json``). The simulator side has its own
switch, ``KVLA_HAND_FORCE_OBS=1`` (it sends ``hand_force_n`` with each request; the run loop keeps it as
``loop.hand_force``). With ``contact_force`` on and no force in the request this raises, so the two sides cannot
silently disagree. With ``contact_force`` off, ``make_commander`` returns experiment 5's ``VisionCommander`` itself:
prompt and observation are then the control cell's, byte for byte (test_p3e12.py).
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP5 = HERE.parent.parent/'pilot_experiments2'/'experiment5'
if str(EXP5) not in sys.path:
    sys.path.insert(0, str(EXP5))

from exp5_vision import OBSERVATION_NEW, VisionCommander, make_vision_commander  # noqa: E402

FORCE_SENTENCE = ('Each observation also reports the contact force on each hand in newtons (robot.hand_force_n); '
                  '0 means the hand touches nothing.')
SIDES = ('left', 'right')


def force_template(template):
    """The control cell's prompt with ``FORCE_SENTENCE`` on its own line right under the observation heading."""
    heading = OBSERVATION_NEW+'\n'
    if template.count(heading) != 1:
        raise ValueError('the control prompt changed: observation heading not found once')
    return template.replace(heading, heading+FORCE_SENTENCE+'\n')


def shown_forces(force):
    """{"left": x.x, "right": x.x} from the simulator's [left, right] (or {"left", "right"})."""
    if force is None:
        raise RuntimeError('contact_force is on but the request has no hand_force_n (set KVLA_HAND_FORCE_OBS=1 on the '
                           'simulator side)')
    values = [force[s] for s in SIDES] if isinstance(force, dict) else list(force)
    if len(values) != 2:
        raise ValueError(f'hand_force_n must have two values, got {force!r}')
    return {s: round(float(v), 1) for s, v in zip(SIDES, values)}


class ForceVisionCommander(VisionCommander):
    """``VisionCommander`` plus each hand's contact force (see the module docstring)."""

    def __init__(self, backend, limits, frozen, board_sentence, max_tokens=256):
        super().__init__(backend, limits, frozen, board_sentence, max_tokens)
        self.template = force_template(self.template)
        self.forces_now = None

    @classmethod
    def from_vision(cls, base):
        """The same commander as ``base`` (an experiment-5 ``VisionCommander``) with the force added."""
        out = cls.__new__(cls)
        out.__dict__.update(base.__dict__)
        out.template = force_template(base.template)
        out.forces_now = None
        return out

    def shown(self, observation, camera):
        out = super().shown(observation, camera)
        self.forces_now = shown_forces(getattr(self.loop, 'hand_force', None))
        out['robot'] = {**out['robot'], 'hand_force_n': self.forces_now}
        return out

    def next(self, observation, image=None, error=None):
        record = super().next(observation, image, error)
        record['hand_force_shown'] = self.forces_now    # also in vlm.jsonl (the loop logs the record)
        return record


def make_commander(spec, config, make, task):
    """Built by serve_oracle.py for a commander of kind 'ladder' whose file is this one: experiment 5's vision cell
    (``arm`` 'vision', ``vlm`` codex_gpt, ``board_sentence``), with the force added when ``contact_force`` is true."""
    if task != 'pp_box':
        raise ValueError('Experiment 12 is built for P&PBox only')
    if spec.get('arm') != 'vision':
        raise ValueError("experiment 12's commander is experiment 5's vision arm ('arm': 'vision')")
    base = make_vision_commander(spec, config, make)
    return ForceVisionCommander.from_vision(base) if spec.get('contact_force') else base
