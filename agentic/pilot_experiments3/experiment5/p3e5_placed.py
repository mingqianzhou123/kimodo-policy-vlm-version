"""Pilot batch 3, experiment 5: the reference script's grasp segment, started already standing at its stance.

``PlacedHoldScript`` is experiment 3's ``TaskScript`` with ``stop_after='hold'`` (the options of
``scripted_hitch_hold``, whose grasp segment is the same as the main line ``scripted_hitch_main2``'s up to the
tuck), with two additions and nothing of the rule changed:

- ``start_stance(observation)``: the stance the rule would walk to (``final_stance``), for the simulator hook that
  places the robot there before it settles (``agentic/arena/stance_start.py``, ``COMMAND_START_AT_STANCE``);
- no turn or walk: the episode starts at that stance, so the approach stage issues nothing and the script goes
  straight to the grasp (the three approach hand poses via / over / pre, close, squeeze, lift, tuck, then the lift
  pose held 2 s). The grasp waypoints are computed, as in the reference, from the measured pelvis.
"""
import importlib.util
from pathlib import Path

_SCRIPTED = Path(__file__).resolve().parents[2]/'pilot_experiments2'/'experiment3'/'exp3_scripted.py'
_spec = importlib.util.spec_from_file_location('p3e5_exp3_scripted', _SCRIPTED)
exp3_scripted = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(exp3_scripted)
TaskScript, obj = exp3_scripted.TaskScript, exp3_scripted.obj

APPROACH_TRIES = 4   # TaskScript's approach budget (plan_box: ``self.tries < 4``); spent at the start, so no move


class PlacedHoldScript(TaskScript):
    def __init__(self, task='pp_box', **options):
        super().__init__(task, **options)
        if task != 'pp_box' or self.stop_after != 'hold' or self.raise_before_walk:
            raise ValueError('PlacedHoldScript runs the P&PBox grasp segment up to the hold only')

    def start_stance(self, observation):
        """World x, y of the pelvis the rule walks to for this layout (heading +x, as the rule's ``face(0)``)."""
        return self.final_stance(observation, obj(observation, 'box'))

    def plan_box(self, observation):
        if self.stage == 'start':
            # Already standing at the stance: no turn, no walk; the grasp is computed from where the pelvis is.
            self.stage, self.tries = 'approach', APPROACH_TRIES
        super().plan_box(observation)
