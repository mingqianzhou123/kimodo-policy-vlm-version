"""Experiment 8 (third pilot batch): scripted command sources for OpenDoor (task ``open_door``).

New command sources beside experiment 3's (``exp3_scripted`` is not changed). ``next(observation)`` returns one
command dict, or None when the script is done. Every position comes from the ground-truth observation
(``agentic/arena/command_loop.py`` with ``agentic/arena/door_state.py``: ``door_state``, ``doorway``, ``door_leaf``,
``door_handle``, ``door_frame_body``).
"""


class LookScript:
    """Step 2 check: stand, record the scene, one short walk toward the door, a small turn and back, close the right
    hand and open it; the door is not touched."""

    def __init__(self, task='open_door'):
        if task != 'open_door':
            raise ValueError(task)
        self.step = 0

    def next(self, observation):
        k, self.step = self.step, self.step+1
        return [{'type': 'walk', 'forward_m': 0.2, 'left_m': 0.0},
                {'type': 'turn', 'left_deg': -30},
                {'type': 'turn', 'left_deg': 30},
                {'type': 'hand', 'right': 'close'},
                {'type': 'hand', 'right': 'open'}][k] if k < 5 else None
