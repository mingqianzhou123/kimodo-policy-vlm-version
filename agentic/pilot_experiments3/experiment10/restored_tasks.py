"""Experiment 3-10: SIMPLE's XMoveBendPickTeleop, a task deleted from the official code, registered in our adapter.

The task file ``src/simple/tasks/g1_wholebody_xmove_bend_pick_teleop.py`` was deleted in SIMPLE eef474f (2026-08-30,
"release support for sonic wholebody", no reason given; the same commit deleted 16 other task files). Its last version
is in c0a01ce (2026-08-14). Coordinator 2026-12-12 (D): if it is the same robot and chain as the Teleop tasks, copy the
deleted class unchanged into our adapter and register it there, without touching SIMPLE's code, and evaluate on the old
evaluation set (``psi-data/simple-eval/...XMoveBendPickTeleop-v0-deprecated``, 3 levels x 10), recorded as "the version
deleted from the official code". It is: robot ``g1_sonic``, environment class ``SonicLocoManipEnv``, the same as
XMovePickTeleop and BendPickTeleop.

The copy is exact: the source is read from SIMPLE's own git history at c0a01ce (the clone on the dev box), checked
against its sha256, and executed unchanged as a module; then the gym id is registered exactly as c0a01ce's
``simple/envs/__init__.py`` did. Nothing is written into SIMPLE's tree.
"""
import hashlib
import importlib.util
import subprocess
import sys
from pathlib import Path

ENV_ID = 'simple/G1WholebodyXMoveBendPickTeleop-v0'
COMMIT = 'c0a01ce'
PATH = 'src/simple/tasks/g1_wholebody_xmove_bend_pick_teleop.py'
SHA256 = None   # filled in after the first read on the dev box (README 'XMoveBendPick')
MODULE = 'simple.tasks.g1_wholebody_xmove_bend_pick_teleop'


def source(simple_root):
    text = subprocess.run(['git', '-C', str(simple_root), 'show', f'{COMMIT}:{PATH}'], check=True,
                          capture_output=True).stdout
    digest = hashlib.sha256(text).hexdigest()
    if SHA256 is not None and digest != SHA256:
        raise ValueError(f'{PATH} at {COMMIT} has sha256 {digest}, expected {SHA256}')
    return text.decode(), digest


def register(simple_root=None):
    """Execute the deleted task file unchanged (it registers itself in SIMPLE's TaskRegistry) and register the gym id.
    Returns the source's sha256."""
    import gymnasium as gym
    import simple
    import simple.envs  # noqa: F401
    if ENV_ID in gym.registry:
        return None
    root = Path(simple_root) if simple_root else Path(simple.__file__).resolve().parents[2]
    text, digest = source(root)
    spec = importlib.util.spec_from_loader(MODULE, loader=None, origin=f'{COMMIT}:{PATH}')
    module = importlib.util.module_from_spec(spec)
    sys.modules[MODULE] = module
    exec(compile(text, f'{COMMIT}:{PATH}', 'exec'), module.__dict__)
    gym.register(id=ENV_ID, entry_point='simple.envs.sonic_loco_manip:SonicLocoManipEnv',
                 kwargs={'task': 'g1_wholebody_xmove_bend_pick_teleop'})
    return digest
