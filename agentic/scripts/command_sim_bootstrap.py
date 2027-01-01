"""Command loop: the settled start without markers or audit, the task's contact reporting, and the
loop's simulator hooks (``arena/command_loop.py``). COMMAND_TASK is pp_box, sit_sofa, vision_navi or dd_basket
(DoubleDesk, the hammer into the basket: the first batch's contact report on the hammer, ``arena/hammer_scene.py``)."""
import os
import runpy
from pathlib import Path
from arena import oracle_bridge
from arena.settled_start import install

original = oracle_bridge.install_oracle_bridge


def install_all():
    from arena.command_loop import install_command_hooks
    task = os.environ['COMMAND_TASK']
    if task == 'pp_box':
        from arena.grasp_scene import install_grasp_scene
        install_grasp_scene()
    elif task == 'dd_basket':
        from arena.hammer_scene import install_hammer_scene
        install_hammer_scene()

    def bridge():
        original()
        install_command_hooks()
    # SitSofa and VisionNavi start the robot turned about the vertical; P&PBox at identity, as the grasp loop.
    # COMMAND_START_AT_STANCE (unset by default): P&PBox starts placed at a scripted commander's stance
    # (arena/stance_start.py); the integrator is then re-anchored at the placed pose before settling.
    before = None
    if os.environ.get('COMMAND_START_AT_STANCE'):
        from arena.stance_start import place_at_commander_stance as before
    install(bridge, markers=False, audit=False, any_heading=task != 'pp_box' or before is not None, before=before)


oracle_bridge.install_oracle_bridge = install_all
runpy.run_path(str(Path(__file__).with_name('oracle_sim_bootstrap.py')), run_name='__main__')
