"""DoubleDesk's 60 official evaluation episodes, and the fixed 30 that experiment 6 runs.

    python agentic/pilot_experiments3/experiment6/exp6_eval_episodes.py --out <file outside the repository> [--all]

The episodes are Arena's own (test config doubledesk_sonic_test.yaml: seeds 0, 1, 2 x 20 repeats; episode seed by
Arena's ``_derive_episode_seed``, experiment 2's ``exp2_replay.official_episode_seed``), restored as experiment 3
restores P&PBox's (exp3_eval_episodes.py). Experiment 6 runs 30 of them, chosen by rule before any was run:
repeats 0-9 of each of the three groups (``FORMAL_REPEATS``). ``--all`` writes all 60.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'pilot_experiments2'/'experiment2'))
from exp2_replay import OFFICIAL_GROUPS, OFFICIAL_REPEATS, official_episode_seed  # noqa: E402

TASK, TASK_NAME = 'dd_basket', 'Isaac-Move-PickPlace-DoubleDesk-G129-Dex3-Wholebody'
FORMAL_REPEATS = range(10)


def official_episodes(repeats=None):
    repeats = range(OFFICIAL_REPEATS) if repeats is None else repeats
    return [{'task': TASK, 'task_name': TASK_NAME, 'group_seed': g, 'repeat_idx': r,
             'episode_seed': official_episode_seed(TASK_NAME, g, r)} for g in OFFICIAL_GROUPS for r in repeats]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--all', action='store_true')
    a = p.parse_args()
    episodes = official_episodes(None if a.all else FORMAL_REPEATS)
    a.out.write_text(json.dumps(episodes, indent=1))
    print(f'{a.out}: {len(episodes)} episodes')


if __name__ == '__main__':
    main()
